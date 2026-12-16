#!/usr/bin/env python3
"""Evaluate and replay the frozen IDR ensemble. One JSON report and one self-contained HTML report.
Q4 is retrospective; no fitting or threshold changes. --importance reruns grouped permutation.
"""
import argparse, base64, html, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss, brier_score_loss, roc_curve, precision_recall_curve, confusion_matrix, precision_recall_fscore_support)
from scipy.stats import binomtest
from prediction import model as frozen_model
from prediction.model import require, finite, sha, N, TOL
PROBS=['incumbent','nn_compact','nn_rich','nn2_regularized','nn2_numeric','nn2_recent','selected','neural_only']
PRED_COLS=['dispute','quarter','actual','default_status','certified_idre','provider_domain','payer_domain','both_offers','service_code',*[k+'_probability' for k in PROBS],'predicted']
def metrics(y,p,t):
    p=finite(p);z=p>=t;cm=confusion_matrix(y,z,labels=[0,1]);pr,re,f1,_=precision_recall_fscore_support(y,z,labels=[0,1],zero_division=0)
    b=[];ece=0.
    for i in range(10):
        ix=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if ix.any():
            a=float(y[ix].mean());m=float(p[ix].mean());n=int(ix.sum());ece+=n/len(y)*abs(a-m);b.append(dict(bin=i,n=n,observed=a,predicted=m,gap=m-a))
    two=len(np.unique(y))==2
    return dict(n=len(y),accuracy=float((y==z).mean()),roc_auc=float(roc_auc_score(y,p)) if two else None,log_loss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)),ap_insurer=float(average_precision_score(1-y,1-p)) if two else None,ap_provider=float(average_precision_score(y,p)) if two else None,balanced_accuracy=float((re[0]+re[1])/2) if two else None,confusion=cm.tolist(),insurer_precision=float(pr[0]),insurer_recall=float(re[0]),insurer_f1=float(f1[0]),provider_precision=float(pr[1]),provider_recall=float(re[1]),provider_f1=float(f1[1]),mean_probability=float(p.mean()),prevalence=float(y.mean()),mean_bias=float(p.mean()-y.mean()),ece=ece,calibration=b)

def load_predictions(root):
    f=frozen_model.read_frame(Path(root)/'evaluation_dataset.npz',PRED_COLS,'p__')
    require(len(f)==N and f.dispute.is_unique and f.dispute.str.strip().ne('').all(),'Cohort count or duplicate/empty ID');require(f.quarter.eq('2025Q4').all(),'Wrong quarter');require(f.actual.isin([0,1]).all(),'Nonbinary labels');require(f.predicted.isin([0,1]).all(),'Nonbinary predicted label')
    for k in PROBS:finite(f[k+'_probability'])
    return f

def audit(root):
    r=frozen_model.contract(root)[0];f=load_predictions(root);y=f.actual.to_numpy(np.int8);p=f.selected_probability.to_numpy();t=r['thresholds']['selected'];b=f.incumbent_probability.to_numpy();bt=r['thresholds']['incumbent'];require(r['status']=='complete' and r['test_n']==len(f),'Incomplete report')
    checks=[]
    for name in PROBS:
        q=f[name+'_probability'].to_numpy();rr=r['evaluation'][name];m=metrics(y,q,.5);d=metrics(y,q,r['thresholds'][name]);
        for k in ['accuracy','roc_auc','log_loss','brier','ap_insurer','ap_provider','balanced_accuracy','insurer_precision','insurer_recall','provider_precision','provider_recall']:
            require(np.isclose(m[k],rr['at_half'][k],rtol=1e-8,atol=1e-10),f'{name} metric mismatch {k}')
        require(m['confusion']==rr['at_half']['confusion_matrix_rows_actual_0_1_cols_predicted_0_1'],name+' confusion mismatch');require(d['confusion']==rr['development_threshold']['confusion_matrix'],name+' optimized confusion mismatch')
    checks.append('All eight prediction exports: 11 evaluation metrics at 0.5 and both confusion matrices match the saved results.')
    for name,w in [('selected',r['weights']),('neural_only',r['neural_only_weights'])]:
        require(all(np.isfinite(v) and v>=0 for v in w.values()) and abs(sum(w.values())-1)<1e-12,'Invalid weights');q=sum(v*f[k+'_probability'].to_numpy() for k,v in w.items() if v)
        np.testing.assert_allclose(q,f[name+'_probability'],atol=1e-12,rtol=1e-12)
    require(np.array_equal(p>=t,f.predicted.to_numpy()),'Classification threshold mismatch');checks.append('Both ensemble equations and all selected labels reproduced.')
    before=(b>=bt)==y;after=(p>=t)==y;delta=after.astype(int)-before.astype(int);corrected=int((delta==1).sum());introduced=int((delta==-1).sum());persistent=int((~before&~after).sum());net=int(delta.sum())
    for k,v in dict(corrected=corrected,introduced=introduced,persistent=persistent,net=net).items():require(v==r['error_changes']['selected'][k],'Error change mismatch')
    checks.append('Paired errors reconcile exactly.')
    cohort=[]  # Historical experiment comparisons are documented separately.
    masks={'contested':f.default_status.eq('No').to_numpy(),'default':f.default_status.eq('Yes').to_numpy(),'other_status':~f.default_status.isin(['No','Yes']).to_numpy()};masks['contested_both_offers']=masks['contested']&f.both_offers.astype(str).str.lower().eq('true').to_numpy()
    subsets={k:dict(selected=metrics(y[ix],p[ix],t),incumbent=metrics(y[ix],b[ix],bt),net=int(delta[ix].sum())) for k,ix in masks.items() if ix.any()}
    # Cluster bootstrap paired improvement; entire provider email-domain clusters sampled.
    clusters=pd.DataFrame({'group':f.provider_domain.replace('','__EMPTY__'),'n':1,'d':delta}).groupby('group').sum();a=clusters.to_numpy();rng=np.random.default_rng(42);boot=[]
    for _ in range(2000):
        v=a[rng.integers(0,len(a),len(a))].sum(axis=0);boot.append(float(v[1]/v[0]))
    # Cluster intervals conditional on observed quarter, not external validation.
    groups=[]
    for field in ['certified_idre','provider_domain','payer_domain','service_code']:
        q=pd.DataFrame({'value':f[field],'actual':y,'p':p,'error':~after,'delta':delta}).groupby('value',dropna=False).agg(n=('actual','size'),wins=('actual','sum'),prediction=('p','mean'),errors=('error','sum'),net=('delta','sum')).reset_index();q=q[q.n>=1000].sort_values('errors',ascending=False)
        for row in q.itertuples(index=False):groups.append(dict(field=field,value=str(row.value),n=int(row.n),accuracy=float(1-row.errors/row.n),actual_win_rate=float(row.wins/row.n),mean_prediction=float(row.prediction),errors=int(row.errors),net=int(row.net)))
    order=np.lexsort((f.dispute.to_numpy(),-p));selection=[]
    for frac in [.1,.25,.5,1.]:
        ix=order[:math.ceil(len(y)*frac)];selection.append(dict(fraction=frac,n=len(ix),provider_wins=int(y[ix].sum()),provider_share=float(y[ix].mean())))
    for got, expected in zip(selection,r['evaluation']['selected']['selection']):
        require(got['n']==expected['selected'] and got['provider_wins']==expected['provider_wins'],'Selection metric mismatch')
    # Independent within-group rank statistic; group keys kept as strings, not hashes.
    g=f.loc[masks['contested'],['certified_idre','provider_domain','payer_domain','actual']].copy();g['p']=p[masks['contested']];keys=['certified_idre','provider_domain','payer_domain'];g['rank']=g.groupby(keys,sort=False).p.rank(method='average')*g.actual;gg=g.groupby(keys,sort=False).agg(n=('actual','size'),w=('actual','sum'),rank=('rank','sum'));pairs=int((gg.w*(gg.n-gg.w)).sum());within=float((gg['rank']-gg.w*(gg.w+1)/2).sum()/pairs);reported=r['evaluation']['selected']['within_contested_group_auc'];require(pairs==reported['pairs'] and np.isclose(within,reported['auc'],atol=1e-12),'Within-group AUC mismatch');checks.append('Ranking quotas and pair-weighted within-group AUC independently reproduced.')
    # Explicit metric edge-case tests: exact threshold, ties, p endpoints, invalid values.
    m=metrics(np.array([0,0,1,1]),np.array([0.,.5,.5,1.]),.5);require(m['confusion']==[[1,1],[0,2]] and m['accuracy']==.75 and m['roc_auc']==.875,'Metric edge case failed')
    for bad in [np.array([np.nan]),np.array([-1.]),np.array([1.1]),np.array([np.inf])]:
        try:finite(bad)
        except ValueError:continue
        raise ValueError('Invalid probability accepted')
    checks.append('Metric edge cases and rejection of invalid probabilities passed.')
    dev=r['development']['selected'];out=dict(status='retrospective_audit_passed',checks=checks,matched_previous_cohorts=cohort,files={k:sha(root/k) for k in ['model_config.json','evaluation_dataset.npz']},threshold=t,weights=r['weights'],selected=metrics(y,p,t),selected_at_half=metrics(y,p,.5),incumbent=metrics(y,b,bt),majority_accuracy=float(y.mean()),development_accuracy=dev['development_threshold']['accuracy'],development_auc=dev['at_half']['roc_auc'],subsets=subsets,errors=dict(corrected=corrected,introduced=introduced,persistent=persistent,net=net,remaining=int((~after).sum()),additional_correct_for_90=math.ceil(.9*len(y))-int(after.sum()),mcnemar_iid_p=float(binomtest(corrected,corrected+introduced,.5).pvalue),cluster_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])],cluster_count=len(a)),selection=selection,within_group_auc=within,within_group_pairs=pairs,group_slices=groups,release_blockers=['Independent temporal validation requires an unseen reporting period because Q4 informed iterative development.','Feature availability at the intended prediction time requires verification.','The prediction target is provider victory in Federal IDR payment disputes, rather than collected cash or ERISA benefit-appeal outcomes.','Operational deployment requires raw-data integration and service validation.'])
    return out

def replay(root,batch=8192):
    r,e,_,_=frozen_model.contract(root);f=load_predictions(root);x=frozen_model.evaluation_features(root)
    require(len(x)==len(f)==N,'Evaluation row count mismatch');frozen_model.validate_frame(x,e)
    code=e['categorical_vocab_order_1_based']['both_offers'].index('TRUE')+1
    require(np.array_equal(x.both_offers.to_numpy()==code,f.both_offers.astype(str).str.upper().eq('TRUE').to_numpy()),'Routing mismatch')
    start=time.perf_counter();tree,nn,p=frozen_model.predict_components(root,x,batch)
    expected=f.selected_probability.to_numpy()
    for got,want in [(tree,f.incumbent_probability),(nn,f.nn2_recent_probability),(p,expected)]:
        np.testing.assert_allclose(got,want,atol=TOL,rtol=0)
    t=r['thresholds']['selected'];diff=(p>=t)!=(expected>=t);require(not diff.any(),'Threshold decisions differ')
    sample=x.iloc[:64].copy();stress=sample.iloc[:8].copy();stress.loc[:,e['categorical']]=0;stress.loc[:,e['numeric']]=np.nan
    stress.iloc[1,stress.columns.get_indexer(e['numeric'])]=1e30;stress.iloc[2,stress.columns.get_indexer(e['numeric'])]=-1e30
    fixture=pd.concat([sample,stress],ignore_index=True);a=frozen_model.predict_components(root,fixture,1);b=frozen_model.predict_components(root,fixture,37)
    for j in range(3):
        np.testing.assert_allclose(a[j],b[j],atol=TOL,rtol=0);np.testing.assert_allclose(a[j][:64],(tree,nn,p)[j][:64],atol=TOL,rtol=0)
    for bad in [x.iloc[:0],x.iloc[:2,::-1],x.iloc[:2].drop(columns=[e['features'][0]])]:
        try:frozen_model.validate_frame(bad,e)
        except ValueError:continue
        raise ValueError('Malformed schema accepted')
    for k,value in [(e['categorical'][0],-1),(e['categorical'][0],999999),(e['numeric'][0],np.inf)]:
        bad=x.iloc[:2].copy();bad.loc[:,k]=value
        try:frozen_model.validate_frame(bad,e)
        except ValueError:continue
        raise ValueError('Malformed value accepted')
    return dict(status='encoded_replay_passed',n=N,seconds=time.perf_counter()-start,max_probability_difference=float(np.abs(p-expected).max()),decision_mismatches=int(diff.sum()),checks=['All four saved estimators replayed in separate tree and NN processes','Single-row and variable batch parity','Unknown categories, missing and extreme numerical inputs','Invalid schema and values rejected'],hashes={k:sha(root/k) for k in frozen_model.MODEL_FILES},limitations='Validation scope: encoded Q4 evaluation data.')

def div(a,b):
    a,b=np.broadcast_arrays(a,b); return np.divide(a,b,out=np.zeros(a.shape,dtype=float),where=b!=0)

def sweep(y,p,extra=()):
    order=np.argsort(-p,kind='stable'); s=p[order]; v=y[order].astype(np.int64); ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]; cs=np.r_[0,np.cumsum(v)]
    t=np.unique(np.r_[np.nextafter(s[0],np.inf),s[ends],extra])[::-1]; n=np.searchsorted(-s,-t,side='right'); tp=cs[n];fp=n-tp;fn=int(y.sum())-tp;tn=len(y)-n-fn
    tpr=div(tp,tp+fn);fpr=div(fp,fp+tn); pp=div(tp,tp+fp);ip=div(tn,tn+fn);ir=1-fpr
    return pd.DataFrame(dict(threshold=t,tp=tp,tn=tn,fp=fp,fn=fn,accuracy=(tp+tn)/len(y),provider_precision=pp,provider_recall=tpr,provider_f1=div(2*tp,2*tp+fp+fn),insurer_precision=ip,insurer_recall=ir,insurer_f1=div(2*tn,2*tn+fp+fn),balanced_accuracy=(tpr+ir)/2,mcc=div(tp.astype(float)*tn-fp.astype(float)*fn,np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn))),fpr=fpr,ks=tpr-fpr,roc_distance=np.hypot(fpr,1-tpr),positive_rate=n/len(y)))

def optimum(s,key,maximize=True):
    best=s[key].max() if maximize else s[key].min(); q=s.loc[s[key]==best].copy();return q.iloc[np.argmin(abs(q.threshold-.5))].to_dict()

def score(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel();return dict(n=len(y),auc=roc_auc_score(y,p),ap_provider=average_precision_score(y,p),ap_insurer=average_precision_score(1-y,1-p),log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),accuracy=(tp+tn)/len(y),tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn))

def curves(root,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    r=frozen_model.contract(root)[0];f=load_predictions(root);y=f.actual.to_numpy(np.int8);p=f.selected_probability.to_numpy(float);t=float(r['thresholds']['selected']);b=f.incumbent_probability.to_numpy(float)
    assert len(f)==r['test_n']==540177 and f.dispute.is_unique and f.quarter.eq('2025Q4').all() and f.actual.isin([0,1]).all();assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();assert np.array_equal(p>=t,f.predicted.to_numpy());np.testing.assert_allclose(p,.75*b+.25*f.nn2_recent_probability,atol=1e-12,rtol=0)
    s=sweep(y,p,[t,.5]);a=s.loc[s.threshold==t].iloc[0].to_dict();assert a['tp']+a['tn']+a['fp']+a['fn']==len(y);assert abs(roc_auc_score(y,p)-r['evaluation']['selected']['at_half']['roc_auc'])<1e-10
    opt={k:optimum(s,k) for k in ['accuracy','balanced_accuracy','provider_f1','insurer_f1','mcc','ks']};opt['roc_distance']=optimum(s,'roc_distance',False)
    # Classification cost sensitivity across illustrative FP-to-FN cost ratios.
    costs={}
    for c in [.25,1,2,5,10]:
        q=s.assign(cost=c*s.fp+s.fn);costs[str(c)]=optimum(q,'cost',False)
    rows=[];pr=[]
    final_color="#1764ab";previous_color="#d17a28";baseline_color="#777777"
    fig,ax=plt.subplots(figsize=(7,5))
    for name,q in [('Final hybrid',p),('Previous ensemble',b)]:
        x,z,h=roc_curve(y,q,drop_intermediate=False);rows.append(pd.DataFrame(dict(model=name,fpr=x,tpr=z,threshold=h)));ax.plot(x,z,label=f'{name} (AUC {roc_auc_score(y,q):.5f})',color=final_color if name=='Final hybrid' else previous_color,ls='-' if name=='Final hybrid' else '--',lw=2 if name=='Final hybrid' else 1.5,zorder=3 if name=='Final hybrid' else 2)
    ax.plot([0,1],[0,1],':',color=baseline_color,label='Random ranking');ax.scatter(a['fpr'],a['provider_recall'],color=final_color,edgecolors='white',s=60,label=f'Selected threshold ({t:.4f})',zorder=5);k=opt['roc_distance'];ax.scatter(k['fpr'],k['provider_recall'],marker='x',color='#833b98',s=60,label='Q4 closest-to-ideal (diagnostic)',zorder=5);ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curve | 2025 Q4');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'roc.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    for ax,cls,yy,qq in [(axs[0],'Provider',y,p),(axs[1],'Insurer',1-y,1-p)]:
        for name,pp in [('Final hybrid',qq),('Previous ensemble',b if cls=='Provider' else 1-b)]:
            prec,rec,thr=precision_recall_curve(yy,pp);pr.append(pd.DataFrame(dict(model=name,positive_class=cls,precision=prec,recall=rec,threshold=np.r_[thr,np.nan])));ax.plot(rec,prec,label=f'{name} AP={average_precision_score(yy,pp):.4f}',color=final_color if name=='Final hybrid' else previous_color,ls='-' if name=='Final hybrid' else '--',lw=2 if name=='Final hybrid' else 1.5,zorder=3 if name=='Final hybrid' else 2)
        ax.axhline(yy.mean(),ls=':',color=baseline_color,label=f'Prevalence ({yy.mean():.2%})');ax.set(xlabel='Recall',ylabel='Precision',title=cls+' wins',ylim=(0,1.02));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'precision_recall.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));grid=sweep(y,p,np.linspace(0,1,501));grid=grid[grid.threshold.isin(np.linspace(0,1,501))];
    labels={'accuracy':'Accuracy','balanced_accuracy':'Balanced accuracy','provider_f1':'Provider F1','insurer_f1':'Insurer F1','mcc':'MCC'}
    for key,label in labels.items():ax.plot(grid.threshold,grid[key],label=label)
    grid.to_csv(out/'threshold_grid.csv',index=False);ax.axvline(t,ls='--',color=baseline_color,label=f'Selected threshold ({t:.4f})');ax.set(xlabel='Provider-win probability threshold',ylabel='Metric value',title='Threshold sensitivity | 2025 Q4',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8,loc='lower center',ncol=2);fig.tight_layout();fig.savefig(out/'thresholds.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,5))
    cm=np.array([[a['tn'],a['fp']],[a['fn'],a['tp']]])
    share=div(cm,cm.sum(axis=1,keepdims=True))
    labels=[['TN','FP'],['FN','TP']]
    im=ax.imshow(share,cmap='Blues',vmin=0,vmax=1)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Insurer','Provider'],yticklabels=['Insurer','Provider'],xlabel='Predicted outcome',ylabel='Actual outcome',title=f'Confusion matrix | Threshold {t:.4f}')
    from matplotlib.ticker import PercentFormatter
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04,format=PercentFormatter(1),label='Share of actual class')
    for i in range(2):
        for j in range(2):
            color='white' if share[i,j]>.6 else 'black'
            ax.text(j,i-.20,labels[i][j],ha='center',va='center',color=color,fontsize=15,fontweight='bold')
            ax.text(j,i+.08,f'{int(cm[i,j]):,}\n{share[i,j]:.2%}',ha='center',va='center',color=color,fontsize=12)
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=180);plt.close(fig)
    idx=np.lexsort((f.dispute.to_numpy(),-p));cum=np.cumsum(y[idx]);n=np.unique(np.r_[np.arange(1,len(y)+1,1000),np.ceil(len(y)*np.arange(.01,1.01,.01)).astype(int),len(y)]);n=n[n<=len(y)];g=pd.DataFrame(dict(selected=n,coverage=n/len(y),wins=cum[n-1],gain=cum[n-1]/y.sum(),win_rate=cum[n-1]/n,lift=(cum[n-1]/n)/y.mean()));g.to_csv(out/'gains_lift.csv',index=False)
    # The ideal ranking places all observed provider wins ahead of insurer wins.
    prevalence=float(y.mean())
    coverage=np.unique(np.r_[np.linspace(0,1,501),prevalence])
    ideal_gain=np.minimum(coverage/prevalence,1.0)
    ideal_lift=np.divide(ideal_gain,coverage,out=np.full_like(coverage,1/prevalence),where=coverage>0)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    axs[0].plot(g.coverage,g.gain,color=final_color,lw=2,label='Final hybrid')
    axs[0].plot(coverage,ideal_gain,'--',color=previous_color,label='Ideal ranking')
    axs[0].plot([0,1],[0,1],':',color=baseline_color,label='Random ranking')
    axs[0].set(xlabel='Fraction selected',ylabel='Fraction of all provider wins captured',title='Cumulative gains',xlim=(0,1),ylim=(0,1.03))
    axs[0].legend(fontsize=8,loc='lower right')
    axs[1].plot(g.coverage,g.lift,color=final_color,lw=2,label='Final hybrid')
    axs[1].plot(coverage[1:],ideal_lift[1:],'--',color=previous_color,label='Ideal ranking')
    axs[1].axhline(1,ls=':',color=baseline_color,label='Random ranking')
    axs[1].set(xlabel='Fraction selected',ylabel='Lift vs population prevalence',title='Cumulative lift',xlim=(0,1))
    axs[1].legend(fontsize=8,loc='lower left')
    fig.tight_layout();fig.savefig(out/'gains_lift.png',dpi=180);plt.close(fig)
    bins=pd.cut(p,np.linspace(0,1,11),include_lowest=True);cal=pd.DataFrame({'bin':bins,'actual':y,'score':p}).groupby('bin',observed=True).agg(n=('actual','size'),observed=('actual','mean'),predicted=('score','mean')).reset_index();cal.to_csv(out/'calibration.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'--',label='Ideal');ax.plot(cal.predicted,cal.observed,'o-',label='Hybrid');ax.set(xlabel='Mean predicted probability',ylabel='Observed provider win rate',title='Reliability diagram');ax.legend();fig.tight_layout();fig.savefig(out/'calibration.png',dpi=180);plt.close(fig)
    # Assign confusion-matrix categories using observed outcomes and predicted labels.
    f['classification']=np.where(y==1,np.where(p>=t,'TP','FN'),np.where(p>=t,'FP','TN'))
    native=[]
    for file,models in [('push90_report.json',['global','specialist']),('best_report.json',['lightgbm'])]:
        d=frozen_model.read(root/'model_config.json')['training'][{'push90_report.json':'push90','best_report.json':'best'}[file]]
        for name in models:
            m=d['models'][name];imp=m['importance'];native.extend(dict(model=name,feature=k,importance=v,importance_type=m.get('importance_type','CatBoost PredictionValuesChange')) for k,v in imp.items())
    ni=pd.DataFrame(native);ni.to_csv(out/'tree_native_importance.csv',index=False);fig,axs=plt.subplots(1,3,figsize=(15,6));
    for ax,(name,q) in zip(axs,ni.groupby('model',sort=False)):
        z=q.nlargest(10,'importance').sort_values('importance');ax.barh(z.feature,z.importance);ax.set_title(name+' (native)');ax.tick_params(axis='y',labelsize=8)
    fig.tight_layout();fig.savefig(out/'tree_native_importance.png',dpi=180);plt.close(fig)
    # Compare ensemble components at a common classification threshold.
    components={k:score(y,f[k+'_probability'].to_numpy(float),t) for k in ['incumbent','nn2_recent','selected']};
    report=dict(status='complete_retrospective',threshold_frozen=t,selected=score(y,p,t),operating_point=a,optimal_Q4_diagnostic_only=opt,illustrative_cost_optima_Q4_only=costs,components_at_common_threshold=components,notes=['The closest-to-ideal ROC operating point minimizes Euclidean distance to (0,1).','Alternative Q4 operating points are retrospective diagnostics. The development-selected threshold remains unchanged.','Native tree importances are not comparable across model types and are not ensemble feature importance.','Grouped permutation uses the four frozen estimators and encoded features.'])
    (out/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({k: {x:round(v[x],6) for x in ['threshold','accuracy','provider_recall','insurer_recall','balanced_accuracy','mcc']} for k,v in {'frozen':a,**opt}.items()},indent=2));return f

def importance(root,f,n=10000,repeats=3):
    r,e,pe,prep=frozen_model.contract(root);x=frozen_model.evaluation_features(root);frozen_model.validate_frame(x,e);require(len(x)==len(f),'Evaluation alignment mismatch')
    require(n>1 and repeats>0,'Invalid importance parameters')
    rng=np.random.default_rng(42);idx=np.sort(rng.choice(len(f),min(n,len(f)),replace=False));x=x.iloc[idx].reset_index(drop=True);y=f.actual.to_numpy()[idx];t=r['thresholds']['selected'];cols=list(x.columns)
    groups={
      'financial': [k for k in cols if k in prep['numeric'] and not k.startswith('initiation_') and k not in ['distinct_specialties','distinct_places','distinct_states','dominant_service_share']] + [k for k in cols if k.endswith('_raw_states') or k=='both_offers'],
      'IDRE and associated interactions': [k for k in cols if 'idre' in k],
      'organization and related interactions': [k for k in cols if any(z in k for z in ['provider_domain','payer_domain','provider_group','provider_npi','peer_idre_org']) or k in ['provider','payer']],
      'clinical and service': [k for k in cols if any(z in k for z in ['service','specialty','clinical','code_type','air_vehicle','place','state']) and not k.endswith('_raw_states')],
      'calendar': [k for k in cols if k.startswith('initiation_')],
      'dispute structure': [k for k in cols if k in ['source_kind','initiator','dispute_type','size_band','total_item_count','decision_item_count','component_item_count','distinct_service_codes','bundle_present','distinct_specialties','distinct_places','distinct_states','dominant_service_share','plan_type','practice_size','idre_x_plan_type']],
      'financial missingness': [k for k in cols if k.endswith('_raw_states') or any(z in k for z in ['_coverage','_share_NA','_share_NR','_share_PLUS','_share_ZERO','_share_STAR']) or k=='both_offers'],
      'peer percentiles and support':[k for k in cols if k.startswith('peer_')]}
    def predict(z): return frozen_model.predict_components(root,z,2048)[2]
    base=predict(x);np.testing.assert_allclose(base,f.selected_probability.to_numpy()[idx],atol=TOL,rtol=0);baseline=score(y,base,t)
    rows=[]
    for name,gg in groups.items():
        gg=list(dict.fromkeys(gg));require(bool(gg),'Empty feature group')
        for rep in range(repeats):
            z=x.copy();z[gg]=x.iloc[rng.permutation(len(x))][gg].reset_index(drop=True);p=predict(z);a=score(y,p,t)
            rows.append(dict(group=name,repeat=rep,n=len(y),columns=len(gg),auc_drop=baseline['auc']-a['auc'],accuracy_drop=baseline['accuracy']-a['accuracy'],log_loss_increase=a['log_loss']-baseline['log_loss'],insurer_ap_drop=baseline['ap_insurer']-a['ap_insurer']))
        print('Importance:',name,flush=True)
    q=pd.DataFrame(rows).groupby('group').agg({k:['mean','std'] for k in ['auc_drop','accuracy_drop','log_loss_increase','insurer_ap_drop']});q.columns=['_'.join(k) for k in q.columns]
    return dict(status='recomputed',n=len(y),repeats=repeats,seed=42,baseline=baseline,groups=groups,trials=rows,summary=json.loads(q.reset_index().to_json(orient='records')),limitations='Overlapping marginal permutations can create unrealistic combinations; not causal, additive or raw-pipeline ablations.')


def report_html(report,plots):
    a=report['validation']['selected'];cm=a['confusion'];d=report['diagnostics'];imp=report.get('importance') or {}
    table=pd.DataFrame([{'metric':'Accuracy','value':f"{a['accuracy']:.4%}"},{'metric':'ROC-AUC','value':f"{a['roc_auc']:.6f}"},{'metric':'Log loss','value':f"{a['log_loss']:.6f}"},{'metric':'Balanced accuracy','value':f"{a['balanced_accuracy']:.4%}"},{'metric':'TP / TN / FP / FN','value':f'{cm[1][1]:,} / {cm[0][0]:,} / {cm[0][1]:,} / {cm[1][0]:,}'},{'metric':'Replay','value':report['validation']['replay']['status']}])
    sections=['<!doctype html><html lang="en"><meta charset="utf-8"><title>IDR frozen model evaluation</title><style>body{max-width:1050px;margin:40px auto;padding:0 18px;font:16px system-ui;color:#182438}h1,h2{color:#1f3851}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d8dfe5;padding:7px;text-align:left}img{max-width:100%;height:auto}section{margin:30px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><body><h1>Federal IDR | Frozen model evaluation</h1><p>Evaluation cohort: 540,177 disputes from Q4 2025. Positive class: provider victory.</p>',table.to_html(index=False,escape=True),'<h2>Operating Point Analysis</h2>',pd.DataFrame(d['optimal_Q4_diagnostic_only']).T[['threshold','accuracy','provider_recall','insurer_recall','balanced_accuracy','mcc']].to_html(float_format=lambda x:f'{x:.6f}',escape=True)]
    plot_titles={'calibration':'Probability Calibration','confusion_matrix':'Confusion Matrix','gains_lift':'Cumulative Gains and Lift','precision_recall':'Precision–Recall Curves','roc':'ROC Curve','thresholds':'Threshold Sensitivity','tree_native_importance':'Native Tree Feature Importance'}
    for p in sorted(plots.glob('*.png')):
        title=html.escape(plot_titles.get(p.stem,p.stem.replace('_',' ').title()))
        sections.append(f'<section><h2>{title}</h2><img alt="{title}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"></section>')
    if imp.get('summary'):
        sections+=['<h2>Ensemble Grouped Permutation Importance</h2>',pd.DataFrame(imp['summary']).to_html(index=False,escape=True,float_format=lambda x:f'{x:.6f}')]
    sections.append('</body></html>')
    return '\n'.join(sections)


def run(root, replay_models=True, rerun_importance=False, sample=10000, repeats=3, batch=8192, previous_importance=None):
    root=Path(root).resolve();validation=audit(root);validation['peer_reference_arrays_verified']=frozen_model.reference_checks(root)
    validation['replay']=replay(root,batch) if replay_models else {'status':'not_executed'}
    # Reuse existing permutation importance results unless recomputation is requested.
    old=root/'evaluation_report.json'
    imp=previous_importance
    if imp is None and old.exists(): imp=frozen_model.read(old).get('importance')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);f=curves(root,tmp)
        if rerun_importance:imp=importance(root,f,sample,repeats)
        tables={p.stem:json.loads(pd.read_csv(p).to_json(orient='records')) for p in tmp.glob('*.csv')}
        report=dict(schema='idr-evaluation-v2',validation=validation,diagnostics=frozen_model.read(tmp/'diagnostics.json'),tables=tables,importance=imp)
        rendered=report_html(report,tmp)
        # Publish only complete reports.
        frozen_model.save(root/'evaluation_report.json',report)
        target=root/'evaluation_report.html';pending=target.with_suffix('.tmp');pending.write_text(rendered);pending.replace(target)
    print('Accuracy:',validation['selected']['accuracy'],'AUC:',validation['selected']['roc_auc'],'Replay:',validation['replay']['status'])
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('outputs/idr'));ap.add_argument('--metrics-only',action='store_true',help='Evaluate saved predictions without repeating model inference');ap.add_argument('--importance',action='store_true');ap.add_argument('--sample',type=int,default=10000);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--batch',type=int,default=8192);a=ap.parse_args()
    run(a.root,not a.metrics_only,a.importance,a.sample,a.repeats,a.batch)
if __name__=='__main__':main()
