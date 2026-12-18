#!/usr/bin/env python3
"""Compare direct and component-based incremental payment estimation.

Anonymous monetary observations support training and proxy validation. Identified
records receive scenario estimates only; no anonymous record-level linkage is used.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from . import amounts as base
except ImportError:
    import amounts as base

VERSION = '1.0.0'
SIDES = ('provider', 'insurer')
TARGETS = tuple(f'{side}_{kind}' for side in SIDES for kind in ('payment','refund'))
METHODS = ('component', 'direct_tweedie', 'two_part')


def targets(frame):
    result = {}
    for side in SIDES:
        net = frame[side].to_numpy(float) - frame.initial.to_numpy(float) - frame.costshare.to_numpy(float)
        result[side+'_payment'] = np.maximum(net, 0.)
        result[side+'_refund'] = np.maximum(-net, 0.)
    return result


def support(refs, side):
    return np.isfinite(refs[side]) & np.isfinite(refs['initial']) & np.isfinite(refs['costshare'])


def features(frame, tables, vocab):
    refs, _ = base.reference_apply(frame, tables)
    rec = base.reconstruct(frame, refs)
    return base.design(frame, refs, rec, vocab), refs, rec


def settings(args):
    return dict(n_estimators=args.trees, learning_rate=.05, num_leaves=63,
                min_child_samples=100, reg_lambda=2., colsample_bytree=.9,
                random_state=base.SEED, n_jobs=args.threads, verbosity=-1,
                deterministic=True, force_col_wise=True)


def fit_regression(x, y, xd, yd, args, objective):
    import lightgbm as lgb
    if np.all(y == y[0]):
        return float(y[0])
    kw = {'tweedie_variance_power': 1.5} if objective == 'tweedie' else {}
    m = lgb.LGBMRegressor(objective=objective, **settings(args), **kw)
    opts = {}
    if len(yd):
        opts = dict(eval_set=[(xd,yd)], callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
    m.fit(x, y, categorical_feature=base.CATS, **opts)
    return m


def fit_occurrence(x, y, xd, yd, args):
    import lightgbm as lgb
    if np.all(y == y[0]):
        return float(y[0])
    m = lgb.LGBMClassifier(objective='binary', **settings(args))
    opts = {}
    if len(yd):
        opts = dict(eval_set=[(xd,yd)], callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
    m.fit(x, y, categorical_feature=base.CATS, **opts)
    return m


def predict(m, x, probability=False):
    if isinstance(m, (int,float)):
        return np.full(len(x), m, dtype=float)
    if probability:
        return m.predict_proba(x, num_iteration=m.best_iteration_)[:,1]
    return np.maximum(m.predict(x, num_iteration=m.best_iteration_), 0.)


def fit_direct(x, xd, ref, rd, fit, dev, args):
    models = {}
    yt, yd = targets(fit), targets(dev)
    for k in TARGETS:
        side = k.split('_')[0]
        y, v = yt[k], yd[k]
        mf = support(ref, side) & np.isfinite(y)
        md = support(rd, side) & np.isfinite(v)
        base.require(mf.sum() >= args.min_support and md.any(), f'Insufficient observations: {k}')
        positive = mf & (y > 0)
        vd = md & (v > 0)
        mean = fit_regression(x.loc[mf], y[mf], xd.loc[md], v[md], args, 'tweedie')
        occurrence = fit_occurrence(x.loc[mf], (y[mf]>0).astype(int), xd.loc[md], (v[md]>0).astype(int), args)
        severity = (fit_regression(x.loc[positive], y[positive], xd.loc[vd], v[vd], args, 'gamma')
                    if positive.any() else 0.)
        models[k] = (mean, occurrence, severity)
        print(f'{k}: {mf.sum():,} fit observations; {positive.sum():,} positive', flush=True)
    return models


def options(frame, x, refs, rec, components, vocab, chosen_components, direct):
    amounts = base.candidates(frame, refs, rec, components, vocab)
    amounts = {c: amounts[c][chosen_components[c]] for c in base.AMOUNTS}
    existing = targets(pd.DataFrame(amounts))
    result = {}
    for k in TARGETS:
        mask = support(refs,k.split('_')[0])
        mean, occurrence, severity = direct[k]
        p = predict(occurrence,x,True)
        base.require(np.all((p>=0)&(p<=1)), f'Invalid occurrence estimates: {k}')
        result[k] = {name: np.where(mask, values, np.nan) for name,values in {
            'component':existing[k], 'direct_tweedie':predict(mean,x),
            'two_part':p*predict(severity,x)}.items()}
    return result


def ranking(y, p, mask):
    # Compare dollar concentration at fixed case counts on identical observed rows.
    y,p = np.asarray(y)[mask], np.asarray(p)[mask]
    n = len(y)
    if not n:
        return []
    order = np.argsort(-p, kind='stable')
    ideal = np.argsort(-y, kind='stable')
    total = float(y.sum())
    rows=[]
    for fraction in (.01,.05,.10,.25,.50):
        count=max(1,int(np.ceil(fraction*n)))
        amount=float(y[order[:count]].sum())
        oracle=float(y[ideal[:count]].sum())
        rows.append(dict(coverage=fraction, count=count, observed_dollars=amount,
                         random_expected_dollars=total*count/n, oracle_dollars=oracle,
                         share_of_available_dollars=amount/total if total>0 else None))
    return rows


def compare(frame, preds, *, choose=False, selected=None):
    truth=targets(frame)
    result={}
    picks={}
    for k in TARGETS:
        y=truth[k]
        common=np.isfinite(y) & np.logical_and.reduce([np.isfinite(p) for p in preds[k].values()])
        base.require(common.any(), f'No common evaluation support: {k}')
        # All candidates evaluated on precisely the same observed rows.
        scores={name:base.metrics(y[common],p[common]) for name,p in preds[k].items()}
        valid=[name for name in METHODS if scores[name]['selection_score'] is not None]
        pick=(min(valid,key=lambda name:scores[name]['selection_score']) if valid else min(METHODS,key=lambda name:scores[name]['mae'])) if choose else selected[k]
        picks[k]=pick
        result[k]={'selected':pick,'known_rows':int(np.isfinite(y).sum()),'common_rows':int(common.sum()),
                   'positive_rows':int((y[common]>0).sum()),'methods':scores}
        if not choose:
            # Tail statistics are diagnostics; no monetary observations are removed.
            cutoff=float(np.quantile(y[common],.99))
            tail=common & (y>cutoff)
            result[k]['actual_p99']=cutoff
            result[k]['above_p99_rows']=int(tail.sum())
            result[k]['above_p99_exposure_share']=float(y[tail].sum()/y[common].sum()) if y[common].sum()>0 else None
            result[k]['above_p99']={name:base.metrics(y[tail],p[tail]) for name,p in preds[k].items()}
            result[k]['ranking']={name:ranking(y,p,common) for name,p in preds[k].items()}
    # Signed net transfers use selected positive-payment and refund predictions.
    for side in SIDES:
        a,b=side+'_payment',side+'_refund'
        y=truth[a]-truth[b]
        selected_net=preds[a][picks[a]]-preds[b][picks[b]]
        component_net=preds[a]['component']-preds[b]['component']
        common=np.isfinite(y)&np.isfinite(selected_net)&np.isfinite(component_net)
        result[side+'_net']={'selected':base.metrics(y[common],selected_net[common]),
                             'component':base.metrics(y[common],component_net[common])}
    return result,picks


def run(args):
    q3,source3=base.read_source(args.raw,3,'offers',base.ANONYMOUS,chunk_size=args.chunk_size)
    q3=base.pseudo_ratios(q3,args.min_support)
    tables,vocab,components,chosen,_,split=base.fit_finance(q3,args.min_support,args.threads,args.trees)
    mask=base.split_development(q3)
    fit=q3.loc[mask].reset_index(drop=True);dev=q3.loc[~mask].reset_index(drop=True)
    del q3
    x,r,_=features(fit,tables,vocab);xd,rd,recd=features(dev,tables,vocab)
    direct=fit_direct(x,xd,r,rd,fit,dev,args)
    del x,r,fit;gc.collect()
    pdv=options(dev,xd,rd,recd,components,vocab,chosen,direct)
    development,picks=compare(dev,pdv,choose=True)
    del pdv,xd,rd,recd,dev;gc.collect()
    q4,source4=base.read_source(args.raw,4,'offers',base.ANONYMOUS,chunk_size=args.chunk_size)
    q4=base.pseudo_ratios(q4,args.min_support)
    x,r,rec=features(q4,tables,vocab)
    p4=options(q4,x,r,rec,components,vocab,chosen,direct)
    validation,_=compare(q4,p4,selected=picks)
    del x,r,rec,p4,q4;gc.collect()
    # Identified-record scenario estimates are restricted to single decision lines
    # with evidence for both offers, matching the original supported cohort.
    frozen=base.load_frozen(args.predictions)
    ids=set(frozen.dispute)
    parts=[]
    for k in ('air','emergency'):
        f,_=base.read_source(args.raw,4,k,base.IDENTIFIED,ids=ids,chunk_size=args.chunk_size)
        for c in base.CATS+['line_winner','dispute_winner','default_status']:
            f[c]=f[c].astype('string')
        parts.append(f)
    lines=pd.concat(parts,ignore_index=True);del parts
    lines,_,_=base.validate_identified(lines,frozen)
    counts=lines.groupby('dispute',sort=False).size()
    single=lines[lines.dispute.isin(counts.index[counts.eq(1)])].copy()
    both=(single.p_rel.notna()|single.p_q.notna())&(single.i_rel.notna()|single.i_q.notna())
    single=single.loc[both].reset_index(drop=True);del lines
    x,r,rec=features(single,tables,vocab)
    opts=options(single,x,r,rec,components,vocab,chosen,direct)
    output=single[['dispute']].copy()
    for k in TARGETS:
        for method in METHODS:
            output[k+'__'+method]=opts[k][method]
        output[k+'__selected']=opts[k][picks[k]]
    supported=np.logical_and.reduce([np.isfinite(output[k+'__selected']) for k in TARGETS])
    output=output.loc[supported].merge(frozen,on='dispute',validate='one_to_one')
    # Outcome labels are carried only for retrospective evaluation; no financial
    # estimate or method selection uses actual winner or default status.
    report={'version':VERSION,'sources':[source3,source4],
            'prediction_sha256':base.sha256(args.predictions),'q3_split':split,
            'configuration':{'min_support':args.min_support,'trees':args.trees,'threads':args.threads,
                             'selection_objective':'Q3 WAPE + absolute exposure-normalized aggregate bias'},
            'component_methods':chosen,'selected_methods':picks,'q3_development':development,
            'q4_anonymous_validation':validation,'identified_supported_single_line_disputes':len(output),
            'limitations':['Financial validation uses recomputed anonymous ratio proxies; identified-record monetary accuracy is not observed.',
                           'All estimated values describe payment or refund scenarios, not cash collections or company revenue.',
                           'The positive-payment and refund estimates are marginal conditional expectations, not a joint realized outcome distribution.',
                           'No assumptions about mixed-winner batches or missing opposing offers are used for selection-ready estimates.',
                           'Q4 results are retrospective and the period has been examined previously.']}
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='recovery_values_',dir=args.out) as d:
        t=Path(d)
        base.write_npz(output,t/'recovery_values.npz')
        (t/'value_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        for name in ('recovery_values.npz','value_validation.json'):
            os.replace(t/name,args.out/name)
    print(json.dumps({'selected_methods':picks,'supported_single_line_disputes':len(output)},indent=2),flush=True)
    print('Report:',args.out/'value_validation.json',flush=True)


META = ('dispute', 'quarter', 'actual', 'default_status', 'selected_probability', 'incumbent_probability')
EXPECTED_Q4_N = 540177
EXPECTED_Q4_WINS = 453260


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(candidates, validation, predictions):
    report = json.loads(Path(validation).read_text())
    hashes = {k: digest(p) for k, p in [('candidates', candidates), ('validation', validation), ('predictions', predictions)]}
    require(hashes['predictions'] == report['prediction_sha256'], 'Frozen prediction checksum does not match monetary validation')
    picks = report['selected_methods']
    require(set(picks) == set(TARGETS), 'Unexpected selected monetary targets')
    with np.load(predictions, allow_pickle=False) as z:
        frozen = pd.DataFrame({c: z['p__' + c] for c in META})
    require(len(frozen) == EXPECTED_Q4_N and frozen.dispute.is_unique and frozen.actual.isin([0, 1]).all()
            and int(frozen.actual.sum()) == EXPECTED_Q4_WINS and frozen.quarter.eq('2025Q4').all(), 'Frozen Q4 cohort mismatch')
    with np.load(candidates, allow_pickle=False) as z:
        cols = list(META)
        for target in TARGETS:
            pick = picks[target]
            require(pick in ('component', 'direct_tweedie', 'two_part'), f'Unknown method: {pick}')
            dev = report['q3_development'][target]
            scores = {k: v['selection_score'] for k, v in dev['methods'].items() if v['selection_score'] is not None}
            require(pick == dev['selected'] and (not scores or scores[pick] == min(scores.values())), f'Q3 selection mismatch: {target}')
            chosen = z[target + '__selected']
            require(np.array_equal(chosen, z[target + '__' + pick]), f'Selected monetary values mismatch: {target}')
            cols.extend([target + '__selected', target + '__component'])
        f = pd.DataFrame({c: z[c] for c in cols})
    require(len(f) == int(report['identified_supported_single_line_disputes']) and len(f) > 0, 'Supported cohort count mismatch')
    require(f.dispute.is_unique and f.dispute.astype(str).str.strip().ne('').all(), 'Invalid dispute identifiers')
    aligned = frozen.set_index('dispute').reindex(f.dispute)
    require(aligned.quarter.notna().all(), 'Monetary candidate outside frozen cohort')
    for c in META[1:]:
        require(np.array_equal(f[c].to_numpy(), aligned[c].to_numpy()), f'Frozen metadata mismatch: {c}')
    for c in ('selected_probability', 'incumbent_probability'):
        require(np.isfinite(f[c]).all() and f[c].between(0,1).all(), f'Invalid probability: {c}')
    for c in [c for c in cols if '__' in c]:
        require(np.isfinite(f[c]).all() and f[c].ge(0).all(), f'Invalid monetary values: {c}')
    return f.sort_values('dispute', kind='stable').reset_index(drop=True), report, hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/cms_idr'))
    p.add_argument('--predictions',type=Path,default=Path('outputs/idr/evaluation_dataset.npz'))
    p.add_argument('--out',type=Path,default=Path('outputs/selection'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--trees',type=int,default=250)
    p.add_argument('--min-support',type=int,default=30)
    p.add_argument('--chunk-size',type=int,default=150000)
    a=p.parse_args()
    base.require(a.threads>=1 and a.trees>=1 and a.min_support>=10 and a.chunk_size>=1,'Invalid execution settings')
    run(a)

if __name__=='__main__':
    main()
