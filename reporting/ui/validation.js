function prediction(){
 const p=D.prediction,m=p.metrics;
 const diag={name:'Perfect calibration',color:'#889fa7',points:[[0,0],[1,1]]};
 const roc=line([{name:'ROC',color:colors[E],points:p.roc},{...diag,name:'Chance'}],
   {xLabel:'False positive rate',yLabel:'True positive rate'});
 const pr=line([{name:'Provider wins',color:colors[E],points:p.precision_recall_provider},
   {name:'Insurer wins',color:colors[P],points:p.precision_recall_insurer}],
   {xLabel:'Recall',yLabel:'Precision'});
 const calibration=line([{name:'Observed',color:colors[E],
   points:p.calibration.filter(r=>r.n>0).map(r=>[r.predicted,r.observed])},diag],
   {xLabel:'Mean predicted probability',yLabel:'Observed provider win rate'});
 const performance=table(['Class','Precision','Recall','F1','Average precision'],[
   ['Provider wins',pct(m.provider_precision),pct(m.provider_recall),pct(m.provider_f1),m.ap_provider.toFixed(4)],
   ['Insurer wins',pct(m.insurer_precision),pct(m.insurer_recall),pct(m.insurer_f1),m.ap_insurer.toFixed(4)]]);
 const matrix=table(['Actual / predicted','Insurer wins','Provider wins'],
   ['Insurer wins','Provider wins'].map((label,i)=>[label,...m.confusion[i].map((v,j)=>
     i===j?badge(num(v)):num(v))]));
 const bins=table(['Bin','Cases','Mean prediction','Observed','Absolute gap'],
   p.calibration.map(r=>[num(r.bin),num(r.n),pct(r.predicted),pct(r.observed),pct(r.gap)]));
 const subset=table(['Subset','Cases','Accuracy','ROC-AUC','Balanced accuracy','Brier'],
   Object.entries(p.subsets).map(([k,r])=>[esc(titleize(k)),num(r.n),pct(r.accuracy),
     r.roc_auc?.toFixed(4)??'—',pct(r.balanced_accuracy),r.brier?.toFixed(4)??'—']));
 const groups=[...p.importance].sort((a,b)=>b.auc_drop_mean-a.auc_drop_mean);
 const importance=bars(groups.map(r=>({name:titleize(r.group),value:r.auc_drop_mean,
   color:r.auc_drop_mean>=0?colors[E]:'#b78148'})),v=>v.toFixed(4));
 const ranks=table(['Feature group','Mean AUC drop','SD'],groups.map(r=>
   [esc(titleize(r.group)),r.auc_drop_mean.toFixed(4),r.auc_drop_std.toFixed(4)]));
 return cards(metric('Accuracy',pct(m.accuracy),'','','check','','',true),
   metric('ROC-AUC',m.roc_auc.toFixed(4)),metric('Balanced accuracy',pct(m.balanced_accuracy)),
   metric('Brier score',m.brier.toFixed(4)),metric('Expected calibration error',pct(m.ece)),
   metric('Majority baseline accuracy',pct(p.majority_accuracy)))
 +`<div class="cols">${panel('ROC curve',roc,'',badge('AUC '+m.roc_auc.toFixed(4)))}${panel('Precision–recall curves',pr)}</div>`
 +`<div class="cols">${panel('Classification performance',performance,`Frozen Q4 cohort of ${num(m.n)} disputes. Provider threshold ${p.threshold.toFixed(6)}. Log loss ${m.log_loss.toFixed(4)}.`)}${panel('Confusion matrix',matrix,'Highlighted cells show correct predictions.')}</div>`
 +panel('Probability calibration',calibration+bins,p.curve_note)
 +panel('Performance by retrospective subset',subset)
 +panel('Grouped permutation importance',`<div class="cols"><div>${importance}</div>${ranks}</div>`,p.importance_note);
}
function monetary(){
 const rows=D.monetary.metrics;
 const r=rows.find(x=>x.target==='provider_payment'&&x.stage==='recovery_value');
 const summary=r?bars([{name:'Observed anonymous total',value:r.observed_total,color:colors[T]},
   {name:'Estimated total',value:r.estimated_total,color:colors[E]}],usdM)
   +cards(metric('WAPE',pct(r.wape)),metric('Relative total bias',pct(r.relative_total_bias)),
     metric('Mean absolute error',money(r.mae))):'<p>No provider payment validation available.</p>';
 const details=table(['Target','Method','Evaluated','Coverage','MAE','Median AE','WAPE','Bias','Observed total','Estimated total'],
  rows.map(row=>[esc(titleize(row.target)),esc(titleize(row.method)),num(row.evaluated),pct(row.coverage),
   money(row.mae),money(row.median_absolute_error),pct(row.wape),pct(row.relative_total_bias),
   money(row.observed_total),money(row.estimated_total)]));
 return panel('Provider positive payment: observed vs estimated',summary)
 +panel('Monetary estimation validation',details,'Validation uses anonymous records without links to individual recoveries.')
 +notes('Monetary validation scope',MONETARY_SCOPE);
}
function statistics(){
 const rs=D.statistical.intervals;
 const overlap=table(['Population','Selected per policy','Common cases','Replaced per policy','Incremental estimate','Relative improvement'],
  Object.values(scopes).map(s=>{
   const r=rs.find(r=>r.population===s);
   return [esc(s),num(r.selected_cases),num(r.selected_cases-r.changed_cases_each),
     num(r.changed_cases_each),money(r.incremental_usd),pct(r.incremental_rate)];
  }));
 return panel('Cluster bootstrap · 10% capacity',intervals(rs))
   +panel('Portfolio overlap and tail sensitivity',overlap)
   +panel('Decision',`<p>${esc(D.statistical.trial_design.decision)}</p>`)
   +notes('Statistical evaluation scope',STATISTICAL_SCOPE);
}
function model(){
 const tabs=[['prediction','Prediction'],['monetary','Monetary estimation'],
   ['policy','Selection policies'],['statistics','Statistical validation']];
 const tabsHtml=tabs.map(([id,label])=>`<button role="tab" aria-selected="${state.tab===id}" data-tab="${id}">${esc(label)}</button>`).join('');
 return head('Model & validation','Frozen predictions, anonymous monetary validation and retrospective statistical analysis')
  +`<div class="tabs" role="tablist" aria-label="Validation sections">${tabsHtml}</div>`
  +({prediction,monetary,policy,statistics}[state.tab]());
}
