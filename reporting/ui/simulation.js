// The two rankings use identical staff and time budgets.
function simulate(staff=state.staff,handling=state.handling,productive=state.productive){
 const slots=Math.floor(productive*60/handling),cap=staff*slots,results={};
 for(const policy of [T,E]){
  const ranked=O.ranking[policy];
  const selected=ranked.slice(0,cap).map(id=>cases.get(id));
  results[policy]={
   policy,selected,assigned:selected.length,amount:total(selected,'amount_usd'),
   expected:total(selected,'expected_usd'),capacityExcluded:ranked.length-selected.length,
   noPositive:O.queue.length-ranked.length,assignedHours:selected.length*handling/60
  };
 }
 const analysts=Array.from({length:staff},(_,i)=>({id:'A'+String(i+1).padStart(3,'0'),queue:[]}));
 results[E].selected.forEach((row,i)=>analysts[i%staff].queue.push(row));
 for(const a of analysts){
  a.amount=total(a.queue,'amount_usd');
  a.expected=total(a.queue,'expected_usd');
  a.used=a.queue.length*handling/60;
  a.remaining=productive-a.used;
 }
 return {results,analysts,slots,cap,available:staff*productive};
}
function staffingControls(){
 return `<div class="controls">
 ${range('staff','Available analysts',1,Math.max(100,scenario.analyst_count),1,state.staff)}
 ${range('handling','Minutes per dispute',5,120,5,state.handling)}
 ${range('productive','Productive hours/day',2,8,.5,state.productive)}
 <button class="reset" data-action="reset">Reset saved scenario</button></div>`;
}
// Reconcile the private queue to the exported baseline before showing any results.
function assertDefault(){
 if(demo)return;
 const sim=simulate(scenario.analyst_count,scenario.minutes_per_case,scenario.productive_minutes/60);
 const close=(a,b)=>Math.abs(a-b)<=Math.max(1e-5,Math.abs(b)*1e-9);
 for(const saved of O.daily){
  const r=sim.results[saved.policy];
  if(r.assigned!==saved.assigned_cases||!close(r.expected,saved.expected_usd)||
   !close(r.amount,saved.amount_usd)||!close(r.assignedHours,saved.assigned_hours)){
    throw Error('Allocation does not reconcile with saved policy '+saved.policy);
  }
 }
 for(const a of sim.analysts){
  const w=O.workload.find(w=>w.analyst_id===a.id);
  if(!w||a.queue.length!==w.assigned_cases||!close(a.expected,w.expected_usd)||
   !close(a.amount,w.amount_usd)||!close(a.used,w.assigned_hours)){
    throw Error('Workload does not reconcile: '+a.id);
  }
  a.queue.forEach((row,i)=>{
   if(row.analyst!==a.id||row.queue_position!==i+1)throw Error('Saved assignment differs: '+row.case);
  });
 }
}
