// Public queue is deterministic and uses no case-level values from the source.
function demoDay(source){
 let seed=2025;
 function next(){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0;
  return seed/4294967296;
 }
 const queue=Array.from({length:source.daily[0].candidate_count},(_,i)=>{
  const probability=.25+.745*next()**.4,amount_usd=Math.round(100+next()**8*65000);
  return {case:'DEMO-'+String(i+1).padStart(4,'0'),amount_usd,probability,expected_usd:probability*amount_usd};
 });
 const ranked=field=>[...queue].sort((a,b)=>b[field]-a[field]).map(d=>d.case);
 return {...source,queue,ranking:{[T]:ranked('amount_usd'),[E]:ranked('expected_usd')}};
}
const disclaimer=()=>demo?'<div class="notice"><b>Synthetic queue.</b> The staffing simulator and individual assignments use generated examples. Only the saved comparison uses historical aggregates.</div>':'';
function savedOutcomes(){
 const rows=[T,E].map(p=>O.daily.find(r=>r.policy===p));
 return panel('Saved daily comparison',comparison(rows,[
 ['Assigned disputes',r=>num(r.assigned_cases)],['Estimated opportunity',r=>money(r.amount_usd)],
 ['Expected recovery',r=>money(r.expected_usd)],['Observed wins',r=>num(r.observed_wins)],
 ['Observed losses',r=>num(r.observed_losses)],['Assigned analyst hours',r=>num(r.assigned_hours)]]),
 `Historical outcomes apply to the saved scenario only: ${scenario.analyst_count} analysts, ${scenario.minutes_per_case} minutes per dispute and ${scenario.productive_minutes/60} productive hours each.`);
}
function operations(){
 const sim=simulate(),t=sim.results[T],e=sim.results[E],n=O.queue.length;
 const occupied=sim.analysts.filter(a=>a.remaining<=1e-9),free=sim.analysts.filter(a=>a.remaining>1e-9);
 const utilization=ratio(e.assignedHours,sim.available);
 const lists=`<div class="splitlists"><div><h3>Top 5 fully occupied analysts</h3>${occupied.length?analystList(topAnalysts(occupied,'expected')):'<p class="note">No fully occupied analysts in this scenario.</p>'}</div>
 <div><h3>Top 5 analysts with available capacity</h3>${free.length?analystList(topAnalysts(free,'remaining')):'<p class="note">No spare analyst capacity in this scenario.</p>'}</div></div>`;
 return head('Recovery operations',`Hypothetical arrival day ${scenario.scenario_day} of ${scenario.working_days} working days`)
 +disclaimer()+panel('Daily workforce scenario',staffingControls(),'',access('analyst','View assignments'))
 +panel('Case selection',cards(
 metric('Daily candidate disputes',num(n)),
 metric('Daily processing capacity',num(sim.cap),`${state.staff} analysts × ${sim.slots} disputes each`),
 metric('Assigned disputes',num(e.assigned),'Selected by the combined engine'),
 metric('Unassigned disputes',num(n-e.assigned),`${num(e.capacityExcluded)} over capacity · ${num(e.noPositive)} without positive expected recovery`))
 +`<div class="bar util" aria-hidden="true"><span style="width:${100*e.assigned/n}%;background:var(--teal)"></span></div>`,'',badge(pct(e.assigned/n)+' assigned'))
 +panel('Analyst capacity utilization',cards(metric('Available analysts',num(state.staff)),metric('Available analyst hours',num(sim.available)),metric('Allocated analyst hours',num(e.assignedHours)),metric('Capacity utilization',pct(utilization)))
 +`<div class="bar util"><span style="width:${100*utilization}%;background:var(--blue)"></span></div>`)
 +panel('Policy comparison at current staffing',comparison([t,e],[
 ['Assigned disputes',r=>num(r.assigned)],['Estimated opportunity',r=>money(r.amount)],['Expected recovery',r=>money(r.expected)],['Assigned analyst hours',r=>num(r.assignedHours)]]),'',badge(demo?'Synthetic scenario':'Simulated staffing','neutral'))
 +savedOutcomes()
 +panel('Analyst availability snapshot',cards(metric('Fully occupied analysts',num(occupied.length)),metric('Analysts with available capacity',num(free.length)))+lists)
 +notes('Operational scope',OPERATIONAL_SCOPE);
}
function analyst(){
 const sim=simulate();
 state.analyst=Math.max(0,Math.min(state.analyst,sim.analysts.length-1));
 const a=sim.analysts[state.analyst],q=a.queue;
 if(!q.some(r=>r.case===state.caseRef))state.caseRef=q[0]?.case??null;
 const chosen=q.find(r=>r.case===state.caseRef),size=12,limit=Math.ceil(q.length/size);
 state.queuePage=Math.max(0,Math.min(state.queuePage,limit-1));
 const offset=state.queuePage*size;
 const queue=table(['Queue position','Case','Estimated amount','Win probability','Priority score'],
 q.slice(offset,offset+size).map((r,i)=>[
 offset+i+1,`<button type="button" class="case" data-case="${esc(r.case)}" aria-pressed="${chosen===r}">${esc(r.case)}</button>`,
 money(r.amount_usd),pct(r.probability),money(r.expected_usd)]));
 const pager=`<div class="pager"><button data-action="prev" ${offset===0?'disabled':''}>Previous</button><span>${offset+1}–${Math.min(offset+size,q.length)} of ${q.length}</span><button data-action="next" ${state.queuePage+1>=limit?'disabled':''}>Next</button></div>`;
 const detail=chosen?panel('Why was this dispute prioritized?',
 select('caseRef','Assigned case',q.map(r=>[r.case,r.case]),state.caseRef)+
 cards(metric('Estimated amount',money(chosen.amount_usd)),metric('Predicted provider win probability',pct(chosen.probability)),metric('Priority score',money(chosen.expected_usd)))+
 `<p class="callout">${icon('info')} Estimated amount × predicted win probability = priority score. Higher scores come first when handling times and skill requirements are equal.</p>`,'',badge('Position '+(q.indexOf(chosen)+1))):'';
 return head('Analyst workspace','Explore individual assignments under the ML + Financial Decision Engine.')
 +disclaimer()+panel('Analyst scenario',staffingControls(),'',
 select('analyst','Analyst',sim.analysts.map((a,i)=>[i,a.id]),state.analyst))
 +cards(metric('Assigned disputes',num(q.length)),metric('Estimated recoverable amount',money(a.amount)),metric('Expected recovery',money(a.expected)),metric('Allocated hours',num(a.used)),metric('Available hours',num(state.productive)),metric('Remaining hours',num(a.remaining)))
 +panel('Assigned disputes for this analyst',q.length?queue+(limit>1?pager:''):'<p class="note">No cases assigned in this scenario.</p>',q.length?'Select a case to inspect its score.':'',badge(a.id,'neutral'))
 +detail+notes('Operational scope',OPERATIONAL_SCOPE_ANALYST);
}
