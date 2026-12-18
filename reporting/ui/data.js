'use strict';
const D=JSON.parse(document.getElementById('data').textContent), T='Traditional selection', E='ML + Financial Decision Engine', P='ML probability selection', FULL='full_supported_pool', TAIL='excluding_top_1pct_estimated_amount', R='win_conditioned_recovery_estimate_usd', A='potential_recovery_usd', X='expected_recovery_usd', L='potential_on_losing_cases_usd';
const colors={[T]:'#7c92a6',[E]:'#007967',[P]:'#7055af'}, scopes={[FULL]:'Full supported population',[TAIL]:'Excluding largest 1%'};
const fmt=new Intl.NumberFormat('en-US',{maximumFractionDigits:2}), num=v=>v==null?'—':fmt.format(v), pct=v=>v==null?'—':`${(v*100).toFixed(2)}%`, ratio=(a,b)=>b? a/b:null, exact=v=>v==null?'—':v.toLocaleString('en-US',{style:'currency',currency:'USD'}), usd=v=>v==null?'—':`${v<0?'−':''}$${num(Math.abs(v)>=1e9?Math.abs(v)/1e9:Math.abs(v)>=1e6?Math.abs(v)/1e6:Math.abs(v)>=1e3?Math.abs(v)/1e3:Math.abs(v))}${Math.abs(v)>=1e9?' B':Math.abs(v)>=1e6?' M':Math.abs(v)>=1e3?' K':''}`, esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])), titleize=s=>String(s).replaceAll('_',' ').replace(/^./,c=>c.toUpperCase()), money=v=>`<span title="${esc(exact(v))}">${esc(usd(v))}</span>`, total=(arr,key)=>arr.reduce((s,r)=>s+r[key],0);
const demo=D.public_demo===true;
const S=D.staffing_assumptions,O=demo?demoDay(D.operations):D.operations,scenario=O.scenario;
const state={page:'overview',scope:FULL,capacity:10,minutes:S.minutes_per_dispute,hours:S.productive_hours_per_day,days:S.working_days,staff:scenario.analyst_count,handling:scenario.minutes_per_case,productive:scenario.productive_minutes/60,analyst:0,tab:'prediction',queuePage:0,caseRef:null};
const rows=new Map(D.capacity.map(r=>[`${r.scope}|${r.capacity_percent}|${r.policy}`,r])), at=(s,c,p)=>{const r=rows.get(`${s}|${c}|${p}`);if(!r)throw Error('Missing capacity row');return r}, series=(scope,p,fn)=>Array.from({length:100},(_,i)=>[i+1,fn(at(scope,i+1,p),i+1)]), cases=new Map(O.queue.map(r=>[r.case,r]));
const pages=[['overview','Executive overview'],['finance','Financial recovery'],['operations','Recovery operations'],['analyst','Analyst workspace'],['model','Model & validation']];
const OVERVIEW_SCOPE=[
  'Amounts are estimated positive additional payments conditional on provider victory.',
  'Losses contribute zero under the binary evaluation convention; actual insurer-side awards can be positive, and refunds may occur.',
  'No commission, collection rate, or pursuit cost is applied to this recovery comparison.',
  'The same eligible research cohort and selected case count are used for all policies within each sensitivity population.',
  'Staffing assumes uniform handling time, equal skill and workload, and an evenly distributed processing window. No analyst time or queue data has been observed.',
  'Source: CMS Federal IDR public-use data and reconciled project outputs.'
];
const FINANCIAL_SCOPE=[
  'Amounts are estimated positive additional payments conditional on provider victory.',
  'Losses contribute zero under the binary evaluation convention.',
  'No commission, collection rate, or pursuit cost is applied to this recovery comparison.',
  'The same eligible research cohort and selected case count are used for all policies within each sensitivity population.',
  'Staffing assumes uniform handling time, equal skill and workload, and an evenly distributed processing window. No analyst time or queue data has been observed.',
  'An estimated 0.83% improvement over the earlier company-contribution scenario, which uses a different objective, is therefore not carried forward.',
  'Source: CMS Federal IDR public-use data and reconciled project outputs.'
];
const OPERATIONAL_SCOPE=[
  'Estimated recoverable amounts and frozen probabilities for historical disputes; operational inputs are scenario assumptions.',
  'Disputes are partitioned into nonoverlapping hypothetical arrival days using a seeded permutation.',
  'Actual historical outcomes are used only after selection. Recovery estimates use the amount on provider wins and zero on losses.',
  'The source uses retrospective offer-stage features.',
  'Source: CMS Federal IDR public-use data and reconciled project outputs.'
];
const OPERATIONAL_SCOPE_ANALYST=[
  'Estimated recoverable amounts and frozen probabilities for historical disputes; operational inputs are scenario assumptions.',
  'Disputes are partitioned into nonoverlapping hypothetical arrival days using a seeded permutation, not actual arrival dates.',
  'Actual historical outcomes are used only after selection. Recovery estimates use the amount on provider wins and zero on losses.',
  'The source uses retrospective offer-stage features.',
  'Source: CMS Federal IDR public-use data and reconciled project outputs.'
];
const MONETARY_SCOPE=[
  'The Q4 anonymous validation evaluates known monetary observations using recomputed ratio proxies. CMS reference groups and suppression may differ.',
  'State proxies are used only for single-state MSAs. Geographic-region distributions, anonymous row patterns and reporting-quarter revisions do not establish record identity or point-in-time availability.',
  'No outcomes, default decisions, prevailing awards, or IDRE compensation are used in monetary estimation features. Observed line winners are used only to construct historical selected-offer estimates.',
  'Amounts with no historical same-service support are missing; incomplete dispute totals are not summed as complete totals.',
  'Missing offer ratios do not establish whether an offer was submitted. Estimated missing-side offers are counterfactual scenario amounts.',
  'All-provider and all-insurer scenarios for multi-line disputes are not conditional expectations when a majority outcome is given.',
  'Positive incremental payment and refund amounts are estimated by subtracting the initial payment and cost sharing from the offers; both netted dispute amounts and gross line-level balances are retained.',
  'Financial validation uses recomputed anonymous ratio proxies.',
  'No assumptions about mixed-winner batches or missing opposing offers are used for selection-ready estimates.'
];
const STATISTICAL_SCOPE=[
  'Retrospective comparison on the previously examined Q4 cohort; the 10% capacity was chosen in earlier analysis.',
  'Amounts are estimates; outcomes are observed. No commissions, costs, or collection assumptions are included in the metric.',
  'Paired cluster bootstrap keeps the original portfolio rankings and selections fixed. Cluster contributions are resampled together; dollar and win differences are scaled to the original cohort size; relative differences are computed from each resampled baseline.',
  'Provider and payer domains are imperfect proxies for correlated cases; separate one-way cluster analyses do not account for all crossed dependencies. Missing domains are grouped together.',
  'Intervals describe resampling uncertainty conditional on the frozen models, estimates, and selection rules.',
  'Tail sensitivity excludes the largest 1% by estimated amount; both policies are evaluated on the same reduced population. No multiple-capacity significance search.',
  'Source: CMS Federal IDR public-use data and reconciled project outputs.'
];
const displayPolicy=p=>({[T]:'Traditional selection model',[E]:'ML + Financial Decision Engine',[P]:'ML probability selection'}[p]||p);
const usdM=v=>v==null?'—':`${v<0?'−':''}$${num(Math.abs(v)/1e6)} M`;
