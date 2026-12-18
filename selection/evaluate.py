#!/usr/bin/env python3
"""Evaluate recovery selection policies and estimate analyst staffing requirements."""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ('Traditional selection', 'ML probability selection', 'ML + Financial Decision Engine')
VERSION = '1.0.0'


def staffing(k, minutes, hours, days):
    if not (math.isfinite(minutes) and minutes > 0 and math.isfinite(hours) and 0 < hours <= 24
            and isinstance(days, int) and days > 0 and k >= 0):
        raise ValueError('Use positive handling minutes, productive hours (up to 24), and integer working days.')
    total = k * minutes / 60
    fte = total / (hours * days)
    return dict(total_analyst_hours=total, analyst_fte=fte, analysts_required=math.ceil(fte))


def rankings(ids, a, p):
    ids, a, p = np.asarray(ids, str), np.asarray(a, float), np.asarray(p, float)
    if not (ids.ndim == a.ndim == p.ndim == 1 and len(ids) == len(a) == len(p) > 0):
        raise ValueError('Aligned nonempty selection arrays required.')
    if len(np.unique(ids)) != len(ids) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Unique IDs and nonnegative finite amounts required.')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilities must be in [0, 1].')
    return dict(zip(POLICIES, (np.lexsort((ids, -s)) for s in (a, p, a*p))))


def evaluate(f, minutes=30., hours=6., days=65, *, scope='full_supported_pool', details=True):
    ids = f.dispute.to_numpy(str)
    a = f.provider_payment__selected.to_numpy(float)
    p = f.selected_probability.to_numpy(float)
    orders = rankings(ids, a, p)
    y = f.actual.to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Historical outcomes must be binary.')
    y = y.astype(np.int64)
    n = len(f)
    budgets = [('Top 10 cases', None, min(10, n))] + [(f'Top {q}%', q, (n*q+99)//100) for q in range(1,101)]
    rows, cases = [], []
    for policy, order in orders.items():
        # Cumulative totals let all capacity points use the same frozen ranking.
        v, prob, outcome = a[order], p[order], y[order]
        win = np.cumsum(outcome, dtype=np.int64)
        potential = np.cumsum(v, dtype=np.float64)
        recovery = np.cumsum(v*outcome, dtype=np.float64)
        missed = np.cumsum(v*(1-outcome), dtype=np.float64)
        expectation = np.cumsum(v*prob, dtype=np.float64)
        largest = np.maximum.accumulate(v*outcome)
        for label, percent, k in budgets:
            j = k-1
            r, total = float(recovery[j]), float(potential[j])
            rows.append(dict(scope=scope, pool_size=n, capacity=label, capacity_percent=percent,
                selected_cases=k, policy=policy, provider_wins=int(win[j]), provider_losses=int(k-win[j]),
                win_rate=float(win[j]/k), potential_recovery_usd=total,
                expected_recovery_usd=float(expectation[j]), win_conditioned_recovery_estimate_usd=r,
                potential_on_losing_cases_usd=float(missed[j]), recovery_per_case_usd=r/k,
                value_weighted_win_rate=r/total if total else None,
                largest_winning_case_share=float(largest[j]/r) if r else None,
                **staffing(k, minutes, hours, days)))
        if details:
            for rank, j in enumerate(order[:min(10,n)],1):
                cases.append(dict(policy=policy,rank=rank,dispute=ids[j],potential_recovery_usd=float(a[j]),
                    predicted_win_probability=float(p[j]),expected_recovery_usd=float(a[j]*p[j]),
                    actual_provider_win=int(y[j]),win_conditioned_recovery_estimate_usd=float(a[j]*y[j])))
    m = pd.DataFrame(rows)
    # Compare every full selected portfolio against the amount-based benchmark.
    base = m[m.policy.eq(POLICIES[0])].set_index('capacity')
    br = m.capacity.map(base.win_conditioned_recovery_estimate_usd).to_numpy(float)
    bw = m.capacity.map(base.provider_wins).to_numpy(int)
    r = m.win_conditioned_recovery_estimate_usd.to_numpy(float)
    m['incremental_recovery_vs_traditional_usd'] = r-br
    m['incremental_recovery_vs_traditional_percent'] = np.divide(100*(r-br),br,out=np.full(len(m),np.nan),where=br!=0)
    m['extra_wins_vs_traditional'] = m.provider_wins-bw
    # Entire-population totals must agree regardless of selection order.
    all_rows=m[m.capacity.eq('Top 100%')]
    np.testing.assert_allclose(all_rows.win_conditioned_recovery_estimate_usd, np.sum(a*y), rtol=1e-10,atol=1e-6)
    np.testing.assert_allclose(m.potential_recovery_usd,m.win_conditioned_recovery_estimate_usd+m.potential_on_losing_cases_usd,rtol=1e-10,atol=1e-6)
    assert all_rows.provider_wins.eq(y.sum()).all()
    return m, pd.DataFrame(cases)


def records(f):
    return json.loads(f.to_json(orient='records',double_precision=15))


def report_html(report):
    # Keep the complete evaluation in JSON/CSV; display only the two business policies.
    visible = (POLICIES[0], POLICIES[2])
    view = {**report, 'policies': list(visible),
            'comparisons': [r for r in report['comparisons'] if r['policy'] in visible]}
    payload = json.dumps(view, allow_nan=False).replace('<', '\\u003c')
    template = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Recovery selection | Capacity analysis</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f8fa;color:#142333;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1200px;margin:auto;padding:32px 24px 64px}h1{font-size:30px;line-height:1.2;margin:0 0 10px}h2{font-size:21px;margin:30px 0 12px;line-height:1.3}h3{font-size:16px;margin:0 0 16px;font-weight:600}p{margin:8px 0}header{border-bottom:1px solid #ced8e2;padding-bottom:16px}.muted,small{color:#506273}.panel,.tile{background:white;border:1px solid #d8e0e7;border-radius:8px;padding:20px}.panel{margin:14px 0}.population{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:20px 0}.tile{padding:17px 20px}.value{font-size:30px;line-height:1.2;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.5px}.metric-label{color:#506273;font-size:14px;margin-top:5px}.selection-row{display:flex;align-items:center;gap:36px;flex-wrap:wrap;padding:0 0 20px;border-bottom:1px solid #e2e8ee}.selection-row label{width:220px;max-width:100%}.workforce{display:grid;grid-template-columns:minmax(230px,1fr) minmax(0,1.45fr);gap:28px;padding-top:19px;align-items:center}.controls{display:grid;gap:13px}.staff{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.staff-metric{background:#f6f8fa;border:1px solid #e2e8ee;border-radius:7px;padding:20px 16px;min-width:0}.staff-metric .value{font-size:clamp(24px,3vw,36px)}label{font-size:13px;font-weight:600;display:block}input,select{display:block;width:100%;height:40px;padding:7px 10px;margin-top:5px;border:1px solid #aebcca;border-radius:5px;font:inherit;color:#142333;background:white}input:focus,select:focus{outline:2px solid #46759b;outline-offset:2px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px 8px;border-bottom:1px solid #e2e8ee;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf2f6}.bar{height:14px;background:#e4eaf0;border-radius:3px;overflow:hidden;margin:5px 0 15px}.bar:last-child{margin-bottom:0}.fill{height:100%;background:#46759b}.fill.traditional{background:#899eaf}.barlabel{display:flex;justify-content:space-between;gap:12px}.barlabel strong{white-space:nowrap;font-variant-numeric:tabular-nums}.error{color:#a32626;font-size:13px}.error:empty{display:none}.footer{margin-top:26px;font-size:13px;color:#506273}ul{padding-left:23px}li{margin:5px 0}.staff-note{font-size:13px;margin:14px 0 0}.section-note{font-size:14px;color:#506273}
@media(max-width:760px){main{padding:22px 16px 42px}.population{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.tile{padding:12px}.tile .value{font-size:22px}.metric-label{font-size:12px}.workforce{grid-template-columns:1fr;gap:18px}.selection-row{gap:18px}.staff-metric{padding:14px}.panel{padding:16px}}
@media(max-width:420px){.population{grid-template-columns:1fr}.tile{display:flex;align-items:center;justify-content:space-between;gap:12px}.tile .metric-label{margin:0;text-align:right}.selection-row{align-items:flex-start;flex-direction:column;gap:12px}.selection-row label{width:100%}.staff{grid-template-columns:1fr}}
@media print{body{background:white}.panel,.tile{break-inside:avoid}main{padding:0}.workforce{grid-template-columns:1fr 1fr}.scroll{overflow:visible}th,td{white-space:normal;font-size:10px;padding:6px 4px}}
</style></head><body><main>
<header><h1>Recovery selection and analyst capacity</h1><p class="muted">Federal IDR | 2025 Q4 retrospective policy evaluation</p><p>Compare traditional amount-based selection with probability-weighted financial prioritization at identical case counts.</p></header>
<section class="population" aria-label="Evaluation population">
<div class="tile"><div class="value" id="cohort"></div><div class="metric-label">Frozen evaluation records</div></div>
<div class="tile"><div class="value" id="supported"></div><div class="metric-label">Supported single-line disputes</div></div>
<div class="tile"><div class="value" id="victories"></div><div class="metric-label">Observed provider victories</div></div>
</section>
<section class="panel" aria-label="Selection and analyst requirement estimation">
<div class="selection-row"><div><div class="value" id="selected" aria-live="polite"></div><div class="metric-label">Disputes selected</div></div><label>Selection capacity<select id="capacity"></select></label></div>
<div class="workforce"><div><h3>Analyst requirement estimation</h3><div class="controls"><label>Minutes per dispute<input id="minutes" type="number" min="1" step="any"></label><label>Productive hours per analyst/day<input id="hours" type="number" min="0.1" max="24" step="any"></label><label>Working days in processing window<input id="days" type="number" min="1" step="1"></label></div></div>
<div class="staff" aria-live="polite"><div class="staff-metric"><div class="value" id="total-hours"></div><div class="metric-label">Total analyst hours required</div></div><div class="staff-metric"><div class="value" id="analyst-count"></div><div class="metric-label">Analysts required</div></div></div></div>
<p id="error" class="error" role="alert"></p><p class="muted staff-note">Handling time, productive hours and processing window are planning assumptions.</p></section>
<h2>Business results</h2><p class="section-note">Estimated recovery from observed winning disputes, not collected cash.</p><section class="panel" id="bars"></section><div class="scroll"><table id="business"></table></div>
<h2>Technical evaluation</h2><p>Ranking uses only the estimated amount and frozen model probability; observed outcomes are revealed after selection. Recovery is the estimated potential amount for wins and zero for losses.</p><div class="scroll"><table id="technical"></table></div>
<h2>Capacity sensitivity</h2><p>Full portfolio comparisons at representative selection capacities. All integer percentages from 1% to 100% are available in the selector and CSV.</p><div class="scroll"><table id="sensitivity"></table></div>
<h2>Monetary concentration sensitivity</h2><p>Repeat both policies after excluding the highest estimated 1% of the original pool. Each policy receives the same reduced population and case count. This is a diagnostic, not a data correction.</p><div class="scroll"><table id="tail"></table></div>
<h2>Evaluation scope</h2><ul><li>Amounts are estimated positive additional payments conditional on provider victory.</li><li>The same eligible research cohort and selected case count are used for all policies within each sensitivity population.</li><li>No commission, collection rate, or pursuit cost is applied to this recovery comparison, as these factors are outside the scope of this selection comparison.</li></ul>
<h2>Assumptions</h2><ul><li>Losses contribute zero under the binary evaluation convention; actual insurer-side awards can be positive, and refunds may occur.</li><li>Staffing assumes uniform handling time, equal skill and workload, and an evenly distributed processing window.</li></ul>
<div class="footer">Methodology: amount and amount × probability. All amounts are in USD.</div></main>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
const R=JSON.parse(document.getElementById('payload').textContent), $=id=>document.getElementById(id);
const number=x=>x==null?'—':x.toLocaleString('en-US',{maximumFractionDigits:2});
const money=x=>{if(x==null)return '—';const a=Math.abs(x), sign=x<0?'−':'', unit=a>=1e6?' M':a>=1e3?' K':'', scale=a>=1e6?1e6:a>=1e3?1e3:1;return sign+'$'+(a/scale).toLocaleString('en-US',{minimumFractionDigits:unit?1:0,maximumFractionDigits:unit?1:2})+unit};
const percent=x=>x==null?'—':(100*x).toFixed(2)+'%', pp=x=>x==null?'—':(x>0.0000001?'+':'')+(Math.abs(x)<0.0000001?0:x).toFixed(2)+'%';
const full=R.comparisons.filter(x=>x.scope==='full_supported_pool'), tail=R.comparisons.filter(x=>x.scope==='excluding_top_1pct_estimated_amount'), caps=['Top 10 cases',...Array.from({length:100},(_,i)=>`Top ${i+1}%`)];
const group=(rows,c)=>R.policies.map(p=>rows.find(x=>x.capacity===c&&x.policy===p));
const table=(el,headers,rows)=>{el.replaceChildren();const h=el.createTHead().insertRow();headers.forEach(x=>{let c=document.createElement('th');c.scope='col';c.textContent=x;h.append(c)});let b=el.createTBody();rows.forEach(row=>{let tr=b.insertRow();row.forEach(x=>{tr.insertCell().textContent=x})})};
caps.forEach(c=>{let o=document.createElement('option');o.value=c;o.textContent=c;$('capacity').append(o)});$('capacity').value='Top 10%';$('minutes').value=R.staffing_assumptions.minutes_per_dispute;$('hours').value=R.staffing_assumptions.productive_hours_per_day;$('days').value=R.staffing_assumptions.working_days;
$('cohort').textContent=number(R.prediction_cohort);$('supported').textContent=number(R.common_population);$('victories').textContent=number(R.population_provider_wins);
function render(){const c=$('capacity').value, rows=group(full,c), k=rows[0].selected_cases, mins=Number($('minutes').value), hrs=Number($('hours').value), days=Number($('days').value);
$('selected').textContent=number(k);$('error').textContent='';
if(!(mins>0&&Number.isFinite(mins)&&hrs>0&&hrs<=24&&Number.isInteger(days)&&days>0)){$('error').textContent='Enter valid positive handling minutes, productive hours up to 24, and whole working days.';$('total-hours').textContent='—';$('analyst-count').textContent='—'}else{const total=k*mins/60;$('total-hours').textContent=number(total);$('analyst-count').textContent=number(Math.ceil(total/(hrs*days)))}
$('bars').replaceChildren();let max=Math.max(1,...rows.map(x=>x.win_conditioned_recovery_estimate_usd));rows.forEach((x,i)=>{let label=document.createElement('div'),n=document.createElement('span'),v=document.createElement('strong'),bar=document.createElement('div'),fill=document.createElement('div');label.className='barlabel';n.textContent=x.policy;v.textContent=money(x.win_conditioned_recovery_estimate_usd);label.append(n,v);bar.className='bar';fill.className=i===0?'fill traditional':'fill';fill.style.width=(100*x.win_conditioned_recovery_estimate_usd/max)+'%';bar.append(fill);$('bars').append(label,bar)});
table($('business'),['Policy','Cases','Wins','Losses','Win rate','Recovery estimate','vs. traditional'],rows.map(x=>[x.policy,number(x.selected_cases),number(x.provider_wins),number(x.provider_losses),percent(x.win_rate),money(x.win_conditioned_recovery_estimate_usd),pp(x.incremental_recovery_vs_traditional_percent)]));
table($('technical'),['Policy','Amount at stake','Expected recovery','Amount on losses','Recovery/case','Value-weighted win rate','Largest win share'],rows.map(x=>[x.policy,money(x.potential_recovery_usd),money(x.expected_recovery_usd),money(x.potential_on_losing_cases_usd),money(x.recovery_per_case_usd),percent(x.value_weighted_win_rate),percent(x.largest_winning_case_share)]));
const t=group(tail,c);table($('tail'),['Policy','Cases','Win rate','Recovery estimate','vs. traditional'],t.map(x=>[x.policy,number(x.selected_cases),percent(x.win_rate),money(x.win_conditioned_recovery_estimate_usd),pp(x.incremental_recovery_vs_traditional_percent)]));}
table($('sensitivity'),['Capacity','Cases',...R.policies,'vs. traditional'],['Top 10 cases',...[1,5,10,20,25,50,75,100].map(x=>`Top ${x}%`)].map(c=>{let x=group(full,c);return[c,number(x[0].selected_cases),...x.map(z=>money(z.win_conditioned_recovery_estimate_usd)),pp(x[1].incremental_recovery_vs_traditional_percent)]}));
['capacity','minutes','hours','days'].forEach(id=>$(id).addEventListener('input',render));render();
</script></body></html>'''
    return template.replace('__PAYLOAD__', payload)


def build_report(f, validation, hashes, minutes, hours, days):
    full, detail = evaluate(f, minutes,hours,days)
    n=len(f)
    # Exclusion determined by estimated amounts alone; no outcome-based pruning.
    rank=rankings(f.dispute,f.provider_payment__selected,f.selected_probability)[POLICIES[0]]
    n_tail=min(n-1, math.ceil(n*.01))
    reduced, _ = evaluate(f.iloc[rank[n_tail:]],minutes,hours,days,scope='excluding_top_1pct_estimated_amount',details=False)
    metrics=pd.concat([full,reduced],ignore_index=True)
    report=dict(version=VERSION, prediction_cohort=540177, common_population=n,
        population_provider_wins=int(f.actual.sum()),input_sha256=hashes,policies=list(POLICIES),
        recoverable_amount_source='provider_payment__selected',
        recoverable_amount_method=validation['selected_methods']['provider_payment'],
        staffing_assumptions=dict(minutes_per_dispute=minutes,productive_hours_per_day=hours,working_days=days),
        tail_sensitivity=dict(excluded_cases=n_tail,remaining_cases=n-n_tail,rule='Top 1% by estimated recoverable amount, ties by dispute ID.'),
        scope=['Amounts are estimated positive additional payments conditional on provider victory, not known claim balances or collected cash.',
            'Losses contribute zero under the binary evaluation convention; actual insurer-side awards can be positive and refunds may occur.',
            'No commission, collection rate or pursuit cost is applied to this recovery comparison.',
            'The same eligible research cohort and selected case count are used for all policies within each sensitivity population.',
            'The Q4 cohort was previously examined; availability of all features at an earlier selection point has not been established.',
            'Staffing assumes uniform handling time, equal skill and workload, and an evenly distributed processing window. No observed analyst time or queue data is available.',
            'An estimated 0.83% improvement from the earlier company-contribution scenario uses a different objective and is not carried forward as a result.'],
        comparisons=records(metrics))
    return report,metrics,detail


def self_test():
    f=pd.DataFrame(dict(dispute=['a','b','c','d'],provider_payment__selected=[100000.,80000.,60000.,5000.],
        selected_probability=[.2,.9,.8,.99],actual=[0,1,1,1]))
    report,m,d=build_report(f,{'selected_methods':{'provider_payment':'component'}},{},30,6,65)
    x=m[(m.scope=='full_supported_pool')&(m.capacity=='Top 50%')].set_index('policy').loc[list(POLICIES)]
    np.testing.assert_allclose(x.expected_recovery_usd,[92000,76950,120000])
    np.testing.assert_allclose(x.win_conditioned_recovery_estimate_usd,[80000,85000,140000])
    assert x.provider_wins.tolist()==[1,2,2]
    assert x.selected_cases.eq(2).all()
    a=rankings(f.dispute,f.provider_payment__selected,f.selected_probability)
    b=rankings(f.dispute,f.provider_payment__selected,f.selected_probability)
    for policy in POLICIES: np.testing.assert_array_equal(a[policy],b[policy])
    flipped,_=evaluate(f.assign(actual=1-f.actual)); orig,_=evaluate(f)
    np.testing.assert_array_equal(flipped.expected_recovery_usd,orig.expected_recovery_usd)
    np.testing.assert_allclose(flipped.win_conditioned_recovery_estimate_usd,orig.potential_on_losing_cases_usd)
    for r in rankings(['b','a'],[1,1],[.5,.5]).values(): np.testing.assert_array_equal(r,[1,0])
    assert staffing(31544,30,6,65)['analysts_required']==41
    assert staffing(63087,30,6,65)['analysts_required']==81
    assert len(m)==606 and len(d)==12 and report['tail_sensitivity']['excluded_cases']==1
    assert '__PAYLOAD__' not in report_html(report)
    json.dumps(report,allow_nan=False)
    for params in [(1,0,6,65),(1,30,25,65),(1,30,6,0)]:
        try: staffing(*params)
        except ValueError: pass
        else: raise AssertionError('Invalid staffing input accepted')
    print('Self-test passed: ranking, illustrative expected values, outcome-based recovery, equal capacity, outcome isolation, full-pool reconciliation, tail sensitivity, staffing and report serialization.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--export-top10',action='store_true',help='Write optional case-level diagnostic CSV.')
    p.add_argument('--html-only',action='store_true',help='Regenerate HTML from the existing JSON report without rerunning evaluation.')
    p.add_argument('--minutes-per-dispute',type=float,default=30.)
    p.add_argument('--productive-hours',type=float,default=6.)
    p.add_argument('--working-days',type=int,default=65)
    p.add_argument('--candidates',type=Path,default=Path('outputs/selection/recovery_values.npz'))
    p.add_argument('--validation',type=Path,default=Path('outputs/selection/value_validation.json'))
    p.add_argument('--predictions',type=Path,default=Path('outputs/idr/evaluation_dataset.npz'))
    p.add_argument('--out',type=Path,default=Path('outputs/selection'))
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.html_only:
        report = json.loads((args.out/'evaluation_report.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            path = Path(tmp)/'evaluation_report.html'
            path.write_text(report_html(report), encoding='utf-8')
            os.replace(path, args.out/path.name)
        print('Report:', args.out/'evaluation_report.html')
        return
    staffing(0,args.minutes_per_dispute,args.productive_hours,args.working_days)
    if __package__:
        from .values import load_inputs
    else:
        from values import load_inputs
    f,v,h=load_inputs(args.candidates,args.validation,args.predictions)
    report,metrics,detail=build_report(f,v,h,args.minutes_per_dispute,args.productive_hours,args.working_days)
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        t=Path(tmp)
        metrics.to_csv(t/'evaluation_metrics.csv',index=False)
        if args.export_top10:
            detail.to_csv(t/'evaluation_top10.csv',index=False)
        (t/'evaluation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        (t/'evaluation_report.html').write_text(report_html(report),encoding='utf-8')
        for path in t.iterdir(): os.replace(path,args.out/path.name)
    cols=['capacity','policy','selected_cases','provider_wins','win_conditioned_recovery_estimate_usd','incremental_recovery_vs_traditional_percent','analysts_required']
    print(metrics[(metrics.scope=='full_supported_pool')&metrics.capacity.isin(['Top 10 cases','Top 10%','Top 20%','Top 50%'])][cols].to_string(index=False))
    print('\nReport:',args.out/'evaluation_report.html')


if __name__=='__main__': main()
