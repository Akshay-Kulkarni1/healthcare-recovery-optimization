#!/usr/bin/env python3
"""Paired retrospective uncertainty analysis and prospective policy trial design."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

TRAD = 'Traditional selection'
ENGINE = 'ML + Financial Decision Engine'
ROOT = Path(__file__).resolve().parents[1]

REPORT_JSON = 'evaluation_report.json'
REPORT_HTML = 'evaluation_report.html'
REPORT_DECISION = 'Prespecify analysis, missing-data handling, stopping rules, guardrails and minimum improvement.'
REPORT_SCOPE = (
    'Retrospective comparison on the previously examined Q4 cohort; the 10% capacity was chosen in earlier analysis.',
    'Amounts are estimates; outcomes are observed. No commissions, costs or collection assumptions enter the metric.',
    'Paired cluster bootstrap keeps the original portfolio rankings and selections fixed. Cluster contributions are resampled together, dollar and win differences scaled to original cohort size, relative differences computed from each resampled baseline.',
    'Provider and payer domains are imperfect proxies for correlated cases; separate one-way cluster analyses do not account for all crossed dependencies. Missing domains are grouped together.',
    'Intervals describe resampling uncertainty conditional on the frozen models, estimates and selection rules; they do not include monetary model error, selection refitting or prospective drift.',
    'Tail sensitivity excludes the largest 1% by estimated amount; both policies are evaluated on the same reduced population. No multiple-capacity significance search.',
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def portfolios(f, percent):
    ids = f.dispute.to_numpy(str)
    a = f.provider_payment__selected.to_numpy(float)
    p = f.selected_probability.to_numpy(float)
    y = f.actual.to_numpy(int)
    check(len(f) > 0 and len(set(ids)) == len(f), 'Unique nonempty cohort required')
    check(np.isfinite(a).all() and (a >= 0).all() and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and np.isin(y, [0,1]).all(), 'Invalid inputs')
    k = (len(f)*percent+99)//100
    t = np.zeros(len(f), dtype=bool)
    m = t.copy()
    t[np.lexsort((ids, -a))[:k]] = True
    m[np.lexsort((ids, -a*p))[:k]] = True
    r = a*y
    b, e = float(r[t].sum()), float(r[m].sum())
    return dict(pool_size=len(f), selected_cases=k, capacity_percent=percent,
                traditional_recovery_usd=b, combined_recovery_usd=e,
                incremental_recovery_usd=e-b,
                incremental_recovery_percent=100*(e-b)/b if b else None,
                traditional_wins=int(y[t].sum()), combined_wins=int(y[m].sum()),
                common_cases=int((t&m).sum()), changed_cases_each=int((t&~m).sum()),
                traditional_expected_usd=float((a*p)[t].sum()), combined_expected_usd=float((a*p)[m].sum())), t, m, r


def cluster_bootstrap(f, t, m, r, group, reps, seed):
    # Resample whole domain clusters jointly for both fixed portfolios.
    g = f[group].fillna('').astype(str).str.strip().str.upper().replace('', '__MISSING__')
    tab = pd.DataFrame({'group':g.to_numpy(), 'n':1., 'baseline':r*t, 'difference':r*(m.astype(int)-t.astype(int)), 'wins':f.actual.to_numpy(int)*(m.astype(int)-t.astype(int))}).groupby('group',sort=True).sum()
    x = tab.to_numpy(float)
    G = len(x)
    check(G >= 2, f'Insufficient {group} clusters')
    rng = np.random.default_rng(seed)
    draws = np.empty((reps,3))
    for start in range(0,reps, max(1,min(128,1000000//G))):
        end = min(reps, start+max(1,min(128,1000000//G)))
        idx = rng.integers(G,size=(end-start,G))
        z = x[idx].sum(axis=1)
        draws[start:end,0] = z[:,2]*len(f)/z[:,0]
        draws[start:end,1] = np.divide(100*z[:,2],z[:,1],out=np.full(len(z),np.nan),where=z[:,1]>0)
        draws[start:end,2] = z[:,3]*len(f)/z[:,0]
    def interval(v):
        v=v[np.isfinite(v)]
        return [float(q) for q in np.quantile(v,[.025,.975])] if len(v) else None
    ci=interval(draws[:,0])
    return dict(cluster_field=group, clusters=G, largest_cluster_share=float(x[:,0].max()/len(f)),
                missing_domain_cases=int((g=='__MISSING__').sum()), bootstrap_replicates=reps,
                incremental_recovery_ci95_usd=ci, incremental_percent_ci95=interval(draws[:,1]),
                extra_wins_ci95=interval(draws[:,2]), valid_ratio_replicates=int(np.isfinite(draws[:,1]).sum()),
                interval_excludes_zero=bool(ci[0]>0 or ci[1]<0),
                direction='positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'inconclusive')


def reconcile(row, saved, scope):
    rr=[v for v in saved['comparisons'] if v['scope']==scope and v['capacity_percent']==row['capacity_percent'] and v['policy'] in (TRAD,ENGINE)]
    check(len(rr)==2,'Saved evaluation missing matching policy pair')
    for policy,key,wkey in [(TRAD,'traditional_recovery_usd','traditional_wins'),(ENGINE,'combined_recovery_usd','combined_wins')]:
        v=next(x for x in rr if x['policy']==policy)
        check(v['selected_cases']==row['selected_cases'] and v['pool_size']==row['pool_size'] and v['provider_wins']==row[wkey] and math.isclose(v['win_conditioned_recovery_estimate_usd'],row[key],rel_tol=1e-10,abs_tol=1e-5), 'Saved evaluation does not reconcile')


def analyze(f,saved,hashes,reps=5000,seed=2025):
    check(hashes==saved['input_sha256'],'Input hashes differ from saved evaluation')
    check(len(f)==saved['common_population'] and int(f.actual.sum())==saved['population_provider_wins'],'Cohort mismatch')
    check(reps>=1000,'Use at least 1000 bootstrap replicates')
    a=f.provider_payment__selected.to_numpy(float)
    tail=np.lexsort((f.dispute.to_numpy(str),-a))[(len(f)+99)//100:]
    # Verify the sensitivity cohort against the saved exclusion count.
    check(len(tail)==saved['tail_sensitivity']['remaining_cases'],'Tail population mismatch')
    scopes=list(dict.fromkeys(x['scope'] for x in saved['comparisons']))
    check(len(scopes)==2 and 'full_supported_pool' in scopes,'Unexpected saved scope')
    other=next(s for s in scopes if s!='full_supported_pool')
    out=[]
    for scope,pool in [('full_supported_pool',f),(other,f.iloc[tail].reset_index(drop=True))]:
        row,t,m,r=portfolios(pool,10)
        reconcile(row,saved,scope)
        row['scope']=scope
        row['uncertainty']=[cluster_bootstrap(pool,t,m,r,g,reps,seed+i) for i,g in enumerate(['provider_domain','payer_domain'])]
        out.append(row)
    return {'version':'1.0.0','input_sha256':hashes,'primary_capacity_percent':10,'seed':seed,'results':out,
            'scope':['Retrospective comparison on the previously examined Q4 cohort; the 10% capacity was chosen in earlier analysis, not prospectively registered.',
                     'Amounts are estimates; outcomes are observed. No commissions, costs or collection assumptions enter the metric.',
                     'Paired cluster bootstrap keeps the original portfolio rankings and selections fixed. Cluster contributions are resampled together, dollar and win differences scaled to original cohort size, relative differences computed from each resampled baseline.',
                     'Provider and payer domains are imperfect proxies for correlated cases; separate one-way cluster analyses do not account for all crossed dependencies. Missing domains are grouped together.',
                     'Intervals describe resampling uncertainty conditional on the frozen models, estimates and selection rules; they do not include monetary model error, selection refitting or prospective drift. They are not proof of causal revenue uplift.',
                     'Tail sensitivity excludes the largest 1% by estimated amount; both policies are evaluated on the same reduced population. No multiple-capacity significance search.'],
            'trial_design':{'control':TRAD,'treatment':ENGINE,'design':'Randomize nonoverlapping eligible queue blocks within comparable time, payer, specialty and value strata; assign equal analyst-minute budgets and prevent cross-arm assignment. Freeze models and rules before launch. Use cluster-level intention-to-treat analysis, retaining unselected cases in each randomized queue. Keep collection and analyst-time attribution consistent.',
                            'primary':'Collected incremental recovery per allocated analyst hour, over a prespecified common follow-up horizon; use actual payments and reversals.',
                            'secondary':'Win rate, collected recovery, processing minutes, deadline misses and cost-adjusted contribution. Monitor client refund exposure.',
                            'sample_size':'Use a pilot with observed queue-level cash and hours to estimate cluster variance and intracluster dependence; choose a business-relevant minimum detectable effect, power (e.g. 80%) and two-sided alpha 0.05 before enrollment. Historical estimated payments cannot establish live cash variance or a valid required sample size.',
                            'decision':'Prespecify analysis, missing-data handling, stopping rules, guardrails and minimum improvement. Do not declare superiority from repeated interim looks; report confidence intervals and costs.'}}


def money(v):
    if v is None:return '—'
    return ('−' if v<0 else '')+(f'${abs(v)/1e6:,.2f} M' if abs(v)>=1e6 else f'${abs(v)/1e3:,.1f} K' if abs(v)>=1000 else f'${abs(v):,.2f}')


def pct(v):return '—' if v is None else f'{v:+.3f}%'


def render(r):
    esc=lambda v:html.escape(str(v))
    body=[]
    trial_design = dict(r['trial_design'])
    trial_design['decision'] = REPORT_DECISION
    for v in r['results']:
        name='Full supported population' if v['scope']=='full_supported_pool' else 'Excluding largest 1% of estimated amounts'
        body.append(f'<section><h2>{name}</h2><p>{v["selected_cases"]:,} selected per policy · {v["pool_size"]:,} available · {v["changed_cases_each"]:,} changed selections per policy</p><div class="tiles"><div><small>Incremental estimated recovery</small><strong>{money(v["incremental_recovery_usd"])}</strong></div><div><small>Relative improvement</small><strong>{pct(v["incremental_recovery_percent"])}</strong></div></div>')
        body.append('<table><thead><tr><th>Resampling cluster</th><th>Clusters</th><th>95% interval — incremental recovery</th><th>95% interval — relative improvement</th><th>Direction</th></tr></thead><tbody>')
        for u in v['uncertainty']:
            ci=u['incremental_recovery_ci95_usd'];pi=u['incremental_percent_ci95'];
            body.append(f'<tr><td>{esc(u["cluster_field"].replace("_"," ").capitalize())}</td><td>{u["clusters"]:,}</td><td>{money(ci[0])} to {money(ci[1])}</td><td>{pct(pi[0])} to {pct(pi[1])}</td><td>{esc(u["direction"].capitalize())}</td></tr>')
        body.append('</tbody></table><p class="note">Positive means the interval is entirely above zero; inconclusive means it includes zero.</p></section>')
    body.append('<section><h2>Prospective A/B test design</h2><dl>'+''.join(f'<dt>{esc(k.replace("_"," ").capitalize())}</dt><dd>{esc(v)}</dd>' for k,v in trial_design.items())+'</dl></section>')
    body.append('<section><h2>Evaluation scope</h2><ul>'+''.join(f'<li>{esc(x)}</li>' for x in REPORT_SCOPE)+'</ul></section>')
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Selection policy uncertainty</title><style>body{font:16px system-ui;color:#213547;background:#f4f6f9;max-width:1080px;margin:32px auto;padding:0 16px}h1{font-size:28px}h2{font-size:20px}section{background:white;padding:24px;margin:16px 0;border:1px solid #dce3ea;border-radius:8px;overflow-x:auto}.tiles{display:flex;gap:20px;flex-wrap:wrap}.tiles div{flex:1;min-width:200px;background:#eef3f7;padding:16px;border-radius:6px}strong{display:block;font-size:26px;margin-top:8px}table{border-collapse:collapse;width:100%;margin-top:20px}th,td{text-align:left;padding:12px;border-bottom:1px solid #e0e5ea}th{background:#f4f6f9}dt{font-weight:600;margin-top:15px}dd{margin:5px 0 10px}li{margin:8px 0}.note{font-size:14px;color:#53677a}</style></head><body><h1>Selection policy uncertainty &amp; trial design</h1><p>Traditional selection vs. ML + Financial Decision Engine · 10% selection capacity</p>'+''.join(body)+'</body></html>'


def self_test():
    f=pd.DataFrame({'dispute':['a','b','c','d'],'provider_payment__selected':[100.,80.,60.,5.],'selected_probability':[.2,.9,.8,.99],'actual':[0,1,1,1],'provider_domain':['a','b','a','b'],'payer_domain':['x','x','y','y']})
    v,t,m,r=portfolios(f,50)
    assert v['traditional_recovery_usd']==80 and v['combined_recovery_usd']==140 and v['incremental_recovery_usd']==60
    assert v['traditional_expected_usd']==92 and v['combined_expected_usd']==120
    altered=f.copy();altered.actual=1-f.actual
    _,tt,mm,_=portfolios(altered,50);assert np.array_equal(t,tt) and np.array_equal(m,mm)
    u=cluster_bootstrap(f,t,m,r,'provider_domain',1000,3)
    assert u==cluster_bootstrap(f,t,m,r,'provider_domain',1000,3)
    _,tt,mm,rr=portfolios(f,100);assert np.array_equal(tt,mm)
    assert cluster_bootstrap(f,tt,mm,rr,'provider_domain',1000,3)['incremental_recovery_ci95_usd']==[0.,0.]
    print('Self-test passed: ranking, outcomes isolated, paired resampling, deterministic seed and full-capacity reconciliation.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--replicates',type=int,default=5000);p.add_argument('--seed',type=int,default=2025);p.add_argument('--self-test',action='store_true');p.add_argument('--html-only',action='store_true',help='Regenerate HTML from the saved validation JSON without resampling');args=p.parse_args()
    if args.self_test:self_test();return
    out = args.root / 'outputs' / 'validation'
    if args.html_only:
        result = json.loads((out / REPORT_JSON).read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(dir=out) as td:
            tmp = Path(td) / REPORT_HTML
            tmp.write_text(render(result), encoding='utf-8')
            tmp.replace(out / REPORT_HTML)
        print(out / REPORT_HTML)
        return
    from selection.values import load_inputs
    selection_out = args.root / 'outputs' / 'selection'
    pred = args.root / 'outputs' / 'idr' / 'evaluation_dataset.npz'
    f, _, hashes = load_inputs(selection_out / 'recovery_values.npz',
                               selection_out / 'value_validation.json', pred)
    with np.load(pred,allow_pickle=False) as z:
        domains=pd.DataFrame({k:z['p__'+k] for k in ('dispute','provider_domain','payer_domain')}).set_index('dispute')
    check(domains.index.is_unique and f.dispute.isin(domains.index).all(),'Domain metadata mismatch')
    f=f.join(domains,on='dispute',validate='one_to_one')
    saved=json.loads((selection_out/'evaluation_report.json').read_text())
    result=analyze(f,saved,hashes,args.replicates,args.seed)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as td:
        tmp=Path(td)
        (tmp/REPORT_JSON).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        (tmp/REPORT_HTML).write_text(render(result))
        for n in (REPORT_JSON, REPORT_HTML):(tmp/n).replace(out/n)
    for v in result['results']:
        print(v['scope'],money(v['incremental_recovery_usd']),pct(v['incremental_recovery_percent']))
        for u in v['uncertainty']:print(' ',u['cluster_field'],u['direction'],[money(x) for x in u['incremental_recovery_ci95_usd']])
    print(out/REPORT_HTML)

if __name__=='__main__':main()
