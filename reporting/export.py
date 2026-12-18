#!/usr/bin/env python3
"""Reconcile existing project outputs into one local dashboard data file; no public release."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import hashlib
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix

TRAD = 'Traditional selection'
ENGINE = 'ML + Financial Decision Engine'
SCOPES = {'full_supported_pool': 'Full supported population',
          'excluding_top_1pct_estimated_amount': 'Excluding largest 1%'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-5)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def capacity_rows(report):
    groups = {}
    for r in report['comparisons']:
        if r['capacity_percent'] is None or r['policy'] not in (TRAD, ENGINE):
            continue
        c = int(r['capacity_percent'])
        require(c == r['capacity_percent'] and 1 <= c <= 100, 'Invalid capacity percentage')
        key = r['scope'], c
        pair = groups.setdefault(key, {})
        require(r['policy'] not in pair, f'Duplicate policy: {key}')
        pair[r['policy']] = r
    require(set(groups) == {(s, c) for s in SCOPES for c in range(1, 101)}, 'Expected 100 capacities in each population')
    rows = []
    for (scope, c), pair in sorted(groups.items(), key=lambda x: (list(SCOPES).index(x[0][0]), x[0][1])):
        t, m = pair[TRAD], pair[ENGINE]
        n, k = t['pool_size'], t['selected_cases']
        require(n == m['pool_size'] and k == m['selected_cases'] == (n*c+99)//100, 'Selection counts disagree')
        require(n == (report['common_population'] if scope == 'full_supported_pool' else report['tail_sensitivity']['remaining_cases']), 'Population mismatch')
        for r in (t, m):
            require(r['provider_wins']+r['provider_losses']==k, 'Outcome counts disagree')
            require(close(r['potential_recovery_usd'], r['win_conditioned_recovery_estimate_usd']+r['potential_on_losing_cases_usd']), 'Recovery amounts disagree')
        b, e = (r['win_conditioned_recovery_estimate_usd'] for r in (t,m))
        require(close(e-b, m['incremental_recovery_vs_traditional_usd']), 'Incremental recovery mismatch')
        if c == 100:
            require(close(b,e) and t['provider_wins']==m['provider_wins'], 'Full capacity must reconcile')
        row = dict(population=SCOPES[scope], capacity_percent=c, pool_size=n, selected_cases=k,
                   prediction_cohort=report['prediction_cohort'])
        for prefix, r in [('traditional', t), ('combined', m)]:
            row.update({f'{prefix}_{key}':r[field] for key,field in [
                ('wins','provider_wins'),('losses','provider_losses'),('recovery_usd','win_conditioned_recovery_estimate_usd'),
                ('expected_usd','expected_recovery_usd'),('amount_usd','potential_recovery_usd')]})
        row['incremental_usd'] = e-b
        row['incremental_rate'] = (e-b)/b if b else None
        rows.append(row)
    return rows


def allocation_rows(report, workload_path):
    require(report['mode']=='historical_scenario', 'Dashboard expects a historical allocation scenario')
    pair = {r['policy']:r for r in report['policies']}
    require(len(report['policies'])==2 and set(pair)=={TRAD,ENGINE}, 'Expected two allocation policies')
    t, m = pair[TRAD],pair[ENGINE]
    require(t['candidate_count']==m['candidate_count'] and t['available_minutes']==m['available_minutes'] and t['analyst_count']==m['analyst_count'], 'Allocation comparison has unequal resources')
    daily = []
    for label, r in [(TRAD,t),(ENGINE,m)]:
        require(r['assigned_cases']+sum(v for k,v in r['status_counts'].items() if k!='assigned')==r['candidate_count'] and r['status_counts'].get('assigned',0)==r['assigned_cases'], 'Queue counts disagree')
        require(r['assigned_minutes']+r['remaining_minutes']==r['available_minutes'], 'Capacity mismatch')
        require(r['observed_wins']+r['observed_losses']==r['assigned_cases'], 'Outcome counts disagree')
        daily.append(dict(scenario_date=report['assignment_date'], policy=label,
                          candidate_count=r['candidate_count'], assigned_cases=r['assigned_cases'],
                          unassigned_cases=r['candidate_count']-r['assigned_cases'], analysts_available=r['analyst_count'], analysts_used=r['analysts_used'],
                          available_hours=r['available_minutes']/60, assigned_hours=r['assigned_minutes']/60,
                          unused_hours=r['remaining_minutes']/60, expected_usd=r['expected_recovery_usd'],
                          recovery_usd=r['win_conditioned_recovery_estimate_usd'], observed_wins=r['observed_wins'], observed_losses=r['observed_losses'],
                          win_rate=r['observed_wins']/r['assigned_cases'] if r['assigned_cases'] else None,
                          utilization=r['assigned_minutes']/r['available_minutes'] if r['available_minutes'] else None))
    with workload_path.open(newline='', encoding='utf-8-sig') as f:
        raw = list(csv.DictReader(f))
    workload = []
    for label, r in pair.items():
        w = [x for x in raw if x['policy']==label]
        require(len(w)==r['analyst_count'] and len({x['analyst_id'] for x in w})==len(w), 'Workload roster mismatch')
        for col,key in [('assigned_cases','assigned_cases'),('assigned_minutes','assigned_minutes'),('capacity_minutes','available_minutes'),('remaining_minutes','remaining_minutes'),('expected_recovery_usd','expected_recovery_usd')]:
            require(close(sum(float(x[col]) for x in w),r[key]),f'Workload mismatch: {label} {col}')
        if label != ENGINE:
            continue
        for x in w:
            cap, used, rest = (float(x[k]) for k in ('capacity_minutes','assigned_minutes','remaining_minutes'))
            require(0<=used<=cap and close(used+rest,cap), 'Analyst capacity mismatch')
            workload.append(dict(scenario_date=report['assignment_date'], analyst_id=x['analyst_id'], assigned_cases=int(x['assigned_cases']),
                                 available_hours=cap/60, assigned_hours=used/60, unused_hours=rest/60,
                                 utilization=used/cap if cap else None, expected_usd=float(x['expected_recovery_usd'])))
    require(len(raw)==sum(r['analyst_count'] for r in pair.values()), 'Unexpected workload rows')
    return daily, workload


def validation_rows(report, capacities):
    require(report['primary_capacity_percent']==10, 'Expected primary capacity of 10%')
    lookup={(r['population'],r['capacity_percent']):r for r in capacities}
    rows=[]
    seen=set()
    for r in report['results']:
        scope = r['scope']
        c = lookup[SCOPES[scope], 10]
        require(r['capacity_percent']==10 and r['selected_cases']==c['selected_cases'] and r['pool_size']==c['pool_size'], 'Validation cohort mismatch')
        for x,y in [('traditional_recovery_usd','traditional_recovery_usd'),('combined_recovery_usd','combined_recovery_usd'),('incremental_recovery_usd','incremental_usd'),('traditional_wins','traditional_wins'),('combined_wins','combined_wins')]:
            require(close(r[x],c[y]),f'Validation mismatch: {x}')
        require(r['common_cases']+r['changed_cases_each']==r['selected_cases'], 'Portfolio overlap mismatch')
        for u in r['uncertainty']:
            key=scope,u['cluster_field']
            require(key not in seen,'Duplicate cluster result'); seen.add(key)
            lo,hi=u['incremental_recovery_ci95_usd']; plo,phi=u['incremental_percent_ci95']
            direction='positive' if lo>0 else 'negative' if hi<0 else 'inconclusive'
            require(lo<=hi and plo<=phi and u['direction']==direction,'Invalid interval')
            rows.append(dict(population=SCOPES[scope], capacity_percent=10, cluster=u['cluster_field'].replace('_',' ').capitalize(),
                             clusters=u['clusters'], bootstrap_replicates=u['bootstrap_replicates'], selected_cases=r['selected_cases'],
                             changed_cases_each=r['changed_cases_each'], incremental_usd=r['incremental_recovery_usd'],
                             incremental_rate=r['incremental_recovery_percent']/100, ci_lower_usd=lo,ci_upper_usd=hi,
                             ci_lower_rate=plo/100,ci_upper_rate=phi/100,direction=direction.capitalize()))
    require(seen=={(s,g) for s in SCOPES for g in ('provider_domain','payer_domain')}, 'Missing validation groups')
    return rows



PROB = 'ML probability selection'
FIELDS = ('provider_wins','provider_losses','potential_recovery_usd','expected_recovery_usd','win_conditioned_recovery_estimate_usd','potential_on_losing_cases_usd')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def capacity_data(report):
    pairs = capacity_rows(report)
    rows = []
    keys = set()
    for r in report['comparisons']:
        if r['capacity_percent'] is None:
            continue
        scope, c, policy = r['scope'], r['capacity_percent'], r['policy']
        key = scope, c, policy
        require(key not in keys and policy in (TRAD, ENGINE, PROB), 'Duplicate or unknown capacity policy')
        keys.add(key)
        n, k = r['pool_size'], r['selected_cases']
        require(k == (n*int(c)+99)//100 and r['provider_wins']+r['provider_losses']==k, 'Invalid capacity counts')
        require(all(math.isfinite(r[f]) and r[f]>=0 for f in FIELDS), 'Invalid financial metric')
        require(close(r['potential_recovery_usd'],r['win_conditioned_recovery_estimate_usd']+r['potential_on_losing_cases_usd']), 'Invalid outcome reconciliation')
        rows.append(dict(scope=scope, capacity_percent=c, policy=policy, pool_size=n, selected_cases=k, **{f:r[f] for f in FIELDS}))
    require(keys == {(s,c,p) for s in SCOPES for c in range(1,101) for p in (TRAD, ENGINE, PROB)}, 'Incomplete policy coverage')
    for scope in SCOPES:
        for policy in (TRAD,ENGINE,PROB):
            series=sorted((r for r in rows if r['scope']==scope and r['policy']==policy),key=lambda r:r['capacity_percent'])
            require(all(a['win_conditioned_recovery_estimate_usd']<=b['win_conditioned_recovery_estimate_usd']+1e-5 for a,b in zip(series,series[1:])), 'Nonmonotone cumulative recovery')
        full=[r for r in rows if r['scope']==scope and r['capacity_percent']==100]
        require(all(close(r[f],full[0][f]) for r in full for f in FIELDS), 'Full capacity mismatch')
    return pairs, rows


def prediction_data(report, path):
    s=report['validation']['selected']; threshold=report['validation']['threshold']
    require(sha(path)==report['validation']['files']['evaluation_dataset.npz'], 'Frozen prediction hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        y=z['p__actual'].astype(int); p=z['p__selected_probability'].astype(float)
        require(len(y)==len(p)==s['n'] and np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), 'Invalid frozen prediction arrays')
    pred=(p>=threshold).astype(int)
    require(confusion_matrix(y,pred,labels=[0,1]).tolist()==s['confusion'],'Confusion matrix mismatch')
    for k,v in [('accuracy',float(np.mean(y==pred))),('roc_auc',roc_auc_score(y,p)),('ap_provider',average_precision_score(y,p)),('ap_insurer',average_precision_score(1-y,1-p)),('brier',brier_score_loss(y,p)),('log_loss',log_loss(y,p))]:
        require(close(s[k],v),f'Prediction metric mismatch: {k}')
    # Retain exact curve coordinates at evenly spaced indices, including endpoints.
    # Scalar AUC and AP above use all predictions, not the reduced chart points.
    def points(x,y):
        i=np.unique(np.linspace(0,len(x)-1,min(1001,len(x))).round().astype(int))
        return [[float(x[j]),float(y[j])] for j in i]
    fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
    ip,ir,_=precision_recall_curve(1-y,1-p)
    metrics={k:v for k,v in s.items() if k!='calibration'}
    require(sum(r['n'] for r in s['calibration'])==len(y),'Calibration count mismatch')
    return dict(metrics=metrics,threshold=threshold,calibration=s['calibration'],roc=points(fpr,tpr),precision_recall_provider=points(recall,precision),precision_recall_insurer=points(ir,ip),
                curve_note='At most 1,001 exact sampled curve coordinates; AUC and AP use all frozen predictions.',
                majority_accuracy=report['validation']['majority_accuracy'],
                subsets={k:{f:v['selected'][f] for f in ('n','accuracy','roc_auc','balanced_accuracy','brier')} for k,v in report['validation']['subsets'].items()},
                importance=[{k:r[k] for k in ('group','auc_drop_mean','auc_drop_std')} for r in report['importance']['summary']],importance_note=report['importance']['limitations'])


def monetary_data(amount,value):
    metrics=('observed','evaluated','coverage','mae','median_absolute_error','wape','relative_total_bias','observed_total','observed_absolute_exposure','estimated_total')
    rows=[]
    for target,method in amount['selected_methods'].items():
        v=amount['q4_anonymous_validation'][target][method]
        rows.append(dict(stage='amount',target=target,method=method,**{k:v[k] for k in metrics}))
    for target,method in value['selected_methods'].items():
        v=value['q4_anonymous_validation'][target]['methods'][method]
        rows.append(dict(stage='recovery_value',target=target,method=method,**{k:v[k] for k in metrics}))
    for target in ('provider_net','insurer_net'):
        v=value['q4_anonymous_validation'][target]['selected']
        rows.append(dict(stage='recovery_value',target=target,method='selected',**{k:v[k] for k in metrics}))
    return dict(metrics=rows,limitations=amount['limitations']+value['limitations'])


def local_queue(report, queue_path, workload_path):
    daily, workload=allocation_rows(report,workload_path)
    scenario=report['scenario']; date=report['assignment_date']
    with queue_path.open(newline='',encoding='utf-8-sig') as f:
        raw=list(csv.DictReader(f))
    pair={r['policy']:r for r in report['policies']}; n=pair[ENGINE]['candidate_count']
    require(len(raw)==n and len({r['dispute'] for r in raw})==n,'Expected complete unique candidate queue')
    require(all(r['policy']==ENGINE and r['assignment_date']==date and r['eligible']=='1' and r['already_assigned']=='0' and r['available_date']<=date<=r['deadline_date'] and r['required_skill']=='general' and int(r['minutes'])==scenario['minutes_per_case'] for r in raw),'Queue is not the uniform eligible historical scenario; dynamic ranking disabled')
    for r in raw:
        a,p=float(r['recoverable_amount']),float(r['probability'])
        require(math.isfinite(a) and a>=0 and 0<=p<=1 and close(a*p,r['expected_recovery_usd']) and close(a*p,r['priority_score_usd']),'Invalid queue score')
        r.update(amount=a,probability=p,expected=a*p)
    require(all(close(w['available_hours']*60,scenario['productive_minutes']) for w in workload),'Nonuniform analyst capacities')
    roster=sorted(w['analyst_id'] for w in workload)
    require(len(roster)==scenario['analyst_count'],'Roster mismatch')
    slots=scenario['productive_minutes']//scenario['minutes_per_case']; max_cases=slots*len(roster)
    ranks={TRAD:sorted((r for r in raw if r['amount']>0),key=lambda r:(-r['amount'],r['dispute'])),ENGINE:sorted((r for r in raw if r['expected']>0),key=lambda r:(-r['expected'],r['dispute']))}
    from collections import Counter
    require(dict(Counter(r['status'] for r in raw))==pair[ENGINE]['status_counts'],'Saved queue dispositions mismatch')
    for policy, ranked in ranks.items():
        chosen=ranked[:max_cases]; saved=pair[policy]
        require(len(chosen)==saved['assigned_cases'] and close(sum(r['amount'] for r in chosen),saved['recoverable_amount_usd']) and close(sum(r['expected'] for r in chosen),saved['expected_recovery_usd']),'Reconstructed policy fails saved allocation reconciliation')
        if policy==ENGINE:
            require({r['dispute'] for r in chosen}=={r['dispute'] for r in raw if r['status']=='assigned'},'Reconstructed selected queue differs')
            for i,r in enumerate(chosen):
                require(r['analyst_id']==roster[i%len(roster)] and int(r['queue_position'])==i//len(roster)+1,'Round-robin or queue order mismatch')
    # Local-only detailed records. Rank references are not a guarantee of anonymization.
    # Do not move this file into docs or commit it before disclosure review.
    rank_all=sorted(raw,key=lambda r:(-r['expected'],r['dispute']))
    alias={r['dispute']:f'C{i+1:05d}' for i,r in enumerate(rank_all)}
    analyst_alias={v:f'A{i+1:03d}' for i,v in enumerate(roster)}
    wlookup={w['analyst_id']:w for w in workload}
    local=[]
    for r in rank_all:
        local.append(dict(case=alias[r['dispute']],amount_usd=r['amount'],probability=r['probability'],expected_usd=r['expected'],status=r['status'],analyst=analyst_alias.get(r['analyst_id']),queue_position=int(r['queue_position']) if r['status']=='assigned' else None))
    for w in workload:
        a=w['analyst_id']; chosen=[r for r in ranks[ENGINE][:max_cases] if r['analyst_id']==a]
        require(len(chosen)==w['assigned_cases'] and close(sum(r['expected'] for r in chosen),w['expected_usd']),'Individual workload mismatch')
        w['amount_usd']=sum(r['amount'] for r in chosen); w['analyst_id']=analyst_alias[a]
    for row in daily:
        r=pair[row['policy']];row.update(amount_usd=r['recoverable_amount_usd'],status_counts=r['status_counts'])
    return dict(scenario=scenario,daily=daily,workload=workload,queue=local,ranking={p:[alias[r['dispute']] for r in rs] for p,rs in ranks.items()},scope=report['scope'])


def export(root):
    sel=root/'outputs/selection'; idr=root/'outputs/idr'; val=root/'outputs/validation'
    paths=dict(capacity=sel/'evaluation_report.json',allocation=sel/'allocation_report.json',workload=sel/'allocation_workload.csv',queue=sel/'allocation_queue.csv',validation=val/'evaluation_report.json',prediction=idr/'evaluation_report.json',amount=sel/'amount_validation.json',value=sel/'value_validation.json',predictions=idr/'evaluation_dataset.npz',candidates=sel/'recovery_values.npz')
    missing=[str(v) for v in paths.values() if not v.is_file()]
    require(not missing,'Missing required inputs:\n'+'\n'.join(missing))
    cap, daily, stats, prediction, amount, value=(read_json(paths[k]) for k in ('capacity','allocation','validation','prediction','amount','value'))
    hashes=cap['input_sha256']; require(hashes==daily['input_sha256']==stats['input_sha256'],'Reports use different frozen inputs')
    for key,pathkey in [('candidates','candidates'),('validation','value'),('predictions','predictions')]:
        require(sha(paths[pathkey])==hashes[key],f'Frozen input hash mismatch: {pathkey}')
    require(amount['prediction_sha256']==value['prediction_sha256']==hashes['predictions'],'Monetary validation prediction cohort mismatch')
    pairs, caps=capacity_data(cap)
    require(value['identified_supported_single_line_disputes']==cap['common_population'] and prediction['validation']['selected']['n']==cap['prediction_cohort'],'Cohort mismatch')
    result=dict(schema='stakeholder-dashboard-v1',publication_status='LOCAL ONLY - not reviewed for public disclosure',capacity=caps,staffing_assumptions=cap['staffing_assumptions'],financial_scope=cap['scope'],
                operations=local_queue(daily,paths['queue'],paths['workload']),prediction=prediction_data(prediction,paths['predictions']),monetary=monetary_data(amount,value),
                statistical=dict(intervals=validation_rows(stats,pairs),scope=stats['scope'],trial_design=stats['trial_design']),
                provenance={str(path.relative_to(root)):sha(path) for path in paths.values()})
    result['statistical']['trial_design']['decision']='Prespecify analysis, missing-data handling, stopping rules, guardrails and minimum improvement.'
    out=root/'outputs/reporting';out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as t:
        p=Path(t)/'dashboard.json';p.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8');p.replace(out/p.name)
    print(f"Capacity comparisons: {len(caps):,}; candidate queue: {len(result['operations']['queue']):,}; analysts: {len(result['operations']['workload'])}; intervals: {len(result['statistical']['intervals'])}")
    print('All reconciliation checks passed. Local-only export:',out/'dashboard.json')
    print('Do not commit or publish this JSON before public-disclosure review.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());args=p.parse_args()
    try:export(args.root.resolve())
    except (ValueError, KeyError, OSError) as e:p.exit(1,f'Export stopped: {e}\n')

if __name__=='__main__':main()
