#!/usr/bin/env python3
"""Build daily analyst work queues from recoverable amounts and frozen win probabilities."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import math
import tempfile
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = '2.1.0'
TRADITIONAL = 'Traditional selection'
COMBINED = 'ML + Financial Decision Engine'
POLICIES = (TRADITIONAL, COMBINED)
OUT = Path('outputs/selection')
PRED = Path('outputs/idr/evaluation_dataset.npz')
CANDIDATE_COLUMNS = ['dispute','probability','recoverable_amount','minutes','eligible',
                     'already_assigned','available_date','deadline_date','required_skill']
ANALYST_COLUMNS = ['analyst_id','capacity_minutes','skills']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def prepare(candidates, analysts):
    c, a = candidates.copy(), analysts.copy()
    if 'recoverable_amount' not in c and 'win_value' in c:
        c['recoverable_amount'] = c.win_value
    for col in ('loss_value','pursuit_cost'):
        if col in c:
            require(pd.to_numeric(c[col], errors='raise').eq(0).all(),
                    f'{col} must be zero for the binary recovery objective')
    for f, cols, key in ((c,CANDIDATE_COLUMNS,'dispute'),(a,ANALYST_COLUMNS,'analyst_id')):
        require(set(cols)<=set(f), 'Missing columns: '+', '.join(sorted(set(cols)-set(f))))
        require(not f[key].isna().any(), f'Missing {key}')
        f[key] = f[key].astype(str).str.strip()
        require(f[key].ne('').all() and f[key].is_unique, f'{key} must be unique and nonempty')
    c = c[CANDIDATE_COLUMNS].sort_values('dispute',kind='stable').reset_index(drop=True)
    a = a[ANALYST_COLUMNS].sort_values('analyst_id',kind='stable').reset_index(drop=True)
    require(len(a)>0, 'Analyst roster is empty')
    for f, cols in ((c,('probability','recoverable_amount','minutes')),(a,('capacity_minutes',))):
        for col in cols:
            v = pd.to_numeric(f[col],errors='raise').to_numpy(float)
            require(np.isfinite(v).all() and (v>=0).all(),f'Invalid {col}')
            if col in ('minutes','capacity_minutes'):
                require((v==np.floor(v)).all() and (v<=1440).all(),f'{col} must be integer minutes, at most 1440')
                v=v.astype(int)
            f[col]=v
    require(c.probability.between(0,1).all() and c.minutes.gt(0).all(), 'Invalid probability or case minutes')
    for col in ('eligible','already_assigned'):
        c[col]=c[col].astype(str)
        require(c[col].isin(['0','1']).all(), f'{col} must be 0 or 1')
    for col in ('available_date','deadline_date'):
        c[col]=[date.fromisoformat(str(x)) for x in c[col]]
    require(all(s<=e for s,e in zip(c.available_date,c.deadline_date)), 'Invalid availability window')
    require(not c.required_skill.isna().any() and not a.skills.isna().any(),'Missing skill field')
    c['required_skill']=c.required_skill.astype(str).str.strip()
    require(c.required_skill.ne('').all(),'Required skill must be explicit')
    skills=[{x.strip() for x in str(s).split(';') if x.strip()} for s in a.skills]
    return c,a,skills


def allocate(candidates, analysts, as_of, time_limit=60, policy=COMBINED):
    """Optimize one supplied snapshot; no outcomes or final default status enter ranking."""
    require(policy in POLICIES,'Unknown policy')
    require(math.isfinite(time_limit) and time_limit>0,'Invalid solver time limit')
    c,a,skills=prepare(candidates,analysts)
    amount=c.recoverable_amount.to_numpy(float)
    expected=amount*c.probability.to_numpy(float)
    score=amount if policy==TRADITIONAL else expected
    require(np.isfinite(score).all(),'Nonfinite priority score')
    c['expected_recovery_usd']=expected
    c['priority_score_usd']=score
    status=np.full(len(c),'not_selected_capacity',dtype=object)
    # Earlier gates take precedence; eligibility is supplied externally.
    active=np.ones(len(c),bool)
    for mask,reason in ((c.already_assigned.eq('1'),'already_assigned'),
                        (c.eligible.ne('1'),'ineligible'),
                        (c.available_date.map(lambda d:d>as_of),'not_yet_available'),
                        (c.deadline_date.map(lambda d:d<as_of),'expired'),
                        (score<=0,'nonpositive_priority')):
        mask=np.asarray(mask,dtype=bool)&active
        status[mask]=reason;active[mask]=False
    ix=np.flatnonzero(active)
    cap=a.capacity_minutes.to_numpy(int)
    case_minutes=c.minutes.to_numpy(int)
    analyst_ids=a.analyst_id.to_numpy(str)
    required=c.required_skill.to_numpy(str)
    ids=c.dispute.to_numpy(str)
    assigned=np.full(len(c),'',dtype=object)
    solver='no_feasible_assignments'
    if len(ix):
        # All-compatible, equal-duration instances reduce exactly to a top-k ranking.
        all_skills=set(required[ix])
        uniform=np.all(case_minutes[ix]==case_minutes[ix[0]])
        compatible_all=all(('*' in s or all_skills<=s) for s in skills)
        if uniform and compatible_all:
            unit=int(case_minutes[ix[0]])
            slots=cap//unit
            k=min(len(ix),int(slots.sum()))
            if not k:
                status[ix]='no_compatible_capacity'
            else:
                chosen=ix[np.lexsort((ids[ix],-score[ix]))[:k]]
                # Spread ranked work across available analysts, retaining per-analyst order.
                remaining=slots.copy(); pos=0
                while pos<k:
                    for j in np.flatnonzero(remaining>0):
                        i=chosen[pos];assigned[i]=analyst_ids[j];status[i]='assigned'
                        remaining[j]-=1;pos+=1
                        if pos==k:break
                solver='optimal_uniform_ranking'
        else:
            # Generalized assignment: binary variables on compatible candidate/analyst edges.
            from scipy.optimize import Bounds, LinearConstraint, milp
            from scipy.sparse import coo_matrix
            edges=[]
            for i in ix:
                js=[j for j,s in enumerate(skills) if (required[i] in s or '*' in s) and cap[j]>=case_minutes[i]]
                if not js:status[i]='no_compatible_capacity'
                require(len(edges)+len(js)<=200000,'Assignment graph exceeds 200,000 edges; supply a smaller daily snapshot')
                edges.extend((i,j) for j in js)
            if edges:
                i,j=np.asarray(edges,dtype=int).T;m=len(i);col=np.arange(m)
                mat=coo_matrix((np.r_[np.ones(m),case_minutes[i]],(np.r_[i,len(c)+j],np.r_[col,col])),shape=(len(c)+len(a),m)).tocsc()
                # Scaling preserves the objective; accept only a certified optimum.
                scale=max(1.,float(score[i].max()))
                result=milp(c=-score[i]/scale,integrality=np.ones(m),bounds=Bounds(0,1),
                    constraints=LinearConstraint(mat,0,np.r_[np.ones(len(c)),cap]),
                    options={'time_limit':float(time_limit),'mip_rel_gap':0.0})
                require(result.status==0 and result.x is not None,'Optimal assignment not certified: '+str(result.message))
                rounded=np.rint(result.x)
                require(np.max(np.abs(result.x-rounded))<1e-5,'Nonintegral assignment')
                selected=np.flatnonzero(rounded)
                require(len(np.unique(i[selected]))==len(selected),'Duplicate assignment')
                require(math.isclose(float((score[i[selected]]/scale).sum()),-float(result.fun),rel_tol=1e-8,abs_tol=1e-8),'Solver objective mismatch')
                assigned[i[selected]]=analyst_ids[j[selected]];status[i[selected]]='assigned'
                solver='optimal_milp'
    c['status']=status;c['analyst_id']=assigned
    c['assignment_date']=as_of.isoformat();c['policy']=policy;c['policy_version']=VERSION
    chosen=c[c.status.eq('assigned')].copy()
    used=chosen.groupby('analyst_id').minutes.sum().reindex(analyst_ids,fill_value=0)
    require((used.to_numpy()<=cap).all(),'Analyst capacity exceeded')
    require(chosen.dispute.is_unique,'Duplicate assignment')
    require(active[chosen.index].all(),'Ineligible assignment')
    skillmap=dict(zip(analyst_ids,skills))
    require(all(s in skillmap[j] or '*' in skillmap[j] for s,j in zip(chosen.required_skill,chosen.analyst_id)), 'Incompatible skill')
    c=c.sort_values(['analyst_id','priority_score_usd','dispute'],ascending=[True,False,True],kind='stable')
    c['queue_position']=pd.Series(pd.NA,index=c.index,dtype='Int64')
    mask=c.status.eq('assigned')
    c.loc[mask,'queue_position']=c.loc[mask].groupby('analyst_id').cumcount()+1
    summary=dict(policy=policy,solver_status=solver,candidate_count=len(c),assigned_cases=len(chosen),
        analyst_count=len(a),analysts_used=int((used>0).sum()),available_minutes=int(cap.sum()),
        assigned_minutes=int(chosen.minutes.sum()),remaining_minutes=int(cap.sum()-chosen.minutes.sum()),
        recoverable_amount_usd=float(chosen.recoverable_amount.sum()),
        expected_recovery_usd=float(chosen.expected_recovery_usd.sum()),
        status_counts={str(k):int(v) for k,v in c.status.value_counts().items()})
    return c.reset_index(drop=True),summary


def compare(candidates,analysts,as_of,time_limit=60,outcomes=None):
    plans={};summaries=[];workloads=[]
    for policy in POLICIES:
        q,s=allocate(candidates,analysts,as_of,time_limit,policy)
        selected=q[q.status.eq('assigned')].copy()
        # Retrospective labels are attached only after the full assignment is finalized.
        if outcomes is not None:
            y=selected.dispute.map(outcomes)
            require(y.isin([0,1]).all(),'Missing or invalid historical outcome')
            s.update(observed_wins=int(y.sum()),observed_losses=int(len(y)-y.sum()),
                     win_conditioned_recovery_estimate_usd=float((selected.recoverable_amount*y).sum()))
        roster=analysts.copy();roster['analyst_id']=roster.analyst_id.astype(str).str.strip()
        grouped=selected.groupby('analyst_id').agg(assigned_cases=('dispute','size'),assigned_minutes=('minutes','sum'),
                     recoverable_amount_usd=('recoverable_amount','sum'),expected_recovery_usd=('expected_recovery_usd','sum'))
        w=roster[['analyst_id','capacity_minutes']].merge(grouped,left_on='analyst_id',right_index=True,how='left').fillna(0)
        w['capacity_minutes']=pd.to_numeric(w.capacity_minutes).astype(int)
        w['assigned_cases']=w.assigned_cases.astype(int);w['assigned_minutes']=w.assigned_minutes.astype(int)
        w['remaining_minutes']=w.capacity_minutes-w.assigned_minutes
        w['utilization']=np.divide(w.assigned_minutes,w.capacity_minutes,out=np.zeros(len(w),float),where=w.capacity_minutes.to_numpy()>0)
        w['policy']=policy
        plans[policy]=q;summaries.append(s);workloads.append(w)
    # The combined solution optimizes the same expected-value function over the same feasible set.
    # A nonpositive-score case may remain unassigned; all feasible positive-value choices are considered.
    require(summaries[1]['expected_recovery_usd']+max(1e-5,1e-8*summaries[0]['expected_recovery_usd'])>=summaries[0]['expected_recovery_usd'],'Expected-value comparison does not reconcile')
    return plans,summaries,pd.concat(workloads,ignore_index=True)


def scenario(f,day=1,days=65,analyst_count=40,minutes=30,capacity=360,seed=2025,as_of=date(2025,10,1)):
    require(1<=day<=days<=len(f),'Scenario day must be within the processing window')
    require(1<=analyst_count<=10000 and 1<=minutes<=1440 and 0<=capacity<=1440,'Invalid scenario staffing')
    f=f.sort_values('dispute',kind='stable').reset_index(drop=True)
    order=np.random.default_rng(seed).permutation(len(f))
    # Nonoverlapping hypothetical daily arrivals; no historical timing or carryover is inferred.
    subset=f.iloc[order[(day-1)*len(f)//days:day*len(f)//days]].copy()
    c=pd.DataFrame(dict(dispute=subset.dispute.to_numpy(str),probability=subset.selected_probability.to_numpy(float),
        recoverable_amount=subset.provider_payment__selected.to_numpy(float),minutes=minutes,eligible='1',already_assigned='0',
        available_date=as_of.isoformat(),deadline_date=(as_of+timedelta(days=7)).isoformat(),required_skill='general'))
    a=pd.DataFrame(dict(analyst_id=[f'A{i:03d}' for i in range(1,analyst_count+1)],capacity_minutes=capacity,skills='general'))
    outcomes=subset.set_index('dispute').actual
    return c,a,outcomes


def render(report, workload):
    esc = lambda x: html.escape(str(x))
    def money(x):
        sign = '-' if x < 0 else ''
        x = abs(x)
        return sign + (f'${x/1e6:,.1f} M' if x >= 1e6 else f'${x/1e3:,.1f} K' if x >= 1000 else f'${x:,.2f}')
    def signed_money(x):
        return ('+' if x > 0 else '') + money(x)
    def count(x):
        return f'{x:,}'
    def hours(x):
        return f'{x/60:,.1f}'
    def rate(n, d):
        return f'{n/d:.2%}' if d else '—'
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th scope="col">'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr><th scope="row">'+esc(row[0])+'</th>'+''.join('<td>'+esc(v)+'</td>' for v in row[1:])+'</tr>' for row in rows)+'</tbody></table></div>'
    def tiles(items):
        return '<div class="tiles">'+''.join('<div class="tile"><small>'+esc(k)+'</small><strong>'+esc(v)+'</strong></div>' for k,v in items)+'</div>'
    b, t = report['policies']
    historical = report['mode'] == 'historical_scenario'
    delta = t['expected_recovery_usd'] - b['expected_recovery_usd']
    def row(label, fn):
        return [label, fn(b), fn(t)]
    statuses = t['status_counts']
    labels = {
        'assigned': 'Assigned to analysts',
        'not_selected_capacity': 'Not selected within available capacity',
        'nonpositive_priority': 'No positive expected recovery',
        'already_assigned': 'Already assigned',
        'ineligible': 'Not eligible for recovery',
        'not_yet_available': 'Not yet available for processing',
        'expired': 'Past processing deadline',
        'no_compatible_capacity': 'No compatible analyst with sufficient capacity',
    }
    body = '<h2>Daily case selection</h2>' + tiles([
        ('Disputes available for selection', count(t['candidate_count'])),
        ('Disputes selected and assigned', count(t['assigned_cases'])),
        ('Disputes not assigned', count(t['candidate_count']-t['assigned_cases'])),
        ('Share of disputes assigned', rate(t['assigned_cases'], t['candidate_count']))])
    reasons = []
    for k,v in sorted(statuses.items(),key=lambda kv:(-kv[1],kv[0])):
        if k == 'assigned' or not v:
            continue
        if k == 'not_selected_capacity':
            reasons.append(f'{count(v)} not selected due to processing capacity constraints')
        elif k == 'nonpositive_priority':
            reasons.append(f'{count(v)} case has no positive expected recovery' if v == 1 else f'{count(v)} cases have no positive expected recovery')
        else:
            reasons.append(f'{count(v)} {labels.get(k,k.replace("_"," ")).lower()}')
    if reasons:
        summary = ', '.join(reasons[:-1]) + ', and ' + reasons[-1] if len(reasons) > 1 else reasons[0]
        body += '<p class="detail">'+esc(summary)+'.</p>'
    body += '<h3>Selection performance</h3>' + tiles([
        ('Additional expected recovery vs. traditional', signed_money(delta))])
    rows = [row('Disputes assigned', lambda s:count(s['assigned_cases'])),
            row('Total recoverable amount', lambda s:money(s['recoverable_amount_usd'])),
            row('Expected recovery', lambda s:money(s['expected_recovery_usd']))]
    if historical:
        rows += [row('Actual wins', lambda s:count(s['observed_wins'])),
                 row('Actual losses', lambda s:count(s['observed_losses'])),
                 row('Actual win rate', lambda s:rate(s['observed_wins'],s['assigned_cases'])),
                 row('Estimated recovery from actual wins', lambda s:money(s['win_conditioned_recovery_estimate_usd']))]
    body += table(['Metric', TRADITIONAL, COMBINED], rows)
    body += '<p class="detail">Expected recovery uses predicted probabilities; historical recovery estimates use recorded outcomes.</p>' if historical else '<p class="detail">Expected recovery uses predicted probabilities and recoverable amounts, not collected cash.</p>'
    body += '<h2>Analyst capacity utilization</h2>' + tiles([
        ('Analysts assigned / available', f"{count(t['analysts_used'])} / {count(t['analyst_count'])}"),
        ('Available analyst hours',hours(t['available_minutes'])),
        ('Analyst hours used',hours(t['assigned_minutes'])),
        ('Team capacity utilization',rate(t['assigned_minutes'],t['available_minutes']))])
    cfg = report.get('scenario',{})
    if t['remaining_minutes']:
        body += '<p class="detail">Unused analyst hours: '+esc(hours(t['remaining_minutes']))+'.</p>'
    w = workload[workload.policy.eq(COMBINED)]
    body += '<h3>Individual analyst workload</h3>'+table(['Analyst','Disputes','Hours used','Hours available','Hours unused','Utilization','Expected recovery'],[[r.analyst_id,count(int(r.assigned_cases)),hours(r.assigned_minutes),hours(r.capacity_minutes),hours(r.remaining_minutes),f'{r.utilization:.1%}',money(r.expected_recovery_usd)] for r in w.itertuples(index=False)])
    if historical:
        scope = [f"Operational inputs are scenario assumptions: {cfg['analyst_count']:,} analysts, {cfg['minutes_per_case']} minutes per dispute and {cfg['productive_minutes']/60:g} productive hours per analyst per day.",
                 f"Disputes are partitioned into {cfg['working_days']} nonoverlapping hypothetical arrival days using a seeded permutation, not actual arrival dates. No carryover is simulated.",
                 'Actual historical outcomes are used after selection only. Recovery estimates use the amount on provider wins and zero on losses.']
    else:
        scope = report['scope']
    body += '<h2>Scope and assumptions</h2><ul>'+''.join('<li>'+esc(x)+'</li>' for x in scope)+'</ul>'
    if report.get('note'):
        body += '<p class="detail">'+esc(report['note'])+'</p>'
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Daily analyst allocation</title><style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#172c3c;font:15px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;margin:0}main{max-width:1280px;margin:auto;padding:30px 24px 48px}h1{font-size:32px;margin:0 0 4px}h2{font-size:23px;margin:32px 0 12px}h3{font-size:17px;margin:22px 0 10px}p{margin:8px 0 18px;color:#4d6274}.detail{font-size:13px;margin:10px 0 16px}.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:14px 0}.tile{background:white;border:1px solid #d8e0e6;border-radius:9px;padding:18px}.tiles:has(>.tile:only-child){grid-template-columns:minmax(0,1fr);max-width:440px}.tile small{display:block;color:#526477;font-size:13px}.tile strong{display:block;font-size:24px;margin-top:6px;overflow-wrap:anywhere}.scroll{overflow:auto;border:1px solid #d8e0e6;border-radius:8px}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}thead th{background:#e7eff5;text-align:right}tbody th{font-weight:500;text-align:left}td,th{padding:12px;border-bottom:1px solid #dbe3e8;text-align:right}td:first-child,th:first-child{text-align:left}tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}li{margin:5px 0}@media(max-width:800px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}td,th{padding:9px;font-size:13px}}@media(max-width:420px){main{padding:18px 12px 32px}.tiles{grid-template-columns:1fr}.tile{padding:14px}h1{font-size:25px}}
</style></head><body><main><h1>Daily analyst allocation</h1><p>'''+esc('Hypothetical daily workload' if historical else 'External daily snapshot')+' | '+esc(report['assignment_date'])+'</p>'+body+'</main></body></html>'


def regenerate_html(out):
    report = json.loads((out/'allocation_report.json').read_text(encoding='utf-8'))
    workload = pd.read_csv(out/'allocation_workload.csv', dtype={'analyst_id':str})
    require([s['policy'] for s in report['policies']]==list(POLICIES),'Unexpected policy order in saved report')
    for s in report['policies']:
        w = workload[workload.policy.eq(s['policy'])]
        require(len(w)==s['analyst_count'] and w.analyst_id.is_unique,'Saved workload roster does not match report')
        for col,key in [('assigned_cases','assigned_cases'),('assigned_minutes','assigned_minutes'),('capacity_minutes','available_minutes'),('remaining_minutes','remaining_minutes'),('expected_recovery_usd','expected_recovery_usd')]:
            require(math.isclose(float(w[col].sum()),float(s[key]),rel_tol=1e-9,abs_tol=1e-5),f'Saved workload does not match report: {col}')
    with tempfile.TemporaryDirectory(prefix='.allocation-html-',dir=out) as tmp:
        path = Path(tmp)/'allocation_report.html'
        path.write_text(render(report,workload),encoding='utf-8')
        path.replace(out/'allocation_report.html')
    print('HTML regenerated from existing allocation results:',out/'allocation_report.html')


def save(out,report,plans,workload):
    out.mkdir(parents=True,exist_ok=True)
    # Export all candidate statuses for the combined policy; retain both policies in the workload summary.
    with tempfile.TemporaryDirectory(prefix='.allocation-',dir=out) as tmp:
        p=Path(tmp)
        plans[COMBINED].to_csv(p/'allocation_queue.csv',index=False)
        workload.to_csv(p/'allocation_workload.csv',index=False)
        (p/'allocation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (p/'allocation_report.html').write_text(render(report,workload),encoding='utf-8')
        for name in ('allocation_queue.csv','allocation_workload.csv','allocation_report.json','allocation_report.html'):
            (p/name).replace(out/name)


def self_test():
    day=date(2025,10,1)
    c=pd.DataFrame(dict(dispute=['A','B','C','D'],probability=[.2,.9,.8,.99],recoverable_amount=[100000,80000,60000,5000],minutes=30,eligible='1',already_assigned='0',available_date='2025-10-01',deadline_date='2025-10-08',required_skill='general'))
    a=pd.DataFrame(dict(analyst_id=['one','two'],capacity_minutes=[30,30],skills='general'))
    q,s,w=compare(c,a,day,outcomes=pd.Series([0,1,1,1],index=c.dispute))
    assert s[0]['expected_recovery_usd']==92000 and s[1]['expected_recovery_usd']==120000
    assert s[0]['win_conditioned_recovery_estimate_usd']==80000 and s[1]['win_conditioned_recovery_estimate_usd']==140000
    assert set(q[COMBINED].loc[q[COMBINED].status.eq('assigned'),'dispute'])=={'B','C'}
    # Outcome labels cannot change selected disputes.
    q2,_,_=compare(c,a,day,outcomes=pd.Series([1,0,0,0],index=c.dispute))
    pd.testing.assert_frame_equal(q[COMBINED],q2[COMBINED])
    # Heterogeneous duration and compatibility require the general optimizer.
    d=c.copy();d['minutes']=[60,30,30,15];d['required_skill']=['medical','medical','surgical','surgical']
    roster=pd.DataFrame(dict(analyst_id=['one','two'],capacity_minutes=[60,30],skills=['medical','surgical']))
    q3,s3,_=compare(d,roster,day)
    assert s3[1]['solver_status']=='optimal_milp' and s3[1]['expected_recovery_usd']==120000
    assert s3[1]['assigned_minutes']==60
    # Test each exclusion reason, including claims already assigned outside this run.
    e=pd.concat([c.iloc[[0]]]*6,ignore_index=True);e['dispute']=list('EFGHIJ')
    e.loc[0,'already_assigned']='1';e.loc[1,'eligible']='0';e.loc[2,'available_date']='2025-10-02'
    e.loc[3,['available_date','deadline_date']]=['2025-09-01','2025-09-30'];e.loc[4,'probability']=0;e.loc[5,'required_skill']='other'
    x,sm=allocate(e,a,day)
    assert sm['assigned_cases']==0 and set(x.status)=={'already_assigned','ineligible','not_yet_available','expired','nonpositive_priority','no_compatible_capacity'}
    # Check zero-capacity rosters, empty queues, deterministic repeated assignments.
    zero=a.assign(capacity_minutes=0);assert allocate(c,zero,day)[1]['assigned_cases']==0
    assert allocate(c.iloc[:0],a,day)[1]['assigned_cases']==0
    pd.testing.assert_frame_equal(q[COMBINED],allocate(c,a,day)[0])
    print('Allocation self-test passed: ranking, exact constrained assignment, outcomes, eligibility, capacity, skills and duplicate prevention.')



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--demo',action='store_true')
    p.add_argument('--html-only',action='store_true',help='Regenerate HTML from the existing JSON and analyst workload CSV')
    p.add_argument('--candidates',type=Path);p.add_argument('--analysts',type=Path);p.add_argument('--as-of',type=date.fromisoformat)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--predictions',type=Path,default=PRED)
    p.add_argument('--analyst-count',type=int,default=40);p.add_argument('--minutes-per-case',type=int,default=30)
    p.add_argument('--productive-minutes',type=int,default=360);p.add_argument('--working-days',type=int,default=65,help='Number of hypothetical arrival groups (default: 65, roughly a five-day-workweek quarter)')
    p.add_argument('--scenario-day',type=int,default=1);p.add_argument('--seed',type=int,default=2025)
    p.add_argument('--time-limit',type=float,default=60);p.add_argument('--note',default='')
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.html_only:regenerate_html(args.out);return
    require(math.isfinite(args.time_limit) and args.time_limit>0,'Invalid solver time limit')
    if args.demo:
        require(args.candidates is None and args.analysts is None,'Demo and external snapshots are mutually exclusive')
        from .values import load_inputs
        f,_,hashes=load_inputs(OUT/'recovery_values.npz',OUT/'value_validation.json',args.predictions)
        final=json.loads((OUT/'evaluation_report.json').read_text())
        require(final['input_sha256']==hashes and final['common_population']==len(f),'Inputs differ from the saved financial evaluation')
        as_of=args.as_of or date(2025,10,1)
        c,a,y=scenario(f,args.scenario_day,args.working_days,args.analyst_count,args.minutes_per_case,args.productive_minutes,args.seed,as_of)
        config=dict(scenario_day=args.scenario_day,working_days=args.working_days,analyst_count=args.analyst_count,
                    minutes_per_case=args.minutes_per_case,productive_minutes=args.productive_minutes,seed=args.seed)
        scope=['Estimated recoverable amounts and frozen probabilities for historical disputes; operational inputs are scenario assumptions.',
               'Disputes are partitioned into nonoverlapping hypothetical arrival days using a seeded permutation, not actual arrival dates.',
               'The demo assumes all sampled disputes are available, eligible and unassigned, general skills and a seven-day deadline window. No carryover is simulated.',
               'Actual historical outcomes are used after selection only. Recovery estimates use amount on provider wins and zero on losses; not collected cash.',
               'The source uses retrospective offer-stage features; a real daily queue requires verified as-of inputs.']
        mode='historical_scenario'
    else:
        if any(v is None for v in (args.candidates,args.analysts,args.as_of)):p.error('Use --demo or provide --candidates, --analysts and --as-of')
        c=read_csv(args.candidates);a=read_csv(args.analysts);y=None;as_of=args.as_of;config={}
        hashes={'candidates':digest(args.candidates),'analysts':digest(args.analysts)}
        scope=['External daily snapshot and analyst roster supplied by the operator. Eligibility, availability, deadlines, existing assignments and skill requirements must be established upstream.',
               'Recoverable amounts and probabilities are decision-time inputs. Results are expected recovery, not realized payments.',
               'Capacity minutes must be net of existing workload. This is a read-only assignment plan, not a transaction in a claim-management system. Refresh the snapshot before executing another plan.']
        mode='external_snapshot'
    plans,metrics,work=compare(c,a,as_of,args.time_limit,y)
    report=dict(version=VERSION,mode=mode,assignment_date=as_of.isoformat(),generated_at=datetime.now(timezone.utc).isoformat(),
                input_sha256=hashes,code_sha256=digest(__file__),scenario=config,policies=metrics,note=args.note,scope=scope+[
                'Both policies use the same queue and analyst roster. With unequal processing times, selected counts may differ; compare under equal available minutes, not necessarily equal case counts.',
                'Deadlines define eligibility for the decision day, not a mandatory earliest-deadline service rule. Unassigned cases require separate review.',
                'Only the combined-engine plan is exported for operational review; the traditional policy is a shadow benchmark.'] )
    save(args.out,report,plans,work)
    print(json.dumps(report,indent=2,allow_nan=False));print('Reports:',args.out/'allocation_report.html')


if __name__=='__main__':main()
