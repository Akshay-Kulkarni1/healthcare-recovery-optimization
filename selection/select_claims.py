#!/usr/bin/env python3
"""Evaluate ranked dispute-selection policies and optimize daily analyst assignments.

Historical outcome evaluation uses frozen Q4 predictions. Monetary inputs are
supplied explicitly; historical outcomes are not observed cash collections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from datetime import date, datetime, timezone
import numpy as np
import pandas as pd

VERSION = '1.0.1'
ROOT = Path('outputs/idr')
PREDICTION_FILE = 'evaluation_dataset.npz'
CAPACITIES = (0.01, 0.05, 0.10, 0.25, 0.50)
Q4_N = 540177
Q4_WINS = 453260


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_csv(frame, path):
    temp = path.with_suffix('.csv.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def record_run(root, entry):
    """Append run provenance and aggregate results; no claim identifiers in the log."""
    with (root / 'selection_history.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry, allow_nan=False, separators=(',', ':')) + '\n')


def load_history(path):
    columns = ['dispute', 'quarter', 'actual', 'default_status',
               'selected_probability', 'incumbent_probability']
    with np.load(path, allow_pickle=False) as source:
        frame = pd.DataFrame({c: source['p__' + c] for c in columns})
    require(len(frame) == Q4_N and frame.dispute.is_unique and
            frame.dispute.str.strip().ne('').all(), 'Invalid historical cohort')
    require(frame.quarter.eq('2025Q4').all(), 'Unexpected reporting quarter')
    require(frame.actual.isin([0, 1]).all() and int(frame.actual.sum()) == Q4_WINS,
            'Historical outcome totals do not reconcile')
    for col in ['selected_probability', 'incumbent_probability']:
        validate_probability(frame[col])
    return frame


def validate_probability(series):
    p = series.to_numpy(dtype=float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            'Probabilities must be finite and in [0, 1]')


def require_columns(frame, columns):
    require(set(columns) <= set(frame.columns),
            'Missing columns: ' + ', '.join(sorted(set(columns) - set(frame.columns))))


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def unique_ids(frame, key):
    require(frame[key].str.strip().ne('').all() and frame[key].is_unique,
            f'{key} must be nonempty and unique')


def numeric(frame, columns, minimum=0, integer=False):
    for col in columns:
        a = pd.to_numeric(frame[col], errors='raise').to_numpy(dtype=float)
        require(np.isfinite(a).all() and (a >= minimum).all(), f'Invalid {col}')
        if integer:
            require((a == np.floor(a)).all(), f'{col} must be an integer')
        frame[col] = a


def expected_value(p, win, loss, cost):
    return p * win + (1 - p) * loss - cost


def rank_indices(scores, ids):
    """Descending score, then ascending stable dispute identifier."""
    return np.lexsort((np.asarray(ids), -np.asarray(scores, dtype=float)))


def backtest(history, economics=None):
    """Compare fixed count budgets. Labels are used only after ranking.

    If economics is supplied, its amounts are conditional recovery assumptions,
    not realized payments. All input rows must match the full Q4 cohort.
    """
    f = history.copy()
    monetary = economics is not None
    if monetary:
        cols = ['dispute', 'win_value', 'loss_value', 'pursuit_cost']
        require_columns(economics, cols)
        e = economics[cols].copy()
        unique_ids(e, 'dispute')
        numeric(e, cols[1:])
        require(len(e) == len(f) and set(e.dispute) == set(f.dispute),
                'Economics must cover the historical cohort exactly')
        f = f.merge(e, on='dispute', validate='one_to_one', sort=False)
    else:
        # Unit-value outcome benchmark, not a dollar-valued scenario.
        f = f.assign(win_value=1.0, loss_value=0.0, pursuit_cost=0.0)
    f['ev'] = expected_value(f.selected_probability, f.win_value,
                             f.loss_value, f.pursuit_cost)
    f['previous_ev'] = expected_value(f.incumbent_probability, f.win_value,
                                      f.loss_value, f.pursuit_cost)
    f['conditional_outcome_value'] = np.where(f.actual == 1, f.win_value,
                                              f.loss_value) - f.pursuit_cost
    require(np.isfinite(f.ev).all() and np.isfinite(f.previous_ev).all() and np.isfinite(f.conditional_outcome_value).all(),
            'Non-finite financial values')
    results = []
    for segment, pool in [('all', f), ('contested_retrospective', f[f.default_status.eq('No')])]:
        n = len(pool)
        require(n > 0, 'Empty evaluation segment')
        y = pool.actual.to_numpy()
        p = pool.selected_probability.to_numpy()
        ev = pool.ev.to_numpy()
        previous_ev = pool.previous_ev.to_numpy()
        previous_p = pool.incumbent_probability.to_numpy()
        value = pool.conditional_outcome_value.to_numpy()
        prevalence = float(y.mean())
        scores = {'hybrid_probability': p, 'previous_probability': pool.incumbent_probability.to_numpy()}
        if monetary:
            scores.update(expected_net_value=ev, previous_expected_net_value=previous_ev,
                          win_value=pool.win_value.to_numpy())
        orders = {name: rank_indices(s, pool.dispute) for name, s in scores.items()}
        for fraction in CAPACITIES:
            k = math.ceil(n * fraction)
            baseline = k * prevalence
            for name in ['random_expectation', *orders]:
                if name == 'random_expectation':
                    wins = baseline
                    predicted_wins = k * p.mean()
                    expected = k * ev.mean()
                    previous_expected = k * previous_ev.mean()
                    previous_predicted_wins = k * previous_p.mean()
                    observed = k * value.mean()
                    selected = k
                else:
                    ix = orders[name][:k]
                    # Only positive expected-value cases are pursued by the EV policy.
                    # Other policies use the full count budget as comparison baselines.
                    if name == 'expected_net_value':
                        ix = ix[ev[ix] > 0]
                    elif name == 'previous_expected_net_value':
                        ix = ix[previous_ev[ix] > 0]
                    selected = len(ix)
                    wins = int(y[ix].sum())
                    predicted_wins = float(p[ix].sum())
                    expected = float(ev[ix].sum())
                    previous_expected = float(previous_ev[ix].sum())
                    previous_predicted_wins = float(previous_p[ix].sum())
                    observed = float(value[ix].sum())
                results.append(dict(segment=segment, policy=name, pool_size=n,
                    capacity_fraction=fraction, capacity_cases=k, selected_cases=selected,
                    provider_wins=float(wins), predicted_wins_hybrid=float(predicted_wins),
                    predicted_wins_previous=float(previous_predicted_wins),
                    observed_win_rate=float(wins/selected) if selected else None,
                    lift=float(wins/selected/prevalence) if selected else None,
                    incremental_wins_vs_full_random_budget=float(wins-baseline),
                    expected_net_value_hybrid=float(expected), expected_net_value_previous=float(previous_expected),
                    outcome_conditioned_net_value=float(observed),
                    incremental_outcome_value_vs_full_random_budget=float(observed-k*value.mean()),
                    value_basis='supplied_conditional_USD' if monetary else 'unit_win_value',
                    result_kind='random_expected' if name == 'random_expectation' else 'historical_selected',
                    outcome_basis='observed_binary_outcomes_not_cash'))
    result = pd.DataFrame(results)
    require(np.isfinite(result.select_dtypes(include='number').drop(columns=['observed_win_rate','lift'])).all().all(),
            'Non-finite aggregate result')
    return result


def parse_dates(series, name):
    try:
        return [date.fromisoformat(str(x)) for x in series]
    except ValueError as exc:
        raise ValueError(f'{name} must use YYYY-MM-DD') from exc


def allocate(candidates, analysts, as_of, time_limit=60):
    """Exact mixed-integer assignment for one decision-day snapshot.

    Each dispute can be assigned once. Each analyst has a minute budget and
    explicit compatible skills. The date window is inclusive. A candidate must
    already be legally/operationally eligible, unassigned and available.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    cc = ['dispute', 'probability', 'win_value', 'loss_value', 'pursuit_cost',
          'minutes', 'eligible', 'available_date', 'deadline_date', 'required_skill']
    ac = ['analyst_id', 'capacity_minutes', 'skills']
    require_columns(candidates, cc)
    require_columns(analysts, ac)
    f = candidates[cc].copy().sort_values('dispute').reset_index(drop=True)
    a = analysts[ac].copy().sort_values('analyst_id').reset_index(drop=True)
    unique_ids(f, 'dispute'); unique_ids(a, 'analyst_id')
    require(len(a) > 0, 'At least one analyst is required')
    numeric(f, ['probability', 'win_value', 'loss_value', 'pursuit_cost'])
    validate_probability(f.probability)
    numeric(f, ['minutes'], minimum=1, integer=True)
    numeric(a, ['capacity_minutes'], integer=True)
    require(f.eligible.isin(['0', '1']).all(), 'eligible must be 0 or 1')
    require(f.required_skill.str.strip().ne('').all(), 'Required skill must be explicit')
    start = parse_dates(f.available_date, 'available_date')
    end = parse_dates(f.deadline_date, 'deadline_date')
    require(all(s <= e for s, e in zip(start, end)), 'Invalid availability window')
    skills = [set(x.strip() for x in s.split(';') if x.strip()) for s in a.skills]
    f['expected_net_value'] = expected_value(f.probability, f.win_value, f.loss_value, f.pursuit_cost)
    require(np.isfinite(f.expected_net_value).all(), 'Non-finite expected value')
    f['status'] = 'not_selected_capacity'
    f['analyst_id'] = ''
    edges = []
    for i, row in enumerate(f.itertuples(index=False)):
        if row.eligible != '1': reason = 'ineligible'
        elif start[i] > as_of: reason = 'not_yet_available'
        elif end[i] < as_of: reason = 'expired'
        elif row.expected_net_value <= 0: reason = 'nonpositive_expected_value'
        else:
            feasible = [j for j, s in enumerate(skills) if
                        (row.required_skill in s or '*' in s) and a.capacity_minutes.iat[j] >= row.minutes]
            reason = 'not_selected_capacity' if feasible else 'no_compatible_capacity'
            require(len(edges) + len(feasible) <= 200000,
                    'Assignment graph exceeds 200,000 edges; narrow the daily candidate pool')
            edges.extend((i, j) for j in feasible)
        f.at[i, 'status'] = reason
    require(len(edges) <= 200000, 'Assignment graph exceeds 200,000 edges; narrow the daily candidate pool')
    if edges:
        i, j = np.asarray(edges, dtype=int).T
        m = len(edges)
        col = np.arange(m)
        minutes = f.minutes.to_numpy()[i]
        matrix = coo_matrix((np.r_[np.ones(m), minutes],
                            (np.r_[i, len(f)+j], np.r_[col, col])), shape=(len(f)+len(a), m)).tocsc()
        objective = f.expected_net_value.to_numpy()[i]
        result = milp(c=-objective, integrality=np.ones(m), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, 0, np.r_[np.ones(len(f)), a.capacity_minutes]),
                      options={'time_limit': float(time_limit), 'mip_rel_gap': 0.0})
        require(result.status == 0 and result.x is not None,
                'Optimal assignment not certified: ' + str(result.message))
        rounded = np.rint(result.x)
        require(np.max(np.abs(result.x-rounded)) < 1e-5, 'Non-integral assignment')
        chosen = np.flatnonzero(rounded)
        require(len(set(i[chosen])) == len(chosen), 'Duplicate assignment')
        for k in chosen:
            f.at[i[k], 'analyst_id'] = a.analyst_id.iat[j[k]]
            f.at[i[k], 'status'] = 'assigned'
        for analyst, used in f[f.status.eq('assigned')].groupby('analyst_id').minutes.sum().items():
            require(used <= a.set_index('analyst_id').capacity_minutes[analyst], 'Capacity violation')
        require(abs(float(objective[chosen].sum()) + result.fun) <= 1e-6 * max(1, abs(result.fun)),
                'Objective reconciliation failed')
    f['assignment_date'] = as_of.isoformat()
    f['policy_version'] = VERSION
    selected = f[f.status.eq('assigned')]
    summary = dict(assigned=int(len(selected)), total_minutes=int(selected.minutes.sum()),
                   capacity_minutes=int(a.capacity_minutes.sum()),
                   expected_net_recovery_USD=float(selected.expected_net_value.sum()),
                   status_counts={str(k):int(v) for k,v in f.status.value_counts().items()},
                   solver_status='optimal' if edges else 'no_feasible_positive_value_assignments')
    return f, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('backtest', help='Evaluate fixed-capacity selection on saved Q4 predictions')
    b.add_argument('--root', type=Path, default=ROOT, help='Prediction artifact directory')
    b.add_argument('--out', type=Path, default=Path('outputs/selection'), help='Selection result directory')
    b.add_argument('--economics', type=Path, help='Optional complete Q4 conditional-dollar input CSV')
    b.add_argument('--note', default='Initial policy comparison')
    q = sub.add_parser('allocate', help='Optimize one externally supplied daily candidate snapshot')
    q.add_argument('--root', type=Path, default=ROOT, help='Prediction artifact directory')
    q.add_argument('--out', type=Path, default=Path('outputs/selection'), help='Selection result directory')
    q.add_argument('--candidates', required=True, type=Path)
    q.add_argument('--analysts', required=True, type=Path)
    q.add_argument('--as-of', required=True, type=date.fromisoformat)
    q.add_argument('--time-limit', type=float, default=60)
    q.add_argument('--note', default='Daily allocation')
    args = parser.parse_args()
    require(args.root.is_dir(), f'Prediction directory not found: {args.root}')
    require(args.out.resolve() != args.root.resolve(), 'Selection outputs must be separate from prediction artifacts')
    args.out.mkdir(parents=True, exist_ok=True)
    run = dict(version=VERSION, code_sha256=sha256(__file__),
               executed_at=datetime.now(timezone.utc).isoformat(), command=args.command, note=args.note)
    if args.command == 'backtest':
        path = args.root / PREDICTION_FILE
        history = load_history(path)
        result = backtest(history, read_csv(args.economics) if args.economics else None)
        atomic_csv(result, args.out / 'selection_metrics.csv')
        run.update(dataset_sha256=sha256(path), economics_sha256=sha256(args.economics) if args.economics else None,
                   capacities=list(CAPACITIES), results=json.loads(result.to_json(orient='records')))
        record_run(args.out, run)
        cols = ['segment','policy','capacity_cases','selected_cases','provider_wins','observed_win_rate','lift']
        print(result[result.capacity_fraction.eq(.1)][cols].to_string(index=False))
        print('Value basis:', result.value_basis.iloc[0])
    else:
        require(np.isfinite(args.time_limit) and args.time_limit > 0, 'Invalid time limit')
        queue, summary = allocate(read_csv(args.candidates), read_csv(args.analysts), args.as_of, args.time_limit)
        atomic_csv(queue, args.out / 'analyst_assignments.csv')
        run.update(as_of=args.as_of.isoformat(), candidates_sha256=sha256(args.candidates),
                   analysts_sha256=sha256(args.analysts), summary=summary)
        record_run(args.out, run)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
