#!/usr/bin/env python3
"""Estimate Federal IDR payment amounts using anonymous financial observations.

Compare hierarchical monetary references, ratio reconstruction, and conditional
mean regression. Development selection uses Q3; Q4 monetary evaluation uses
anonymous records with known amounts. No record-level linkage between the CMS
anonymous and identified tables is performed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = '1.0.0'
SEED = 42
MISSING = {'', 'N/R', 'NR', 'N/A', 'NA', 'REDACTED', '^', '+', '*', 'NULL', 'NAN'}
STATES = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR VI GU AS MP'.split())
PROVIDER = 'IN FAVOR OF PROVIDER/FACILITY/AA PROVIDER'
INSURER = 'IN FAVOR OF PLAN/ISSUER'
COMPONENT = 'COMPONENT ITEM OR SERVICE'
SHARED = {
    'code_type': 'Type of Service Code',
    'code': 'Service Code',
    'place': 'Place of Service Code',
    'item_type': 'Dispute Line Item Type',
    'initiator': 'Initiating Party',
    'idre': 'Certified IDR Entity',
}
MONEY = {
    'qpa': 'QPA',
    'provider': 'Provider/Facility Offer',
    'insurer': 'Health Plan/Issuer Offer',
    'initial': 'Initial Payment Amount',
    'costshare': 'Cost-Sharing Amount',
}
RATIOS = {
    'q_rel': 'QPA as Percent of Median QPA',
    'p_rel': 'Provider/Facility Offer as Percent of Median Provider/Facility Offer Amount',
    'i_rel': 'Health Plan/Issuer Offer as Percent of Median Health Plan/Issuer Offer Amount',
    'p_q': 'Provider/Facility Offer as % of QPA',
    'i_q': 'Health Plan/Issuer Offer as % of QPA',
}
IDENTIFIED = {
    **SHARED, **RATIOS,
    'dispute': 'Dispute Number', 'dli': 'DLI Number',
    'state': 'Location of Service',
    'line_winner': 'Offer Selected from Provider or Issuer',
    'dispute_winner': 'Payment Determination Outcome',
    'default_status': 'Default Decision',
}
ANONYMOUS = {
    **SHARED, **MONEY, 'region': 'Geographical Region',
    'pickup': 'Air Ambulance Pick-up Location',
}
CATS = ['code_type', 'code', 'place', 'item_type', 'initiator', 'idre', 'state', 'segment']
AMOUNTS = list(MONEY)
LEVELS = [
    ['segment', 'code_type', 'code', 'state', 'place', 'item_type'],
    ['segment', 'code_type', 'code', 'state', 'place'],
    ['segment', 'code_type', 'code', 'state'],
    ['segment', 'code_type', 'code', 'place'],
    ['segment', 'code_type', 'code'],
]
METHODS = ['historical_median', 'ratio_reconstruction', 'conditional_mean']
# Exact source-member identities from the original data preparation manifest.
SOURCE_IDENTITIES = {
    (3, 'offers'): (1587953, 'b10cb9f9'),
    (4, 'offers'): (1419980, '56006006'),
    (4, 'air'): (12296, '516994ad'),
    (4, 'emergency'): (1407684, 'a467badd'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def category(s):
    s = s.astype('string').str.strip().str.upper().str.replace(r'\s+', ' ', regex=True)
    return s.mask(s.isin(MISSING)).fillna('__MISSING__')


def numbers(s, *, ratio=False, audit=None):
    s = s.astype('string').str.strip()
    explicit_percent = s.str.endswith('%', na=False)
    v = pd.to_numeric(s.str.replace(r'[$,%]', '', regex=True), errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
    if ratio:
        v[explicit_percent.to_numpy(dtype=bool)] /= 100.0
    if audit is not None:
        missing = s.str.upper().isin(MISSING).to_numpy(dtype=bool)
        counts = {'nonnegative_numeric': int((np.isfinite(v) & (v >= 0)).sum()),
                  'negative_numeric_excluded': int((np.isfinite(v) & (v < 0)).sum()),
                  'missing_or_suppressed_token': int(missing.sum()),
                  'other_invalid': int((~np.isfinite(v) & ~missing).sum())}
        for name, n in counts.items():
            audit[name] = audit.get(name, 0) + n
    v[(~np.isfinite(v)) | (v < 0)] = np.nan
    return v


def msa_state(s):
    """A single-state MSA is a state proxy; multi-state MSAs remain unknown."""
    def one(x):
        m = re.search(r',\s*([A-Z]{2}(?:\s*-\s*[A-Z]{2})*)\s*$', x)
        return m.group(1) if m and m.group(1) in STATES else '__MISSING__'
    lookup = {x: one(x) for x in s.unique()}
    return s.map(lookup).astype('string')


def kind(filename):
    name = filename.lower().replace('-', ' ')
    if 'qpa and offers' in name:
        return 'offers'
    if 'oon air ambulance' in name:
        return 'air'
    if 'oon emergency' in name and 'non emergency' in name:
        return 'emergency'
    return None


def member_for(z, k):
    found = [m for m in z.infolist() if m.filename.lower().endswith('.csv') and kind(m.filename) == k]
    require(len(found) == 1, f'Expected one {k} CSV in {z.filename}')
    return found[0]


def read_source(raw, quarter, k, mapping, *, ids=None, chunk_size=150_000):
    """Project only required columns while streaming the original CSV from ZIP."""
    path = raw / f'2025_q{quarter}.zip'
    parts, count, audit = [], 0, {}
    with zipfile.ZipFile(path) as z:
        m = member_for(z, k)
        expected = SOURCE_IDENTITIES.get((quarter, k))
        if expected is not None:
            require(f'{m.CRC:08x}' == expected[1], f'{m.filename}: source checksum differs from the frozen project')
        with z.open(m) as f:
            header = pd.read_csv(f, nrows=0, encoding='utf-8-sig').columns
        missing = set(mapping.values()) - set(header)
        require(not missing, f'{m.filename}: missing required fields {sorted(missing)}')
        with z.open(m) as f:
            reader = pd.read_csv(f, usecols=list(mapping.values()), dtype=str,
                                 keep_default_na=False, encoding='utf-8-sig',
                                 chunksize=chunk_size, on_bad_lines='error')
            for chunk in reader:
                count += len(chunk)
                chunk = chunk.rename(columns={v: u for u, v in mapping.items()})
                if ids is not None:
                    chunk = chunk[chunk.dispute.isin(ids)].copy()
                if chunk.empty:
                    continue
                for c in SHARED:
                    chunk[c] = category(chunk[c])
                if k == 'offers':
                    chunk['region'] = category(chunk.region)
                    chunk['state'] = msa_state(chunk.region)
                    pickup = category(chunk.pickup)
                    # N/A is the documented non-air designation; unknown pickup is
                    # not assumed to imply non-air service.
                    raw_pickup = chunk.pickup.astype('string').str.strip().str.upper()
                    air = pickup.isin(['U', 'R', 'B']) | raw_pickup.isin(['N/R', 'NR'])
                    # Ambulance service codes are not sufficient to infer air service.
                    chunk['segment'] = np.select([raw_pickup.eq('N/A').to_numpy(dtype=bool), air.to_numpy(dtype=bool)],
                                                 ['EMERGENCY', 'AIR'], default='__MISSING__')
                    for c in MONEY:
                        chunk[c] = numbers(chunk[c], audit=audit.setdefault(c, {}))
                    chunk = chunk.drop(columns='pickup')
                else:
                    chunk['state'] = category(chunk.state)
                    chunk['state'] = chunk.state.where(chunk.state.isin(STATES), '__MISSING__')
                    chunk['segment'] = k.upper()
                    for c in RATIOS:
                        chunk[c] = numbers(chunk[c], ratio=True, audit=audit.setdefault(c, {}))
                    for c in ['line_winner', 'dispute_winner', 'default_status']:
                        chunk[c] = category(chunk[c])
                # Bundled component lines carry no separate payment determination.
                chunk = chunk[chunk.item_type.ne(COMPONENT)].copy()
                for c in CATS + (['region'] if k == 'offers' else ['line_winner', 'dispute_winner', 'default_status']):
                    chunk[c] = chunk[c].astype('category')
                parts.append(chunk)
        if expected is not None:
            require(count == expected[0], f'{m.filename}: source row count differs from the frozen project')
        info = {'archive': path.name, 'member': m.filename, 'crc32': f'{m.CRC:08x}',
                'source_rows': count, 'member_bytes': m.file_size,
                'numeric_audit_before_component_exclusion': audit}
    require(bool(parts), f'No decision-bearing records from {path.name}: {k}')
    # Unify categorical dictionaries before concatenation, avoiding object-heavy frames.
    categorical = [c for c in parts[0] if isinstance(parts[0][c].dtype, pd.CategoricalDtype)]
    for c in categorical:
        vocab = pd.Index([])
        for part in parts:
            vocab = vocab.union(part[c].cat.categories, sort=False)
        for part in parts:
            part[c] = part[c].cat.set_categories(vocab)
    result = pd.concat(parts, ignore_index=True)
    del parts
    info['retained_rows'] = len(result)
    print(f'Q{quarter} {k}: {count:,} source rows, {len(result):,} decision-bearing retained', flush=True)
    return result, info


def safe_divide(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    result = np.full(len(a), np.nan)
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b > 0)
    np.divide(a, b, out=result, where=valid)
    result[~np.isfinite(result)] = np.nan
    return result


def safe_product(a, b):
    with np.errstate(over='ignore', invalid='ignore'):
        v = np.asarray(a, dtype=float) * np.asarray(b, dtype=float)
    v[~np.isfinite(v) | (v < 0)] = np.nan
    return v


def coalesce(a, b):
    return np.where(np.isfinite(a), a, b)


def pseudo_ratios(frame, min_support):
    """Recreate ratio-type measurements on anonymous rows for monetary validation.

    These within-quarter reference medians are measurement proxies, not training
    benchmarks or a claim that the CMS denominator is exactly reproduced.
    """
    out = frame.copy(deep=False)
    keys = ['code_type', 'code', 'region']
    usable = out.region.ne('__MISSING__') & out.code.ne('__MISSING__') & out.code_type.ne('__MISSING__')
    base = out.loc[usable, keys + ['qpa', 'provider', 'insurer']]
    agg = base.groupby(keys, observed=True, sort=False)[['qpa', 'provider', 'insurer']].agg(['median', 'count'])
    index = pd.MultiIndex.from_frame(out[keys])
    ref = agg.reindex(index)
    for target, ratio in [('qpa', 'q_rel'), ('provider', 'p_rel'), ('insurer', 'i_rel')]:
        median = ref[(target, 'median')].to_numpy(dtype=float)
        n = ref[(target, 'count')].to_numpy(dtype=float)
        median[~(n >= min_support)] = np.nan
        out[ratio] = safe_divide(out[target], median)
    out['p_q'] = safe_divide(out.provider, out.qpa)
    out['i_q'] = safe_divide(out.insurer, out.qpa)
    return out.drop(columns='region')


def split_development(frame):
    """Keep identical observed feature/amount patterns in one Q3 partition."""
    key = frame[CATS + AMOUNTS + list(RATIOS)]
    hashed = pd.util.hash_pandas_object(key, index=False).to_numpy(dtype=np.uint64)
    return (hashed % 5) != 0


def reference_fit(frame, min_support):
    base = frame[CATS + AMOUNTS].copy()
    base['initial_q'] = safe_divide(base.initial, base.qpa)
    base['costshare_q'] = safe_divide(base.costshare, base.qpa)
    cols = AMOUNTS + ['initial_q', 'costshare_q']
    tables = []
    for keys in LEVELS:
        mask = np.ones(len(base), dtype=bool)
        for k in keys:
            mask &= base[k].ne('__MISSING__').to_numpy()
        grouped = base.loc[mask, keys + cols].groupby(keys, observed=True, sort=False)[cols].agg(['median', 'count'])
        # A zero median is valid for direct absolute amounts and initial/costshare;
        # it is not a valid divisor for reconstructing a published relative ratio.
        med = pd.DataFrame(index=grouped.index)
        for c in cols:
            med[c] = grouped[(c, 'median')].where(grouped[(c, 'count')] >= min_support)
        tables.append(med)
    return tables


def reference_apply(frame, tables):
    n = len(frame)
    cols = AMOUNTS + ['initial_q', 'costshare_q']
    result = {c: np.full(n, np.nan) for c in cols}
    level = {c: np.full(n, -1, dtype=np.int8) for c in cols}
    for j, (keys, table) in enumerate(zip(LEVELS, tables)):
        key = pd.MultiIndex.from_frame(frame[keys])
        aligned = table.reindex(key)
        for c in cols:
            values = aligned[c].to_numpy(dtype=float)
            use = ~np.isfinite(result[c]) & np.isfinite(values)
            result[c][use] = values[use]
            level[c][use] = j
    return result, level


def median_candidates(*values):
    a = np.stack(values, axis=1)
    # Avoid warnings on rows without any monetary anchor.
    result = np.full(len(a), np.nan)
    good = np.isfinite(a).any(axis=1)
    result[good] = np.nanmedian(a[good], axis=1)
    return result


def reconstruct(frame, ref):
    """Combine independent ratio anchors without selecting anonymous records."""
    q_direct = safe_product(frame.q_rel, np.where(ref['qpa'] > 0, ref['qpa'], np.nan))
    p_direct = safe_product(frame.p_rel, np.where(ref['provider'] > 0, ref['provider'], np.nan))
    i_direct = safe_product(frame.i_rel, np.where(ref['insurer'] > 0, ref['insurer'], np.nan))
    # An offer relative to its own median and its ratio to QPA imply a QPA anchor.
    q_from_p = safe_divide(p_direct, frame.p_q)
    q_from_i = safe_divide(i_direct, frame.i_q)
    qpa = coalesce(median_candidates(q_direct, q_from_p, q_from_i), ref['qpa'])
    p_qpa = safe_product(frame.p_q, qpa)
    i_qpa = safe_product(frame.i_q, qpa)
    p = coalesce(median_candidates(p_direct, p_qpa), ref['provider'])
    i = coalesce(median_candidates(i_direct, i_qpa), ref['insurer'])
    return {'qpa': qpa, 'provider': p, 'insurer': i,
            'initial': coalesce(safe_product(qpa, ref['initial_q']), ref['initial']),
            'costshare': coalesce(safe_product(qpa, ref['costshare_q']), ref['costshare'])}


def vocabulary(frame):
    return {c: sorted(str(x) for x in frame[c].unique() if str(x) != '__MISSING__') for c in CATS}


def design(frame, refs, reconstructed, vocab):
    x = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    for c in CATS:
        # Native categorical splits; code -1 represents missing/unseen categories.
        x[c] = pd.Categorical(frame[c].astype('string'), categories=vocab[c]).codes.astype(np.int32)
    for c in RATIOS:
        x['ratio_' + c] = np.log1p(frame[c].to_numpy(dtype=float)).astype(np.float32)
    for c in AMOUNTS:
        x['reference_' + c] = np.log1p(refs[c]).astype(np.float32)
        x['reconstructed_' + c] = np.log1p(reconstructed[c]).astype(np.float32)
    return x


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    known = np.isfinite(y)
    valid = known & np.isfinite(p)
    a, b = y[valid], p[valid]
    n = int(valid.sum())
    if not n:
        return {'observed': int(known.sum()), 'evaluated': 0, 'coverage': 0.0}
    error = b - a
    total = float(a.sum())
    denominator = float(np.abs(a).sum())
    # Absolute observed exposure is the denominator for both ordinary monetary
    # estimates and signed transfers; opposing transfers cannot cancel it.
    wape = float(np.abs(error).sum() / denominator) if denominator > 0 else None
    bias = float(error.sum() / denominator) if denominator > 0 else None
    return {'observed': int(known.sum()), 'evaluated': n, 'coverage': n / int(known.sum()),
            'mae': float(np.abs(error).mean()), 'median_absolute_error': float(np.median(np.abs(error))),
            'rmse': float(np.sqrt(np.mean(error ** 2))), 'wape': wape,
            'relative_total_bias': bias, 'observed_total': total, 'observed_absolute_exposure': denominator, 'estimated_total': float(b.sum()),
            'error_quantiles_p10_p50_p90': np.quantile(error, [.1,.5,.9]).tolist(),
            'selection_score': (wape + abs(bias)) if wape is not None else None}


def candidates(frame, refs, reconstruction, models, vocab):
    x = design(frame, refs, reconstruction, vocab)
    result = {}
    for c in AMOUNTS:
        # Require historical support for the same service code and segment. Do not
        # extrapolate a monetary amount to an unrelated or unsupported service.
        # The common support mask ensures a fair comparison between methods.
        supported = np.isfinite(refs[c])
        model = models.get(c)
        pred = np.maximum(model.predict(x, num_iteration=model.best_iteration_), 0) if model is not None else np.full(len(frame), np.nan)
        result[c] = {
            'historical_median': np.where(supported, refs[c], np.nan),
            'ratio_reconstruction': np.where(supported, reconstruction[c], np.nan),
            'conditional_mean': np.where(supported, pred, np.nan),
        }
    return result


def fit_finance(q3, min_support, threads, trees, *, model_class=None):
    import lightgbm as lgb
    if model_class is None:
        model_class = lgb.LGBMRegressor
    train_mask = split_development(q3)
    require(train_mask.any() and (~train_mask).any(), 'Empty Q3 training or development split')
    fit = q3.loc[train_mask].reset_index(drop=True)
    dev = q3.loc[~train_mask].reset_index(drop=True)
    tables = reference_fit(fit, min_support)
    ref_fit, _ = reference_apply(fit, tables)
    ref_dev, _ = reference_apply(dev, tables)
    rec_fit = reconstruct(fit, ref_fit)
    rec_dev = reconstruct(dev, ref_dev)
    vocab = vocabulary(fit)
    xfit, xdev = design(fit, ref_fit, rec_fit, vocab), design(dev, ref_dev, rec_dev, vocab)
    models, chosen, reports = {}, {}, {}
    for target in AMOUNTS:
        yf, yd = fit[target].to_numpy(float), dev[target].to_numpy(float)
        m = np.isfinite(yf) & np.isfinite(ref_fit[target])
        d = np.isfinite(yd) & np.isfinite(ref_dev[target])
        require(m.sum() >= min_support and d.sum() > 0, f'Insufficient supported observations for {target}')
        # Tweedie regression targets a nonnegative conditional mean and retains
        # real zero payments. It accommodates right-skewed monetary outcomes.
        if np.any(yf[m] > 0):
            model = model_class(objective='tweedie', tweedie_variance_power=1.5,
                                n_estimators=trees, learning_rate=.05, num_leaves=63,
                                min_child_samples=100, reg_lambda=2.0, colsample_bytree=.9,
                                random_state=SEED, n_jobs=threads, verbosity=-1,
                                deterministic=True, force_col_wise=True)
            model.fit(xfit.loc[m], yf[m], categorical_feature=CATS,
                      eval_set=[(xdev.loc[d], yd[d])], eval_metric='l1',
                      callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
            models[target] = model
            predicted = np.maximum(model.predict(xdev, num_iteration=model.best_iteration_), 0)
        else:
            predicted = np.full(len(dev), np.nan)
        predicted[~np.isfinite(ref_dev[target])] = np.nan
        estimates = {'historical_median': ref_dev[target],
                     'ratio_reconstruction': rec_dev[target], 'conditional_mean': predicted}
        results = {name: metrics(yd, p) for name, p in estimates.items()}
        # Use the same service-supported observations; reject incomplete candidate
        # predictions rather than rewarding selective coverage.
        valid = [name for name in METHODS if results[name]['evaluated'] == int(d.sum()) and
                 results[name].get('selection_score') is not None]
        # All-zero development targets have no WAPE denominator; MAE is defined.
        if not valid:
            valid = [name for name in METHODS if results[name]['evaluated'] == int(d.sum())]
            require(valid, f'No complete candidate for {target}')
            pick = min(valid, key=lambda k: results[k]['mae'])
        else:
            pick = min(valid, key=lambda k: results[k]['selection_score'])
        chosen[target] = pick
        reports[target] = {'selected': pick, 'candidates': results,
                           'training_observations': int(m.sum()),
                           'best_iteration': int(models[target].best_iteration_) if target in models else None}
        print(f'{target}: {pick} selected on Q3 development; MAE ${results[pick]["mae"]:,.2f}', flush=True)
    return tables, vocab, models, chosen, reports, {'fit_rows': len(fit), 'development_rows': len(dev)}


def estimate(frame, tables, vocab, models, chosen, *, all_candidates=False):
    refs, levels = reference_apply(frame, tables)
    rec = reconstruct(frame, refs)
    options = candidates(frame, refs, rec, models, vocab)
    selected = {c: options[c][chosen[c]] for c in AMOUNTS}
    return selected, levels, options if all_candidates else None


def load_frozen(path):
    with np.load(path, allow_pickle=False) as z:
        cols = ['dispute', 'quarter', 'actual', 'default_status', 'selected_probability', 'incumbent_probability']
        f = pd.DataFrame({c: z['p__' + c] for c in cols})
    require(len(f) == 540177 and f.dispute.is_unique and f.quarter.eq('2025Q4').all(), 'Frozen cohort mismatch')
    require(f.actual.isin([0, 1]).all() and int(f.actual.sum()) == 453260, 'Frozen outcomes do not reconcile')
    for c in ['selected_probability', 'incumbent_probability']:
        require(np.isfinite(f[c]).all() and f[c].between(0, 1).all(), f'Invalid {c}')
    return f


def validate_identified(lines, frozen):
    require(lines.dispute.astype(str).str.strip().ne('').all(), 'Blank dispute identifier')
    # Identical projected duplicate DLI rows can be collapsed. Conflicting line
    # versions make the monetary total unresolvable, and are flagged by dispute.
    duplicate_count = int(lines.duplicated().sum())
    lines = lines.drop_duplicates().copy()
    bad = lines.dli.astype(str).str.strip().eq('') | lines.dli.duplicated(keep=False)
    conflicts = set(lines.loc[bad, 'dispute'])
    lines = lines[~lines.dispute.isin(conflicts)].copy()
    known = lines.line_winner.isin([PROVIDER, INSURER])
    unknown = set(lines.loc[~known, 'dispute'])
    lines = lines[~lines.dispute.isin(unknown)].copy()
    vote = lines.assign(v=lines.line_winner.eq(PROVIDER).astype(int)).groupby('dispute', sort=False).v.agg(['sum','count'])
    outcome = frozen.set_index('dispute').actual.reindex(vote.index)
    mismatch = vote.index[(vote['sum'] * 2 == vote['count']) | ((vote['sum'] * 2 > vote['count']).astype(int) != outcome)]
    mismatches = set(mismatch)
    lines = lines[~lines.dispute.isin(mismatches)].copy()
    flags = {'conflicting_dli_disputes': conflicts, 'nonbinary_line_disputes': unknown,
             'majority_mismatch_disputes': mismatches}
    return lines.reset_index(drop=True), flags, duplicate_count


def full_sum(grouped, col):
    sums = grouped[col].sum(min_count=1)
    return sums.where(grouped[col].count().eq(grouped.size()))


def aggregate_disputes(lines, frozen, estimated, levels, flags):
    """Aggregate only complete decision-bearing monetary estimates.

    Actual line winners are used solely for historical award evaluation. Both
    all-provider and all-insurer scenarios are calculated without outcome labels.
    """
    f = lines[['dispute', 'dli', 'initiator', 'line_winner']].copy()
    for c in AMOUNTS:
        f[c] = estimated[c]
        f[c + '_reference_level'] = levels[c]
    f['provider_ratio_reported'] = lines.p_rel.notna() | lines.p_q.notna()
    f['insurer_ratio_reported'] = lines.i_rel.notna() | lines.i_q.notna()
    f['line_provider_win'] = lines.line_winner.eq(PROVIDER)
    f['actual_selected_offer_estimate'] = np.where(f.line_provider_win, f.provider, f.insurer)
    f['selected_offer_ratio_reported'] = np.where(f.line_provider_win, f.provider_ratio_reported, f.insurer_ratio_reported)
    f['prior_payment_and_costshare'] = f.initial + f.costshare
    f['provider_transfer'] = f.provider - f.prior_payment_and_costshare
    f['insurer_transfer'] = f.insurer - f.prior_payment_and_costshare
    f['historical_transfer'] = f.actual_selected_offer_estimate - f.prior_payment_and_costshare
    for side in ['provider', 'insurer', 'historical']:
        f[side + '_gross_additional_payment'] = f[side + '_transfer'].clip(lower=0)
        f[side + '_gross_refund'] = (-f[side + '_transfer']).clip(lower=0)
    g = f.groupby('dispute', sort=False, observed=True)
    agg = pd.DataFrame(index=g.size().index)
    agg['decision_line_count'] = g.size()
    for c in AMOUNTS + ['provider_transfer', 'insurer_transfer', 'historical_transfer']:
        agg[c + '_estimate'] = full_sum(g, c)
    agg['historical_selected_offer_estimate'] = full_sum(g, 'actual_selected_offer_estimate')
    for side in ['provider','insurer','historical']:
        for suffix in ['_gross_additional_payment','_gross_refund']:
            c = side + suffix
            agg[c + '_estimate'] = full_sum(g, c)
    for c in AMOUNTS:
        agg[c + '_worst_reference_level'] = g[c + '_reference_level'].max()
    for c in ['provider_ratio_reported', 'insurer_ratio_reported', 'selected_offer_ratio_reported']:
        agg[c + '_lines'] = g[c].sum().astype(int)
    agg['provider_win_lines_evaluation_only'] = g.line_provider_win.sum().astype(int)
    first = g.initiator.first().astype(str)
    agg['initiator'] = first.where(g.initiator.nunique() == 1, '__MULTIPLE__')
    result = frozen.merge(agg.reset_index(), on='dispute', how='left', validate='one_to_one', sort=False)
    result['amount_status'] = np.where(result.decision_line_count.notna(), 'estimated', 'no_valid_decision_lines')
    for name, ids in flags.items():
        result.loc[result.dispute.isin(ids), 'amount_status'] = name
    result.loc[result.decision_line_count.notna() & result[['provider_transfer_estimate','insurer_transfer_estimate']].isna().any(axis=1), 'amount_status'] = 'incomplete_financial_support'
    for c in ['provider','insurer','historical']:
        # Positive balance is potential additional payment; negative is a refund.
        result[c + '_additional_payment_estimate'] = result[c + '_transfer_estimate'].clip(lower=0)
        result[c + '_refund_estimate'] = (-result[c + '_transfer_estimate']).clip(lower=0)
    # Majority-win probabilities are exactly aligned to an offer choice only for
    # a single decision-bearing line. Missing other-party offers are explicitly
    # counterfactual scenarios, not evidence that an offer was submitted.
    single = result.decision_line_count.eq(1)
    both = result.provider_ratio_reported_lines.eq(result.decision_line_count) & result.insurer_ratio_reported_lines.eq(result.decision_line_count)
    result['single_line_both_offer_evidence'] = single & both
    result['single_line_financially_supported'] = single & both & result[['provider_transfer_estimate','insurer_transfer_estimate']].notna().all(axis=1)
    result['single_line_counterfactual_expected_transfer'] = np.where(
        single, result.selected_probability * result.provider_transfer_estimate +
        (1-result.selected_probability) * result.insurer_transfer_estimate, np.nan)
    result['single_line_counterfactual_expected_positive_payment'] = np.where(
        single, result.selected_probability * result.provider_additional_payment_estimate +
        (1-result.selected_probability) * result.insurer_additional_payment_estimate, np.nan)
    # Conservative selection-ready expectation: both parties have numeric
    # evidence, both transfers are estimated, and majority outcome equals DLI outcome.
    result['single_line_supported_expected_positive_payment'] = result['single_line_counterfactual_expected_positive_payment'].where(result.single_line_financially_supported)
    result['single_line_supported_expected_transfer'] = result['single_line_counterfactual_expected_transfer'].where(result.single_line_financially_supported)
    return result


def ratio_diagnostics(frame):
    out = {}
    for c in RATIOS:
        a = frame[c].to_numpy(float)
        good = a[np.isfinite(a)]
        out[c] = {'numeric_share': len(good)/len(a), 'p10_p50_p90': np.quantile(good, [.1,.5,.9]).tolist() if len(good) else None}
    return out


def summarize_disputes(frame):
    result = {'disputes': len(frame), 'status_counts': {str(k):int(v) for k,v in frame.amount_status.value_counts().items()},
              'single_decision_line_count': int(frame.decision_line_count.eq(1).sum()),
              'single_line_both_offer_evidence': int(frame.single_line_both_offer_evidence.sum()),
              'single_line_financially_supported': int(frame.single_line_financially_supported.sum()),
              'multi_decision_line_count': int(frame.decision_line_count.gt(1).sum()),
              'financial_fields': {}}
    for c in [x for x in frame if x.endswith('_estimate')]:
        s = frame[c].dropna()
        result['financial_fields'][c] = {'available': len(s), 'coverage': len(s)/len(frame),
                                        'median': float(s.median()) if len(s) else None,
                                        'p10_p90': s.quantile([.1,.9]).tolist() if len(s) else None}
    result['by_initiator'] = []
    for initiator, group in frame.groupby('initiator', dropna=False, sort=True):
        result['by_initiator'].append({'initiator': str(initiator), 'disputes': len(group),
            'complete_both_scenarios': int(group.amount_status.eq('estimated').sum()),
            'single_line_financially_supported': int(group.single_line_financially_supported.sum())})
    return result


def amount_distribution(frame):
    result = {}
    for c in AMOUNTS:
        a = frame[c].to_numpy(float)
        a = a[np.isfinite(a)]
        result[c] = {'observed': len(a), 'coverage': len(a)/len(frame),
            'zero_count': int((a == 0).sum()), 'observed_total': float(a.sum()),
            'p10_p50_p90_p99': np.quantile(a, [.1,.5,.9,.99]).tolist() if len(a) else None,
            'max': float(a.max()) if len(a) else None}
    return result


def write_npz(frame, path):
    arrays = {}
    for c in frame:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            arrays[c] = s.to_numpy()
        else:
            arrays[c] = s.fillna('__MISSING__').astype(str).to_numpy(dtype=str)
        require(arrays[c].dtype.kind != 'O', f'Object array not allowed: {c}')
    np.savez_compressed(path, **arrays)


def run(args):
    raw, out = args.raw, args.out
    frozen = load_frozen(args.predictions)
    q3, source3 = read_source(raw, 3, 'offers', ANONYMOUS, chunk_size=args.chunk_size)
    q3 = pseudo_ratios(q3, args.min_support)
    tables, vocab, models, chosen, development, split = fit_finance(q3, args.min_support, args.threads, args.trees)
    q3_ratios = ratio_diagnostics(q3)
    q3_amounts = amount_distribution(q3)
    del q3
    gc.collect()
    q4, source4 = read_source(raw, 4, 'offers', ANONYMOUS, chunk_size=args.chunk_size)
    q4 = pseudo_ratios(q4, args.min_support)
    selected, levels, options = estimate(q4, tables, vocab, models, chosen, all_candidates=True)
    validation = {c: {name: metrics(q4[c], p) for name, p in options[c].items()} for c in AMOUNTS}
    q4_ratios = ratio_diagnostics(q4)
    q4_amounts = amount_distribution(q4)
    validation_slices = {}
    for name, mask in {'air':q4.segment.eq('AIR').to_numpy(),
                       'non_air':q4.segment.eq('EMERGENCY').to_numpy(),
                       'single_state_msa':q4.state.ne('__MISSING__').to_numpy(),
                       'state_unavailable':q4.state.eq('__MISSING__').to_numpy()}.items():
        validation_slices[name] = {c:metrics(q4[c].to_numpy(float)[mask],selected[c][mask]) for c in AMOUNTS}
    # Examine signed transfer on rows with all of the relevant actual dollar
    # inputs. This is a validation of amount estimates, not collected cash.
    validation['provider_transfer'] = metrics(q4.provider-q4.initial-q4.costshare,
                                               selected['provider']-selected['initial']-selected['costshare'])
    validation['insurer_transfer'] = metrics(q4.insurer-q4.initial-q4.costshare,
                                              selected['insurer']-selected['initial']-selected['costshare'])
    del q4, selected, levels, options
    gc.collect()
    ids = set(frozen.dispute)
    parts, identified_sources = [], []
    for kind_name in ['air', 'emergency']:
        f, info = read_source(raw, 4, kind_name, IDENTIFIED, ids=ids, chunk_size=args.chunk_size)
        parts.append(f)
        identified_sources.append(info)
    # Different vocabularies are unified by converting to string for this join-free
    # concatenation, then compacting them again.
    for f in parts:
        for c in CATS + ['line_winner','dispute_winner','default_status']:
            f[c] = f[c].astype('string')
    lines = pd.concat(parts, ignore_index=True)
    del parts
    require(set(lines.dispute) <= ids, 'Unexpected identified dispute')
    lines, flags, duplicate_count = validate_identified(lines, frozen)
    require(len(lines) > 0, 'No valid identified lines')
    observed_ratios = ratio_diagnostics(lines)
    estimates, ref_levels, _ = estimate(lines, tables, vocab, models, chosen)
    output = aggregate_disputes(lines, frozen, estimates, ref_levels, flags)
    require(len(output) == len(frozen) and output.dispute.equals(frozen.dispute), 'Dispute alignment failure')
    report = {
        'version': VERSION, 'source': 'CMS Federal IDR 2025 public-use files',
        'source_url': 'https://www.cms.gov/nosurprises/policies-and-resources/reports',
        'sources': [source3, source4, *identified_sources],
        'prediction_sha256': sha256(args.predictions),
        'configuration': {'seed': SEED, 'min_support': args.min_support, 'threads': args.threads,
                          'max_trees': args.trees, 'reference_levels': LEVELS,
                          'development_objective': 'WAPE + absolute relative aggregate bias; MAE if zero target total',
                          'reference_fit': 'Q3 fit partition only'},
        'q3_split': split, 'selected_methods': chosen, 'q3_development': development,
        'q4_anonymous_validation': validation,
        'q4_selected_method_slices': validation_slices,
        'observed_anonymous_amount_distributions': {'q3':q3_amounts, 'q4':q4_amounts},
        'ratio_measurement_comparison': {'q3_anonymous_proxy': q3_ratios,
                                        'q4_anonymous_proxy': q4_ratios,
                                        'q4_identified_published': observed_ratios},
        'identified_line_audit': {'valid_lines': len(lines), 'exact_projected_duplicates_removed': duplicate_count,
                                  **{k:len(v) for k,v in flags.items()}},
        'dispute_estimation': summarize_disputes(output),
        'limitations': [
            'The Q4 anonymous validation evaluates known monetary observations using recomputed ratio proxies. CMS reference groups and suppression may differ; identified dispute-level monetary error cannot be measured from this release.',
            'State proxies are used only for single-state MSAs. Geographic-region distributions, anonymous row patterns and reporting-quarter revisions do not establish record identity or point-in-time availability.',
            'Q3 development partitions group identical projected anonymous records; dispute-level independence cannot be verified. Q4 monetary validation is not a prospective operational test.',
            'No outcomes, default decisions, prevailing awards or IDRE compensation are used in monetary estimation features. Observed line winners are used only to construct historical selected-offer estimates.',
            'Amounts with no historical same-service support are missing; incomplete dispute totals are not summed as complete totals.',
            'Missing offer ratios do not establish whether an offer was submitted. Estimated missing-side offers are counterfactual scenario amounts, not observed submissions.',
            'All-provider and all-insurer scenarios for multi-line disputes are not conditional expectations given a majority outcome. Single-line expected values use the frozen majority-win probability; no multi-line EV is asserted.',
            'Positive incremental payment and refund amounts are estimated from offers less initial payment and cost sharing; both netted dispute amounts and gross line-level balances are retained. These are not collected cash, company revenue or causal impact.',
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='financial_', dir=out) as td:
        temp = Path(td)
        if args.export_estimates:
            write_npz(output, temp/'amount_estimates.npz')
        (temp/'amount_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        for name in (['amount_estimates.npz'] if args.export_estimates else []) + ['amount_validation.json']:
            os.replace(temp/name, out/name)
    print('\nFinancial estimation complete.', flush=True)
    print(json.dumps({'selected_methods': chosen, 'dispute_status': report['dispute_estimation']['status_counts'],
                      'single_line_both_offer_evidence': report['dispute_estimation']['single_line_both_offer_evidence'],
                      'single_line_financially_supported': report['dispute_estimation']['single_line_financially_supported']}, indent=2), flush=True)
    print('Report:', out/'amount_validation.json', flush=True)
    if args.export_estimates:
        print('Dispute-level estimates:', out/'amount_estimates.npz', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-estimates',action='store_true',help='Write optional intermediate component estimates.')
    parser.add_argument('--raw', type=Path, default=Path('data/raw/cms_idr'))
    parser.add_argument('--predictions', type=Path, default=Path('outputs/idr/evaluation_dataset.npz'))
    parser.add_argument('--out', type=Path, default=Path('outputs/selection'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--trees', type=int, default=250)
    parser.add_argument('--min-support', type=int, default=30)
    parser.add_argument('--chunk-size', type=int, default=150000)
    a = parser.parse_args()
    require(a.threads >= 1 and a.trees >= 1 and a.min_support >= 10 and a.chunk_size >= 1, 'Invalid execution settings')
    run(a)


if __name__ == '__main__':
    main()
