"""Offline builder for the local dashboard and the GitHub Pages demo."""
import argparse
import base64
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ('data', 'components', 'plots', 'simulation', 'workforce',
           'recovery', 'validation', 'app')
SNAPSHOT = HERE / 'aggregate.json'


def pick(row, fields):
    return {key: row[key] for key in fields.split()}


def aggregate(d):
    """Keep aggregate statistics. The browser creates an unrelated demo queue."""
    ops = d['operations']
    pred = d['prediction']
    return {
        'schema': d['schema'],
        'public_demo': True,
        'capacity': [pick(r, 'scope capacity_percent policy pool_size selected_cases '
                          'provider_wins provider_losses potential_recovery_usd '
                          'expected_recovery_usd win_conditioned_recovery_estimate_usd')
                     for r in d['capacity']],
        'staffing_assumptions': pick(d['staffing_assumptions'],
                                    'minutes_per_dispute productive_hours_per_day working_days'),
        'operations': {
            'scenario': pick(ops['scenario'], 'scenario_day working_days analyst_count '
                             'minutes_per_case productive_minutes'),
            'daily': [pick(r, 'policy candidate_count assigned_cases amount_usd expected_usd '
                           'observed_wins observed_losses assigned_hours') for r in ops['daily']]
        },
        'prediction': pick(pred, 'metrics threshold calibration roc precision_recall_provider '
                           'precision_recall_insurer curve_note majority_accuracy subsets '
                           'importance importance_note'),
        'monetary': {'metrics': d['monetary']['metrics']},
        'statistical': {'intervals': d['statistical']['intervals'],
                        'trial_design': pick(d['statistical']['trial_design'], 'decision')}
    }


def encode(data):
    return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        temp.write_bytes(text.encode('utf-8'))
        temp.replace(path)


def validate(data, public):
    if data.get('schema') != 'stakeholder-dashboard-v1' or len(data['capacity']) != 600:
        raise ValueError('Expected a stakeholder-dashboard-v1 export with 600 policy rows')
    if public:
        if data.get('public_demo') is not True or aggregate(data) != data:
            raise ValueError('Expected the aggregate snapshot for Pages')
        def check(obj):
            if isinstance(obj, dict):
                forbidden = {'queue', 'workload', 'case', 'analyst', 'analyst_id',
                             'ranking', 'queue_position', 'provenance', 'probability'}
                if forbidden.intersection(obj):
                    raise ValueError('Unexpected case-level data in Pages snapshot')
                for item in obj.values():
                    check(item)
            elif isinstance(obj, list):
                for item in obj:
                    check(item)
        check(data)
    elif not data['operations'].get('queue') or data.get('public_demo'):
        raise ValueError('Local build needs the original reconciled export')


def build(root, public=False, refresh=False):
    local = root / 'outputs' / 'reporting'
    if refresh:
        original = json.loads((local / 'dashboard.json').read_text(encoding='utf-8'))
        validate(original, False)
        demo_data = aggregate(original)
        validate(demo_data, True)
        save(SNAPSHOT, encode(demo_data) + '\n')
    source = SNAPSHOT if public else local / 'dashboard.json'
    data = json.loads(source.read_text(encoding='utf-8'))
    validate(data, public)
    icon = (HERE / 'ui' / 'favicon.png').read_bytes()
    icon_url = 'favicon.png' if public else 'data:image/png;base64,' + base64.b64encode(icon).decode('ascii')
    html = (HERE / 'dashboard.html').read_text(encoding='utf-8')
    css = (HERE / 'ui' / 'style.css').read_text(encoding='utf-8')
    js = '\n'.join((HERE / 'ui' / (name + '.js')).read_text(encoding='utf-8')
                   for name in MODULES)
    payload = encode(data).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    for marker, content in [('/* DASHBOARD_CSS */', css), ('/* DASHBOARD_JS */', js),
                            ('{{FAVICON_URL}}', icon_url), ('<!-- DASHBOARD_DATA -->', payload)]:
        if html.count(marker) != 1:
            raise ValueError('Template marker missing or duplicated: ' + marker)
        html = html.replace(marker, content)
    destination = (root / 'docs' if public else local) / 'index.html'
    if public:
        destination.parent.mkdir(parents=True, exist_ok=True)
        (destination.parent / 'favicon.png').write_bytes(icon)
    save(destination, html)
    print('Pages demo:' if public else 'Local dashboard:', destination)
    print('Review aggregates before publishing.' if public else
          'Contains case-level data. Keep outputs/reporting/ private.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--public', action='store_true', help='Build docs from aggregate.json')
    parser.add_argument('--refresh', action='store_true', help='Update aggregates from the local export')
    args = parser.parse_args()
    if args.refresh and not args.public:
        parser.error('--refresh requires --public')
    try:
        build(args.root.resolve(), args.public, args.refresh)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Build stopped: {exc}\n')
