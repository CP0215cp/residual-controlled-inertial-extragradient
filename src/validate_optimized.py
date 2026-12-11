"""Independently validate cached-solver states and actual evaluation counts."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs_optimized')
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output == (ROOT / 'outputs').resolve() or (ROOT / 'outputs').resolve() in output.parents:
        raise ValueError('Use the optimized output directory, not the publication records')
    from problems import ScaledMonotone, Traffic
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    environment = json.loads((output / 'environment_optimized.json').read_text(encoding='utf-8'))
    checks, pairs = [], {}
    statuses = sorted(output.glob('*/*/status.json'))
    if not statuses:
        raise SystemExit('No optimized status files found')
    design = environment['design']
    expected_count = (len(design['dimensions']) if design['suite'] == 'synthetic' else len(design['demands'])) * len(design['seeds']) * len(design['methods'])
    actual_keys = set()
    for path in statuses:
        status = json.loads(path.read_text(encoding='utf-8'))
        label = str(path.parent.relative_to(output))
        try:
            assert status['fingerprint'] == environment['fingerprint'], 'fingerprint'
            assert status['counter_schema'] == 'actual_executed_evaluations', 'counter schema'
            assert status['termination'] != 'failed', status.get('error', 'failed run')
            params = status['params']
            actual_keys.add((status['problem'], status['method'], status['seed']))
            key = (status['problem'], status['seed'])
            pairs.setdefault(key, set()).add(status['initial_sha256'])
            with (path.parent / 'history.csv').open(newline='', encoding='utf-8') as stream:
                history = list(csv.DictReader(stream))
            with np.load(path.parent / 'state.npz') as state:
                x = state['x'].copy()
            cfg, k = status['settings'], status['iterations']
            assert len(history) == k + 1, 'history length'
            assert [int(row['iteration']) for row in history] == list(range(k + 1)), 'iteration order'
            updates = [row for row in history if row.get('bound') not in (None, '')]
            trials = sum(int(row['backtracks']) + 1 for row in updates)
            saved = status['reuse_counts']
            traffic = status['suite'] == 'traffic'
            expected_calls = len(history) * (2 if traffic else 1) + len(updates) + trials - saved['extrapolation_operator'] - saved['monitoring_operator']
            expected_projections = len(history) + trials + k - saved['prediction_projection']
            assert status['operator_calls'] == expected_calls, 'actual operator count'
            assert status['projections'] == expected_projections, 'actual projection count'
            assert status['backtracks'] == sum(int(row['backtracks']) for row in updates), 'backtrack count'
            assert all(float(row['displacement']) <= float(row['bound']) * (1 + 1e-10) + 1e-14 for row in updates), 'displacement bound'
            if traffic:
                assert saved['prediction_projection'] == 0, 'numerical projection reused'
                problem = Traffic(params['multiplier'], projection_tol=1e-12)
            else:
                problem = ScaledMonotone(**params)
            expected_hash = hashlib.sha256(problem.initial(status['seed']).tobytes()).hexdigest()
            assert status['initial_sha256'] == expected_hash, 'initialization hash'
            fx = problem.F(x)
            projection = problem.project(x - cfg['reference_step'] * fx)
            residual = float(np.linalg.norm(x - projection)) / (cfg['reference_step'] * max(1., float(np.linalg.norm(x))))
            threshold = 2e-7 if traffic else 1e-12
            assert abs(residual - status['residual']) <= threshold, 'terminal residual'
            assert math.isclose(float(history[-1]['residual']), status['residual'], rel_tol=1e-12, abs_tol=1e-15), 'history residual'
            if status['termination'] == 'converged':
                assert status['residual'] <= cfg['tolerance'], 'residual tolerance'
                assert status['relative_gap'] <= cfg['gap_tolerance'], 'gap tolerance'
                assert max(status['balance_error'], status['nonnegative_error']) <= 1e-8, 'feasibility tolerance'
            if status['termination'] == 'iteration_cap':
                assert k == cfg['max_iterations'], 'iteration cap'
            checks.append(dict(run=label, passed=True, residual_recomputed=residual))
        except Exception as exc:
            checks.append(dict(run=label, passed=False, error=str(exc)))
    paired = all(len(hashes) == 1 for hashes in pairs.values())
    complete = len(statuses) == expected_count and len(actual_keys) == expected_count
    report = dict(passed=all(item['passed'] for item in checks) and paired and complete,
                  runs=len(checks), expected_runs=expected_count, complete_design=complete,
                  paired_initializations=paired, checks=checks,
                  result_scope='optimized implementation checks, not publication results')
    (output / 'validation_optimized.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'checks'}, indent=2))
    if not report['passed']:
        raise SystemExit('Optimized validation failed')


if __name__ == '__main__':
    main()
