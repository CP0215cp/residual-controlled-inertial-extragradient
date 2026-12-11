"""Run the optimized implementation in a separate, restartable output folder."""
from pathlib import Path
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import sys
import time

import numpy as np

from optimized_solver import solve_optimized

ROOT = Path(__file__).resolve().parents[1]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['synthetic', 'traffic'], default='synthetic')
    parser.add_argument('--dimensions', type=int, nargs='+')
    parser.add_argument('--condition', type=float, default=100.)
    parser.add_argument('--rotation', type=float, default=10.)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--methods', nargs='+', default=['feedback', 'fixed_inertia', 'no_inertia'],
                        choices=['feedback', 'fixed_inertia', 'no_inertia', 'original_feedback', 'fixed_step_eg'])
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs_optimized')
    parser.add_argument('--max-iterations', type=int)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    from threadpoolctl import threadpool_limits
    from optimized_problems import OptimizedScaledMonotone, OptimizedTraffic
    threadpool_limits(1)
    output = args.output_dir.resolve()
    original_output = (ROOT / 'outputs').resolve()
    if output == original_output or original_output in output.parents:
        raise ValueError('Use a separate output folder; the submitted records are in outputs/')
    cfg = json.loads((ROOT / 'config/frozen.json').read_text(encoding='utf-8'))
    dimensions = args.dimensions or cfg['dimensions']
    if any(n <= 0 or n % 2 for n in dimensions):
        raise ValueError('Dimensions must be positive and even for the skew blocks')
    if not np.isfinite(args.condition) or args.condition < 1 or not np.isfinite(args.rotation) or args.rotation < 0:
        raise ValueError('Condition must be at least 1; rotation must be nonnegative')
    settings = cfg['common'] | cfg[args.suite]
    if args.max_iterations is not None:
        settings['max_iterations'] = args.max_iterations
    seeds = args.seeds or cfg['traffic_seeds' if args.suite == 'traffic' else 'seeds']
    code_files = ['solver.py', 'problems.py', 'legacy_traffic.py', 'optimized_solver.py',
                  'optimized_problems.py', 'run_optimized.py']
    code_hashes = {name: hashlib.sha256((ROOT / 'src' / name).read_bytes()).hexdigest() for name in code_files}
    input_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted((ROOT / 'data/raw').glob('SiouxFalls_*.txt'))}
    design = dict(suite=args.suite, dimensions=dimensions, condition=args.condition,
                  rotation=args.rotation, seeds=seeds, methods=args.methods,
                  demands=cfg['demands'], projection_tolerance=cfg['projection_tolerance'], settings=settings)
    fingerprint = hashlib.sha256(json.dumps(
        dict(design=design, code=code_hashes, inputs=input_hashes), sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    environment_path = output / 'environment_optimized.json'
    if environment_path.exists():
        previous = json.loads(environment_path.read_text(encoding='utf-8'))
        if previous.get('fingerprint') != fingerprint:
            raise RuntimeError('Existing optimized output has a different design or code; use a new --output-dir')
    packages = {}
    for name in ['numpy', 'scipy', 'osqp', 'threadpoolctl']:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    environment = dict(python=sys.version, platform=platform.platform(), packages=packages,
                       fingerprint=fingerprint, code_sha256=code_hashes, data_sha256=input_hashes,
                       design=design, results_origin='new_optimized_execution')
    environment_path.write_text(json.dumps(environment, indent=2), encoding='utf-8')
    parameters = ([dict(n=n, condition=args.condition, nonmonotone=True, rotation=args.rotation) for n in dimensions]
                  if args.suite == 'synthetic' else
                  [dict(multiplier=d, projection_tol=cfg['projection_tolerance']) for d in cfg['demands']])
    records = []
    for params in parameters:
        for seed in seeds:
            for method in args.methods:
                problem = OptimizedScaledMonotone(**params) if args.suite == 'synthetic' else OptimizedTraffic(**params)
                run_settings = dict(settings)
                if method == 'fixed_step_eg':
                    if args.suite != 'synthetic':
                        raise ValueError('The paper defines fixed-step EG only for the synthetic suite')
                    run_settings['initial_step'] = cfg['common']['eta'] / problem.lipschitz_bound()
                dest = output / args.suite / (problem.name + '__' + method + '__' + str(seed))
                status_path = dest / 'status.json'
                if status_path.exists():
                    record = json.loads(status_path.read_text(encoding='utf-8'))
                    if record.get('fingerprint') != fingerprint:
                        raise RuntimeError('Existing optimized run fingerprint mismatch: ' + str(dest))
                    records.append(record)
                    continue
                begun = time.time()
                initial_hash = hashlib.sha256(problem.initial(seed).tobytes()).hexdigest()
                try:
                    record, _, _ = solve_optimized(problem, method, seed, run_settings, dest)
                except Exception as exc:
                    dest.mkdir(parents=True, exist_ok=True)
                    record = dict(problem=problem.name, method=method, seed=seed,
                                  termination='failed', error=repr(exc), settings=run_settings)
                record.update(suite=args.suite, params=params, fingerprint=fingerprint,
                              initial_sha256=initial_hash, started_unix=begun,
                              results_origin='new_optimized_execution')
                status_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
                records.append(record)
                print(problem.name, method, seed, record['termination'], record.get('iterations'), flush=True)
    (output / 'manifest_optimized.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    if any(record['termination'] == 'failed' for record in records):
        raise SystemExit('One or more optimized runs failed; retained status files describe the errors')
    print('Saved optimized records to', output, flush=True)


if __name__ == '__main__':
    main()
