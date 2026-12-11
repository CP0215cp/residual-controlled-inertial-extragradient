"""Evaluation reuse for the frozen residual-feedback extragradient update.

No target improvement percentages enter this solver. The feedback, displacement
bound, norm line search and stopping criteria are inherited from the protocol.
The same reuse rules apply to every ablation, including fixed and zero inertia.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np

from solver import DEFAULTS, METHODS

IMPLEMENTATION = 'evaluation_reuse_v1'


def solve_optimized(problem, method, seed, settings=None, out=None, *, reuse=True):
    if method not in METHODS:
        raise ValueError(method)
    cfg = DEFAULTS | dict(settings or {})
    _validate_settings(cfg)
    x = problem.initial(seed)
    old = x.copy()
    problem.project(x)
    problem.reset_counters()
    history = []
    last_residual = None
    termination = 'iteration_cap'
    backtracks = 0
    hits = dict(extrapolation_operator=0, monitoring_operator=0, prediction_projection=0)
    step = cfg['initial_step']
    start = time.perf_counter()
    for k in range(cfg['max_iterations'] + 1):
        monitor = getattr(problem, 'monitor', None)
        if reuse and callable(monitor):
            fx, metrics = monitor(x)
            hits['monitoring_operator'] += getattr(problem, 'monitor_operator_savings', 0)
            projection = problem.project(x - cfg['reference_step'] * fx)
        else:
            fx = problem.F(x)
            projection = problem.project(x - cfg['reference_step'] * fx)
            metrics = problem.metrics(x)
        residual = float(np.linalg.norm(x - projection)) / (
            cfg['reference_step'] * max(1., float(np.linalg.norm(x))))
        row = dict(iteration=k, residual=residual,
                   elapsed=time.perf_counter() - start, alpha=0., step=step,
                   backtracks=0, calls=problem.calls, projections=problem.projections,
                   **metrics)
        history.append(row)
        if not np.isfinite(residual) or metrics['relative_gap'] < -1e-8:
            termination = 'invalid_metrics'
            break
        if (residual <= cfg['tolerance']
                and metrics['relative_gap'] <= cfg['gap_tolerance']
                and max(metrics['balance_error'], metrics['nonnegative_error']) <= 1e-8):
            termination = 'converged'
            break
        if k == cfg['max_iterations']:
            break
        ratio = residual / max(last_residual or residual, 1e-30)
        if method == 'feedback':
            gate = min(1., max(0., (1. - ratio) / cfg['feedback_gain'])) if last_residual is not None else 0.
        elif method == 'original_feedback':
            gate = max(0., 1. - ratio) if last_residual is not None else 0.
        else:
            gate = 1. if method == 'fixed_inertia' else 0.
        displacement = x - old
        norm_displacement = float(np.linalg.norm(displacement))
        allowance = cfg['perturbation'] / (k + 1) ** cfg['exponent']
        alpha = min(cfg['alpha_cap'] * gate, allowance / max(norm_displacement, 1e-30))
        if k == 0:
            alpha = 0.
        unchanged = alpha == 0. or norm_displacement == 0.
        if reuse and unchanged:
            w, fw = x, fx
            hits['extrapolation_operator'] += 1
        else:
            w = x + alpha * displacement
            fw = problem.F(w)
        if method != 'fixed_step_eg':
            step = cfg['initial_step']
        accepted = False
        for bt in range(cfg['max_backtracks'] + 1):
            if (reuse and unchanged and step == cfg['reference_step']
                    and getattr(problem, 'exact_projection', False)):
                y = projection
                hits['prediction_projection'] += 1
            else:
                y = problem.project(w - step * fw)
            fy = problem.F(y)
            if (method == 'fixed_step_eg'
                    or step * np.linalg.norm(fw - fy)
                    <= cfg['eta'] * np.linalg.norm(w - y) + 1e-14):
                accepted = True
                break
            # Do not shrink the reported step after the final attempted trial.
            if bt < cfg['max_backtracks']:
                step *= cfg['rho']
        backtracks += bt
        if not accepted:
            row.update(alpha=float(alpha), step=float(step), backtracks=bt,
                       displacement=float(np.linalg.norm(w - x)), bound=float(allowance))
            termination = 'line_search_failed'
            break
        new = problem.project(w - step * fy)
        row.update(alpha=float(alpha), step=float(step), backtracks=bt,
                   displacement=float(np.linalg.norm(w - x)), bound=float(allowance))
        old, x = x, new
        last_residual = residual
    result = dict(
        problem=problem.name, method=method, seed=seed, termination=termination,
        iterations=k, residual=residual, seconds=time.perf_counter() - start,
        operator_calls=problem.calls, projections=problem.projections,
        projection_seconds=problem.projection_seconds, backtracks=backtracks,
        max_primal=problem.max_primal, max_dual=problem.max_dual,
        max_complementarity=problem.max_complementarity, **metrics, settings=cfg,
        implementation=IMPLEMENTATION, reuse_enabled=bool(reuse),
        counter_schema='actual_executed_evaluations', reuse_counts=hits)
    if out is not None:
        dest = Path(out)
        dest.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(key for item in history for key in item))
        with (dest / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
        np.savez_compressed(dest / 'state.npz', x=x)
        (dest / 'status.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result, history, x


def _validate_settings(cfg):
    for name in ['reference_step', 'initial_step', 'feedback_gain']:
        if not np.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not 0 < cfg['rho'] < 1 or not 0 < cfg['eta'] < 1:
        raise ValueError('rho and eta must lie strictly between 0 and 1')
    if not np.isfinite(cfg['exponent']) or cfg['exponent'] <= 1:
        raise ValueError('exponent must exceed 1 for the summable displacement bound')
    for name in ['alpha_cap', 'perturbation', 'tolerance', 'gap_tolerance']:
        if not np.isfinite(cfg[name]) or cfg[name] < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    for name in ['max_iterations', 'max_backtracks']:
        if isinstance(cfg[name], bool) or not isinstance(cfg[name], (int, np.integer)) or cfg[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
