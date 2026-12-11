"""Regression checks; these are not a rerun of the publication evaluation."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from solver import solve
from optimized_solver import solve_optimized


class BoxProblem:
    """Known-solution scaled linear/skew fixture independent of SciPy/OSQP."""
    exact_projection = True

    def __init__(self, n=10, rotation=10., condition=100., cubic=False, stateful=False):
        self.name = 'regression_box'
        self.n, self.rotation = n, rotation
        self.weights = np.geomspace(1., condition, n)
        self.cubic = cubic
        self.star = .2 * np.where(np.arange(n) % 2 == 0, 1., -1.) if cubic else np.zeros(n)
        self.exact_projection = not stateful
        self.actual_F, self.actual_P = 0, 0
        self.reset_counters()

    def F(self, x):
        self.calls += 1
        self.actual_F += 1
        z = x - self.star
        value = self.weights * z
        if self.cubic:
            value = value + .5 * z ** 3
        value[0::2] -= self.rotation * z[1::2]
        value[1::2] += self.rotation * z[0::2]
        return (2 + np.sin(6 * z[0])) * value

    def project(self, z):
        self.projections += 1
        self.actual_P += 1
        return np.clip(z, -1., 1.)

    def initial(self, seed):
        return np.random.default_rng(seed).uniform(-1., 1., self.n)

    def reset_counters(self):
        self.calls = self.projections = 0
        self.actual_F = self.actual_P = 0
        self.projection_seconds = self.max_primal = self.max_dual = self.max_complementarity = 0.

    def metrics(self, x):
        return dict(solution_error=float(np.linalg.norm(x - self.star)), relative_gap=0., balance_error=0., nonnegative_error=0.)


class OptimizedSolverRegression(unittest.TestCase):
    def compare(self, factory, method, seed=2026, settings=None):
        cfg = dict(max_iterations=80) | dict(settings or {})
        reference_problem, optimized_problem = factory(), factory()
        before, old_history, old_x = solve(reference_problem, method, seed, cfg)
        after, new_history, new_x = solve_optimized(optimized_problem, method, seed, cfg)
        self.assertEqual(before['termination'], after['termination'])
        self.assertEqual(before['iterations'], after['iterations'])
        np.testing.assert_array_equal(old_x, new_x)
        for field in ['residual', 'alpha', 'step', 'backtracks']:
            np.testing.assert_array_equal([row[field] for row in old_history], [row[field] for row in new_history])
        self.assertEqual(after['operator_calls'], optimized_problem.actual_F)
        self.assertEqual(after['projections'], optimized_problem.actual_P)
        self.assertEqual(before['operator_calls'] - after['operator_calls'], sum(
            after['reuse_counts'][key] for key in ['extrapolation_operator', 'monitoring_operator']))
        self.assertEqual(before['projections'] - after['projections'], after['reuse_counts']['prediction_projection'])
        return before, after

    def test_paired_dimensions_and_all_ablations(self):
        for n in [10, 100, 1000]:
            for seed in [2026, 2030]:
                for method in ['feedback', 'fixed_inertia', 'no_inertia', 'original_feedback', 'fixed_step_eg']:
                    with self.subTest(n=n, seed=seed, method=method):
                        self.compare(lambda: BoxProblem(n=n), method, seed)

    def test_shifted_nonlinear_and_rotation_controls(self):
        for rotation in [0., 10., 100.]:
            for method in ['feedback', 'fixed_inertia', 'no_inertia']:
                with self.subTest(rotation=rotation, method=method):
                    self.compare(lambda: BoxProblem(n=100, rotation=rotation, cubic=True), method)

    def test_converged_termination(self):
        before, after = self.compare(lambda: BoxProblem(n=10, condition=10., rotation=10.), 'feedback',
                                     settings=dict(max_iterations=2000))
        self.assertEqual(after['termination'], 'converged')

    def test_different_reference_step_does_not_reuse_wrong_projection(self):
        _, result = self.compare(BoxProblem, 'no_inertia', settings=dict(reference_step=.123))
        self.assertEqual(result['reuse_counts']['prediction_projection'], 0)

    def test_approximate_projections_are_never_reused(self):
        _, result = self.compare(lambda: BoxProblem(stateful=True), 'no_inertia')
        self.assertEqual(result['reuse_counts']['prediction_projection'], 0)

    def test_known_solution_stops_without_an_update(self):
        problem = BoxProblem()
        problem.initial = lambda seed: np.zeros(problem.n)
        result, history, _ = solve_optimized(problem, 'feedback', 1)
        self.assertEqual((result['termination'], result['iterations']), ('converged', 0))
        self.assertEqual((result['operator_calls'], result['projections']), (1, 1))
        self.assertEqual(len(history), 1)

    def test_failed_line_search_retains_attempt_counts(self):
        problem = BoxProblem()
        result, history, _ = solve_optimized(problem, 'feedback', 2026, dict(max_backtracks=0))
        self.assertEqual(result['termination'], 'line_search_failed')
        self.assertEqual((result['iterations'], result['operator_calls'], result['projections']), (0, 2, 1))
        self.assertEqual(history[-1]['step'], 1.)

    def test_disable_reuse_matches_reference_counts(self):
        before, _, old_x = solve(BoxProblem(), 'no_inertia', 2026, dict(max_iterations=10))
        after, _, new_x = solve_optimized(BoxProblem(), 'no_inertia', 2026, dict(max_iterations=10), reuse=False)
        np.testing.assert_array_equal(old_x, new_x)
        self.assertEqual(before['operator_calls'], after['operator_calls'])
        self.assertEqual(before['projections'], after['projections'])

    def test_saved_outputs_match_returned_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, history, x = solve_optimized(BoxProblem(), 'feedback', 2026, dict(max_iterations=5), Path(tmp))
            stored = json.loads((Path(tmp) / 'status.json').read_text(encoding='utf-8'))
            self.assertEqual(stored, result)
            np.testing.assert_array_equal(np.load(Path(tmp) / 'state.npz')['x'], x)
            self.assertTrue((Path(tmp) / 'history.csv').exists())

    def test_invalid_configuration(self):
        for settings in [dict(feedback_gain=0), dict(reference_step=0), dict(initial_step=-1), dict(rho=1), dict(exponent=1), dict(max_iterations=-1)]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                solve_optimized(BoxProblem(), 'feedback', 2026, settings)


DEPENDENCIES = all(importlib.util.find_spec(name) is not None for name in ['scipy', 'osqp', 'threadpoolctl'])


@unittest.skipUnless(DEPENDENCIES, 'SciPy, OSQP and threadpoolctl are required for original problem integration')
class OriginalProblemIntegration(unittest.TestCase):
    def test_actual_paper_problem_and_optimized_adapter(self):
        from problems import ScaledMonotone
        from optimized_problems import OptimizedScaledMonotone
        for n in [10, 100, 1000]:
            for method in ['feedback', 'fixed_inertia', 'no_inertia']:
                with self.subTest(n=n, method=method):
                    old, h_old, x_old = solve(ScaledMonotone(n=n, condition=100, rotation=10), method, 2026, dict(max_iterations=80))
                    new, h_new, x_new = solve_optimized(OptimizedScaledMonotone(n=n, condition=100, rotation=10), method, 2026, dict(max_iterations=80))
                    np.testing.assert_array_equal(x_old, x_new)
                    np.testing.assert_array_equal([r['residual'] for r in h_old], [r['residual'] for r in h_new])
                    self.assertEqual(old['iterations'], new['iterations'])

    def test_real_traffic_costs_monitoring_and_projection(self):
        from problems import Traffic
        from optimized_problems import OptimizedTraffic
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            frozen, optimized = Traffic(), OptimizedTraffic()
            x = frozen.initial(2026)
            np.testing.assert_array_equal(frozen.F(x), optimized.F(x))
            for scale in [0., .9, 1.1]:
                point = x * scale
                fx, monitored = optimized.monitor(point)
                direct = frozen.metrics(point)
                np.testing.assert_array_equal(fx, frozen.F(point))
                for metric in ['relative_gap', 'balance_error', 'nonnegative_error']:
                    self.assertEqual(monitored[metric], direct[metric])
            cfg = dict(max_iterations=3, reference_step=.0005, initial_step=.0005, tolerance=1e-5)
            for method in ['feedback', 'fixed_inertia', 'no_inertia']:
                old, h_old, x_old = solve(Traffic(), method, 2026, cfg)
                new, h_new, x_new = solve_optimized(OptimizedTraffic(), method, 2026, cfg)
                np.testing.assert_array_equal(x_old, x_new)
                np.testing.assert_array_equal([r['residual'] for r in h_old], [r['residual'] for r in h_new])
                self.assertEqual(new['reuse_counts']['prediction_projection'], 0)
                self.assertEqual(old['operator_calls'] - new['operator_calls'],
                                 new['reuse_counts']['monitoring_operator'] + new['reuse_counts']['extrapolation_operator'])
                self.assertLessEqual(max(new['max_primal'], new['max_dual'], new['max_complementarity']), 5e-8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
