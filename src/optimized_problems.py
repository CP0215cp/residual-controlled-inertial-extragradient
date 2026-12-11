"""Problem adapters for safe reuse without changing the frozen implementation."""
from __future__ import annotations

import time
import numpy as np

from problems import ScaledMonotone, Traffic


class OptimizedScaledMonotone(ScaledMonotone):
    # np.clip is an exact, stateless projection for the generated box tests.
    exact_projection = True

    def F(self, x):
        self.calls += 1
        value = self.weights * x
        value[0::2] -= self.rotation * x[1::2]
        value[1::2] += self.rotation * x[0::2]
        return (2 + np.sin(6 * x[0]) if self.nonmonotone else 1.) * value


class OptimizedTraffic(Traffic):
    # Numerical QP projections are always executed and independently audited.
    exact_projection = False
    monitor_operator_savings = 1

    def __init__(self, multiplier=1., projection_tol=1e-11):
        super().__init__(multiplier, projection_tol)
        self._capacity = self.data.capacity
        self._free_time = self.data.free_time
        self._bpr_alpha = self.data.bpr_alpha
        self._power = self.data.power
        self._A = self.data.A
        self._AT = self._A.T
        self._balance_reduced = self.data.balance_reduced
        self._balance_scaled = self.data.balance.T / self.data.Q

    def _evaluate_cost(self, x):
        self.calls += 1
        origin_flows = np.asarray(x, dtype=np.float64).reshape(self.data.origins, self.data.link_count)
        flow = np.maximum(self.data.Q * origin_flows.sum(axis=0), 0.)
        travel_time = self._free_time * (
            1. + self._bpr_alpha * np.power(flow / self._capacity, self._power))
        operator = np.broadcast_to(
            (travel_time / self.data.T0)[None, :], origin_flows.shape).copy().ravel()
        return operator, travel_time

    def F(self, x):
        return self._evaluate_cost(x)[0]

    def monitor(self, x):
        operator, travel_time = self._evaluate_cost(x)
        origin_flows = np.asarray(x).reshape(self.data.origins, self.data.link_count)
        flow = self.data.Q * origin_flows.sum(axis=0)
        distances = self.data.shortest_distances(travel_time)
        best = float(np.sum(self.data.demand * distances))
        total = float(np.dot(flow, travel_time))
        gap = (total - best) / total if total > 0 else float('inf')
        balance = self.data.A_full @ origin_flows.T - self._balance_scaled
        return operator, dict(
            solution_error=float('nan'), relative_gap=float(gap),
            balance_error=float(np.max(np.abs(balance))),
            nonnegative_error=max(0., -float(origin_flows.min())))

    def project(self, z):
        start = time.perf_counter()
        self.projections += 1
        rows = z.reshape(self.data.origins, self.data.link_count)
        out = np.empty_like(rows)
        for origin, subproblem in enumerate(self.qp):
            subproblem.update(q=-rows[origin])
            result = subproblem.solve(raise_error=False)
            if result.info.status_val not in [1, 2]:
                raise RuntimeError(f'projection {result.info.status}')
            value = result.x
            equality_dual = result.y[:self.data.node_count - 1]
            bound_dual = result.y[self.data.node_count - 1:]
            primal = max(
                float(np.max(np.abs(self._A @ value - self._balance_reduced[origin]))),
                max(0., -float(value.min())))
            dual = max(
                float(np.max(np.abs(value - rows[origin] + self._AT @ equality_dual + bound_dual))),
                max(0., float(bound_dual.max())))
            complementarity = float(np.max(np.abs(value * bound_dual)))
            self.max_primal = max(self.max_primal, primal)
            self.max_dual = max(self.max_dual, dual)
            self.max_complementarity = max(self.max_complementarity, complementarity)
            if max(primal, dual, complementarity) > max(5e-8, 100 * self.tol):
                raise RuntimeError(f'projection KKT {primal, dual, complementarity}')
            out[origin] = value
        self.projection_seconds += time.perf_counter() - start
        return out.ravel()
