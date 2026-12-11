from __future__ import annotations

from dataclasses import dataclass, asdict
from heapq import heappop, heappush
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import time

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CONFIG_PATH = ROOT / "config" / "experiment.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SiouxFalls:
    link_rows: list[tuple[int, int, float, float, float, float, float]]
    demand: np.ndarray
    coords: dict[int, tuple[float, float]]
    node_count: int
    link_count: int
    zone_count: int
    A_full: np.ndarray
    A: np.ndarray
    Q: float
    T0: float
    origins: int

    @classmethod
    def load(cls) -> "SiouxFalls":
        net_path = RAW / "SiouxFalls_net.txt"
        trips_path = RAW / "SiouxFalls_trips.txt"
        node_path = RAW / "SiouxFalls_node.txt"
        meta, rows = {}, []
        for line in net_path.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"\s*<([^>]+)>\s*(.*?)\s*$", line)
            if m and m.group(1) != "END OF METADATA":
                meta[m.group(1)] = m.group(2)
                continue
            s = line.strip().rstrip(";")
            if not s or s.startswith("~") or s.startswith("<"):
                continue
            parts = s.split()
            if len(parts) >= 7:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])))
        node_count = int(meta["NUMBER OF NODES"])
        link_count = int(meta["NUMBER OF LINKS"])
        zones = int(meta["NUMBER OF ZONES"])
        A_full = np.zeros((node_count, link_count), dtype=np.float64)
        for k, row in enumerate(rows):
            u, v = row[:2]
            A_full[u - 1, k] = 1.0
            A_full[v - 1, k] = -1.0

        demand = np.zeros((zones, zones), dtype=np.float64)
        origin = None
        for line in trips_path.read_text(encoding="utf-8-sig").splitlines():
            m = re.search(r"Origin\s+(\d+)", line, re.I)
            if m:
                origin = int(m.group(1)) - 1
                continue
            if origin is None:
                continue
            for dest, value in re.findall(r"(\d+)\s*:\s*([0-9.eE+-]+)", line):
                demand[origin, int(dest) - 1] = float(value)

        coords = {}
        for line in node_path.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip().rstrip(";")
            parts = s.split()
            if len(parts) >= 3 and parts[0].isdigit():
                coords[int(parts[0])] = (float(parts[1]), float(parts[2]))

        if node_count != 24 or zones != 24 or link_count != 76 or len(rows) != 76:
            raise ValueError("Sioux Falls network dimensions do not match 24 nodes, 24 zones and 76 links.")
        if demand.shape != (24, 24) or np.count_nonzero(demand) != 528 or not np.isclose(demand.sum(), 360600.0):
            raise ValueError("Sioux Falls OD demand matrix failed its published checks.")
        if set(coords) != set(range(1, 25)):
            raise ValueError("Node coordinate coverage failed.")
        if not np.all(np.isfinite(demand)) or np.any(demand < 0):
            raise ValueError("Demand contains invalid values.")
        if np.linalg.matrix_rank(A_full) != node_count - 1:
            raise ValueError("Incidence matrix rank check failed.")
        Q = float(demand.sum())
        free_times = np.array([r[4] for r in rows], dtype=np.float64)
        return cls(rows, demand, coords, node_count, link_count, zones, A_full, A_full[:-1].copy(), Q, float(free_times.mean()), zones)

    @property
    def balance(self) -> np.ndarray:
        b = np.zeros((self.origins, self.node_count), dtype=np.float64)
        for r in range(self.origins):
            b[r, r] = self.demand[r].sum()
            b[r, :] -= self.demand[r, :]
        return b

    @property
    def balance_reduced(self) -> np.ndarray:
        return self.balance[:, :-1] / self.Q

    @property
    def capacity(self) -> np.ndarray:
        return np.array([r[2] for r in self.link_rows], dtype=np.float64)

    @property
    def free_time(self) -> np.ndarray:
        return np.array([r[4] for r in self.link_rows], dtype=np.float64)

    @property
    def power(self) -> np.ndarray:
        return np.array([r[6] for r in self.link_rows], dtype=np.float64)

    @property
    def bpr_alpha(self) -> np.ndarray:
        return np.array([r[5] for r in self.link_rows], dtype=np.float64)

    def cost(self, x: np.ndarray, extended: bool = False) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.asarray(x, dtype=np.float64).reshape(self.origins, self.link_count)
        flow = self.Q * x2.sum(axis=0)
        if extended:
            flow = np.maximum(flow, 0.0)
        ratio = flow / self.capacity
        t = self.free_time * (1.0 + self.bpr_alpha * np.power(ratio, self.power))
        F = np.broadcast_to((t / self.T0)[None, :], (self.origins, self.link_count)).copy()
        return F.reshape(-1), t

    def feasible_errors(self, x: np.ndarray) -> tuple[float, float]:
        x2 = np.asarray(x).reshape(self.origins, self.link_count)
        balance = self.A_full @ x2.T - self.balance.T / self.Q
        return float(np.max(np.abs(balance))), float(max(0.0, -float(x2.min())))

    def shortest_path_flow(self, costs: np.ndarray) -> np.ndarray:
        """Demand loading with deterministic node-lexicographic tie breaking."""
        c = np.asarray(costs, dtype=np.float64)
        adjacency: list[list[tuple[int, int, float]]] = [[] for _ in range(self.node_count)]
        for e, row in enumerate(self.link_rows):
            u, v = row[0] - 1, row[1] - 1
            adjacency[u].append((v, e, float(c[e])))
        for neighbors in adjacency:
            neighbors.sort(key=lambda z: (z[0], z[1]))
        out = np.zeros((self.origins, self.link_count), dtype=np.float64)
        for r in range(self.origins):
            dist = [math.inf] * self.node_count
            paths: list[tuple[int, ...] | None] = [None] * self.node_count
            pred_arc = [-1] * self.node_count
            dist[r], paths[r] = 0.0, (r,)
            heap = [(0.0, (r,), r)]
            while heap:
                d, path, u = heappop(heap)
                if d > dist[u] + 1e-12 or path != paths[u]:
                    continue
                for v, e, weight in adjacency[u]:
                    nd, npth = d + weight, path + (v,)
                    if nd < dist[v] - 1e-12 or (abs(nd - dist[v]) <= 1e-12 and (paths[v] is None or npth < paths[v])):
                        dist[v], paths[v], pred_arc[v] = nd, npth, e
                        heappush(heap, (nd, npth, v))
            for s in range(self.origins):
                q = float(self.demand[r, s])
                if s == r or q == 0.0:
                    continue
                if pred_arc[s] < 0:
                    raise ValueError(f"Unreachable positive demand {r + 1}->{s + 1}")
                node = s
                while node != r:
                    e = pred_arc[node]
                    out[r, e] += q
                    node = self.link_rows[e][0] - 1
        return out

    def shortest_distances(self, costs: np.ndarray) -> np.ndarray:
        rr, cc, ww = [], [], []
        for e, row in enumerate(self.link_rows):
            rr.append(row[0] - 1); cc.append(row[1] - 1); ww.append(float(costs[e]))
        graph = csr_matrix((np.asarray(ww), (rr, cc)), shape=(self.node_count, self.node_count))
        return dijkstra(graph, directed=True, return_predecessors=False)

    def relative_gap(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
        x2 = np.asarray(x).reshape(self.origins, self.link_count)
        v = self.Q * x2.sum(axis=0)
        _, t = self.cost(x, extended=True)
        dist = self.shortest_distances(t)
        best = float(np.sum(self.demand * dist))
        total = float(np.dot(v, t))
        gap = (total - best) / total if total > 0 else math.inf
        return float(gap), v, t, best

    def potential(self, v: np.ndarray) -> float:
        v = np.asarray(v, dtype=np.float64)
        c = self.capacity
        return float(np.sum(self.free_time * (v + self.bpr_alpha * np.power(v, self.power + 1) / ((self.power + 1) * np.power(c, self.power)))))

    def potential_derivative(self, v: np.ndarray, d: np.ndarray, step: float) -> float:
        z = np.maximum(v + step * d, 0.0)
        t = self.free_time * (1.0 + self.bpr_alpha * np.power(z / self.capacity, self.power))
        return float(np.dot(t, d))


class Projector:
    """Euclidean projection onto per-origin nonnegative network-flow polytopes."""
    def __init__(self, data: SiouxFalls, tol: float | None = None):
        self.data = data
        self.tol = float(tol if tol is not None else CONFIG["projection_tolerance"])
        self.lam = np.zeros((data.origins, data.node_count - 1), dtype=np.float64)
        self.calls = 0
        self.subproblems = 0
        self.newton_steps = 0
        self.last_kkt = 0.0
        self.last_u = data.shortest_path_flow(data.free_time) / data.Q

    def reset(self) -> None:
        self.lam.fill(0.0)
        self.calls = self.subproblems = self.newton_steps = 0
        self.last_kkt = 0.0
        self.last_u = self.data.shortest_path_flow(self.data.free_time) / self.data.Q

    def _one(self, z: np.ndarray, b: np.ndarray, origin: int) -> np.ndarray:
        A = self.data.A
        # SLSQP solves the strictly convex quadratic projection with network
        # balance equalities and nonnegative arc bounds. Warm starts are kept
        # per origin because consecutive extragradient points are close.
        from scipy.optimize import minimize, LinearConstraint, Bounds
        x0 = np.asarray(self.last_u[origin], dtype=np.float64).copy()
        if not np.all(np.isfinite(x0)) or np.min(x0) < -self.tol or np.linalg.norm(A @ x0-b, ord=np.inf) > 1e-8:
            x0 = np.maximum(z, 0.0)
        result = minimize(lambda u: (0.5 * float(np.dot(u-z, u-z)), u-z),
                          x0, jac=True, method="SLSQP",
                          bounds=Bounds(np.zeros_like(z), np.full_like(z, np.inf)),
                          constraints=[LinearConstraint(A, b, b)],
                          options={"ftol": 1e-9, "maxiter": 300})
        feasibility = np.linalg.norm(A @ result.x - b, ord=np.inf)
        nonnegative = float(max(0.0, -np.min(result.x)))
        if (not np.all(np.isfinite(result.x)) or
                feasibility > max(1e-9, 100*self.tol) or
                nonnegative > max(1e-9, 100*self.tol)):
            raise RuntimeError(f"projection failed for origin {origin+1}: {result.message}; residual={np.linalg.norm(A @ result.x-b, ord=np.inf):.3e}")
        self.last_u[origin] = result.x
        self.newton_steps += int(getattr(result, "nit", 0))
        self.last_kkt = max(self.last_kkt, float(feasibility), nonnegative)
        return result.x

    def project(self, z: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.subproblems += self.data.origins
        z2 = np.asarray(z, dtype=np.float64).reshape(self.data.origins, self.data.link_count)
        out = np.empty_like(z2)
        for r in range(self.data.origins):
            out[r] = self._one(z2[r], self.data.balance_reduced[r], r)
        err = self.data.feasible_errors(out)
        if not np.all(np.isfinite(out)) or err[0] > 1e-9 or err[1] > 1e-9:
            raise RuntimeError(f"projected point failed feasibility checks: balance={err[0]:.3e}, nonnegative={err[1]:.3e}")
        return out.reshape(-1)


def initial_point(data: SiouxFalls) -> np.ndarray:
    paths = data.shortest_path_flow(data.free_time)
    x = (paths / data.Q).reshape(-1)
    err = data.feasible_errors(x)
    if err[0] > 1e-12 or err[1] > 1e-12:
        raise RuntimeError(f"shortest-path initialization is infeasible: {err}")
    return x


def natural_residual(data: SiouxFalls, projector: Projector, x: np.ndarray) -> tuple[float, float]:
    F, _ = data.cost(x)
    p = projector.project(x - CONFIG["reference_step"] * F)
    residual = float(np.linalg.norm(x-p))
    normalized = residual / max(1.0, float(np.linalg.norm(x)))
    return residual, normalized


def warm_start(data: SiouxFalls) -> None:
    projector = Projector(data)
    x = initial_point(data)
    F, _ = data.cost(x)
    projector.project(x - F)
    projector.project(x - 0.5 * F)
    # Deliberately discard all solver and warm-start state before the timed run.
    projector.reset()


def solve_vi(data: SiouxFalls, group: str, run_id: int, output_dir: Path,
             max_iterations: int | None = None) -> dict:
    max_iterations = int(max_iterations or CONFIG["max_iterations"])
    projector = Projector(data)
    x = initial_point(data)
    x_prev = x.copy()
    logs: list[dict] = []
    t0 = time.perf_counter()
    operator_calls = 0
    shortest_source_searches = 0
    backtrack_total = 0
    residual_seconds = gap_seconds = projection_seconds = operator_seconds = 0.0
    termination, reason = "max_iterations", "iteration_limit"
    previous_residual: float | None = None
    residual = normalized_residual = math.inf
    gap = math.inf
    alpha = 0.0
    initial_norm = max(1.0, float(np.linalg.norm(x)))

    for n in range(max_iterations + 1):
        tmark = time.perf_counter()
        before = projector.calls
        residual, normalized_residual = natural_residual(data, projector, x)
        residual_seconds += time.perf_counter() - tmark
        operator_calls += 1
        residual_proj_calls = projector.calls - before
        tmark = time.perf_counter()
        gap, total_flow, total_cost, shortest_cost = data.relative_gap(x)
        shortest_source_searches += data.origins
        gap_seconds += time.perf_counter() - tmark
        bal_err, neg_err = data.feasible_errors(x)
        if not np.isfinite(residual + gap) or gap < -1e-10:
            termination, reason = "failed", "nonfinite_or_negative_gap"
            break
        row = {"group": group, "run_id": run_id, "iteration": n,
               "natural_residual": residual, "normalized_natural_residual": normalized_residual,
               "relative_gap": gap, "balance_error": bal_err, "nonnegativity_violation": neg_err,
               "inertia": alpha, "extrapolation_norm": float(np.linalg.norm(x-x_prev)),
               "perturbation_bound": CONFIG["perturbation_initial"]/(n+1)**CONFIG["perturbation_exponent"],
               "accepted_step": math.nan, "backtracks": 0, "operator_calls": operator_calls,
               "full_projections": projector.calls, "projection_subproblems": projector.subproblems,
               "projection_kkt_residual": projector.last_kkt,
               "shortest_path_source_searches": shortest_source_searches,
               "residual_projection_calls": residual_proj_calls,
               "elapsed_seconds": time.perf_counter()-t0}
        logs.append(row)
        if (normalized_residual <= CONFIG["natural_residual_tolerance"] and
            gap <= CONFIG["relative_gap_tolerance"] and
            bal_err <= CONFIG["balance_tolerance"] and neg_err <= CONFIG["nonnegativity_tolerance"]):
            termination, reason = "converged", "joint_stopping_criteria"
            break
        if n == max_iterations:
            break

        delta = CONFIG["delta"]
        if group == "no_inertia" or n == 0 or previous_residual is None:
            g = 0.0 if group != "feedback_off" else 1.0
        elif group == "feedback_off":
            g = 1.0
        elif residual >= previous_residual:
            g = 0.0
        else:
            g = max(0.0, 1.0 - residual/(previous_residual+delta))
        d = x - x_prev
        eps = CONFIG["perturbation_initial"]/(n+1)**CONFIG["perturbation_exponent"]
        cap = CONFIG["inertia_cap"] if group != "no_inertia" else 0.0
        alpha = min(cap*g, eps/max(float(np.linalg.norm(d)), delta))
        w = x + alpha*d
        if np.linalg.norm(w-x) > eps*(1+1e-12):
            raise RuntimeError("inertial perturbation exceeded the prescribed summable bound")
        logs[-1]["inertia"] = alpha
        logs[-1]["extrapolation_norm"] = float(np.linalg.norm(w-x))

        Fw, _ = data.cost(w, extended=True)
        operator_calls += 1
        lam = CONFIG["initial_search_step"]
        accepted = False
        line_search_t0 = time.perf_counter()
        for m in range(CONFIG["max_backtracks"] + 1):
            tmark = time.perf_counter()
            before = projector.calls
            y = projector.project(w - lam * Fw)
            projection_seconds += time.perf_counter() - tmark
            tmark = time.perf_counter()
            Fy, _ = data.cost(y)
            operator_calls += 1
            operator_seconds += time.perf_counter() - tmark
            if lam * float(np.linalg.norm(Fw-Fy)) <= CONFIG["acceptance_coefficient"] * float(np.linalg.norm(w-y)) + 1e-14:
                accepted = True
                break
            lam *= CONFIG["backtracking_ratio"]
        backtrack_total += m
        if not accepted:
            termination, reason = "failed", "backtracking_limit"
            break
        tmark = time.perf_counter()
        x_new = projector.project(w - lam * Fy)
        projection_seconds += time.perf_counter() - tmark
        x_prev, x = x, x_new
        logs[-1]["accepted_step"] = lam
        logs[-1]["backtracks"] = m
        logs[-1]["elapsed_seconds"] = time.perf_counter()-t0
        previous_residual = residual

    elapsed_before_export = time.perf_counter() - t0
    final_gap = gap
    final_res, final_R = residual, normalized_residual
    _, link_cost = data.cost(x, extended=True)
    link_flow = data.Q*np.asarray(x).reshape(data.origins,data.link_count).sum(axis=0)
    final_balance, final_neg = data.feasible_errors(x)
    timing = {"total_seconds": elapsed_before_export, "natural_residual_seconds": residual_seconds,
              "equilibrium_gap_seconds": gap_seconds, "projection_seconds": projection_seconds,
              "operator_seconds": operator_seconds, "other_seconds": max(0.0, elapsed_before_export-residual_seconds-gap_seconds-projection_seconds-operator_seconds)}
    status = {"group": group, "run_id": run_id, "termination": termination, "reason": reason,
              "iterations": len(logs)-1, "natural_residual": final_res,
              "normalized_natural_residual": final_R, "relative_gap": final_gap,
              "balance_error": final_balance, "nonnegativity_violation": final_neg,
              "projection_kkt_residual": projector.last_kkt,
              "operator_calls": operator_calls, "full_projections": projector.calls,
              "projection_subproblems": projector.subproblems,
              "shortest_path_source_searches": shortest_source_searches,
              "backtracking_reductions": backtrack_total, **timing}
    output_dir.mkdir(parents=True, exist_ok=True)
    export_start=time.perf_counter()
    np.savez_compressed(output_dir / "flows.npz", normalized_origin_link_flows=x.reshape(data.origins, data.link_count),
                        origin_link_flows=data.Q*x.reshape(data.origins, data.link_count),
                        total_link_flows=link_flow, link_costs=link_cost)
    (output_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    if logs:
        with (output_dir / "iterations.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(logs[0]))
            writer.writeheader(); writer.writerows(logs)
    export_seconds=time.perf_counter()-export_start
    elapsed=elapsed_before_export+export_seconds
    timing["total_seconds"]=elapsed
    timing["other_seconds"]+=export_seconds
    status["total_seconds"]=elapsed
    status["other_seconds"]=timing["other_seconds"]
    (output_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def frank_wolfe_reference(data: SiouxFalls, output_dir: Path) -> dict:
    start = time.perf_counter()
    v = data.shortest_path_flow(data.free_time).sum(axis=0)
    demand, links = data.demand, data.link_count
    history = []
    tol = CONFIG["reference_gap_tolerance"]
    maxit = CONFIG["reference_max_iterations"]
    for k in range(maxit + 1):
        t = data.free_time * (1.0 + data.bpr_alpha * np.power(v/data.capacity, data.power))
        dist = data.shortest_distances(t)
        best = float(np.sum(demand*dist))
        total = float(np.dot(v,t))
        gap = (total-best)/total if total else math.inf
        history.append({"iteration": k, "relative_gap": gap, "total_travel_time": total})
        if gap <= tol:
            break
        if k == maxit:
            raise RuntimeError(f"Frank-Wolfe reference did not reach gap tolerance: {gap:.3e}")
        aux_by_origin = data.shortest_path_flow(t)
        aux = aux_by_origin.sum(axis=0)
        direction = aux-v
        lo, hi = 0.0, 1.0
        dlo = data.potential_derivative(v, direction, lo)
        dhi = data.potential_derivative(v, direction, hi)
        if dlo >= 0:
            step = 0.0
        elif dhi <= 0:
            step = 1.0
        else:
            for _ in range(100):
                mid = 0.5*(lo+hi)
                dm = data.potential_derivative(v, direction, mid)
                if dm < 0:
                    lo = mid
                else:
                    hi = mid
                if hi-lo <= CONFIG["reference_step_interval_tolerance"]:
                    break
            step = 0.5*(lo+hi)
        v += step*direction
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir/"reference_flows.npz", total_link_flows=v,
                        link_costs=data.free_time*(1.0+data.bpr_alpha*np.power(v/data.capacity,data.power)))
    with (output_dir/"frank_wolfe_history.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    # Report the independently checked Frank-Wolfe gap directly from its total flows.
    cost=data.free_time*(1.0+data.bpr_alpha*np.power(v/data.capacity,data.power))
    dist=data.shortest_distances(cost)
    total=float(np.dot(v,cost)); best=float(np.sum(data.demand*dist))
    status={"algorithm":"Frank-Wolfe with exact Beckmann line search", "iterations":len(history)-1,
            "relative_gap":float((total-best)/total), "balance_error":_total_flow_balance_error(data,v),
            "elapsed_seconds":time.perf_counter()-start, "accepted":float((total-best)/total)<=tol}
    if not status["accepted"] or status["balance_error"] > CONFIG["reference_feasibility_tolerance"]:
        raise RuntimeError(f"Reference acceptance failed: {status}")
    (output_dir/"reference_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    return status


def _total_flow_balance_error(data: SiouxFalls, v: np.ndarray) -> float:
    # Reference paths conserve each OD demand, so the all-origin aggregate is balanced.
    balance=data.A_full@np.asarray(v,dtype=np.float64)
    target=np.zeros(data.node_count,dtype=np.float64)
    for r in range(data.origins):
        target[r]+=data.demand[r].sum()
        target-=data.demand[r]
    return float(np.max(np.abs(balance-target)))

