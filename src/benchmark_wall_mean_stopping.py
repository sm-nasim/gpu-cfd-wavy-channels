"""Compare residual-based and adjoint-based stopping on the exported CFD systems."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import diags, load_npz
from scipy.sparse.linalg import spsolve

from benchmark_sequence_solver import Backend, GMRES_RESTART
from check_wall_mean_adjoint_reuse import ROOT, wall_mean_weights

POLICIES = ("residual", "fresh", "guarded")
GOAL_RTOL = 1e-5
RESIDUAL_RTOL = 1e-9
RESIDUAL_CAP = 1e-5
DUAL_DEFECT_LIMIT = .05
ESTIMATE_MARGIN = 2.
MAX_CORRECTIONS = 12


def load_cases(sequence):
    cases = []
    for source in json.loads(sequence.read_text())["systems"]:
        folder = ROOT / source
        original = load_npz(folder / "matrix.npz").tocsr()
        with np.load(folder / "vectors.npz") as vectors:
            rhs = vectors["rhs"]
            weights = wall_mean_weights(folder.parent)
            goal = weights[vectors["free_indices"]]
            offset = float(weights @ vectors["known"])
        scale = 1. / np.asarray(abs(original).max(axis=1).toarray()).ravel()
        matrix = (diags(scale) @ original).tocsr()
        matrix.sort_indices()
        summary = json.loads((folder.parent / "summary.json").read_text())
        reference_goal = float(goal @ spsolve(original, rhs) + offset)
        np.testing.assert_allclose(reference_goal, summary["heated_wall_theta_mean"], rtol=1e-9)
        cases.append({
            "source": source, "Re": summary["Re"], "matrix": matrix, "rhs": scale * rhs,
            "fp32": matrix.astype(np.float32), "goal": goal, "offset": offset,
            "reference_goal": reference_goal,
        })
    return cases


def run_policy(cases, backend, policy):
    previous = dual = anchor_re = None
    records = []
    begin = perf_counter()
    for case in cases:
        matrix, rhs, goal = case["matrix"], case["rhs"], case["goal"]
        x = previous.copy() if previous is not None else np.zeros_like(rhs)
        dual_seconds = 0.
        defect = None
        refreshed = False
        if policy != "residual":
            started = perf_counter()
            if policy == "guarded" and dual is not None:
                defect = float(np.linalg.norm(goal - matrix.T @ dual) / np.linalg.norm(goal))
            if policy == "fresh" or defect is None or defect > DUAL_DEFECT_LIMIT:
                dual = spsolve(matrix.T.tocsc(), goal)
                anchor_re = case["Re"]
                refreshed = True
            dual_seconds = perf_counter() - started

        backend.configure(case["fp32"])
        factor = None
        history = []
        rhs_norm = np.linalg.norm(rhs)
        stop = None
        arnoldi_steps = 0
        for corrections in range(MAX_CORRECTIONS + 1):
            residual = rhs - matrix @ x
            relative_residual = float(np.linalg.norm(residual) / rhs_norm)
            mean = float(goal @ x + case["offset"])
            estimate = float(dual @ residual) if dual is not None else None
            history.append({"relative_residual": relative_residual, "wall_mean": mean,
                            "estimated_signed_error": estimate})
            if relative_residual < RESIDUAL_RTOL:
                stop = "residual"
                break
            if (estimate is not None and relative_residual < RESIDUAL_CAP and
                    ESTIMATE_MARGIN * abs(estimate) < GOAL_RTOL * abs(mean)):
                stop = "goal"
                break
            if corrections == MAX_CORRECTIONS:
                break
            if factor is None:
                factor = backend.factor()
            dx, info, callbacks = backend.correction(residual, factor)
            arnoldi_steps += GMRES_RESTART * callbacks if backend.name == "cuda" else callbacks
            x += dx.astype(np.float64)
            history[-1]["inner_info"] = info
        backend.release_cached_factor()
        previous = x
        records.append({
            "Re": case["Re"], "source": case["source"], "stop": stop, "corrections": corrections,
            "arnoldi_steps": arnoldi_steps, "dual_refresh": refreshed, "dual_anchor_Re": anchor_re,
            "candidate_dual_defect": defect, "dual_seconds": dual_seconds, "history": history,
        })
    seconds = perf_counter() - begin

    # The direct primal reference is consulted only after all timed decisions.
    for case, record in zip(cases, records):
        mean = record["history"][-1]["wall_mean"]
        reference = case["reference_goal"]
        error = abs(mean - reference) / abs(reference)
        record["reference_wall_mean"] = reference
        record["true_relative_goal_error"] = error
        record["unsafe_goal_accept"] = record["stop"] == "goal" and error >= GOAL_RTOL
        record["pass"] = record["stop"] is not None and error < GOAL_RTOL
    return {"policy": policy, "seconds": seconds, "cases": records,
            "pass": all(record["pass"] for record in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(parents=True)
    backend = Backend(args.backend, args.out, cuda_cache_analysis=args.backend == "cuda")
    status = {
        "backend": args.backend, "device": backend.device, "repeats": args.repeats,
        "thresholds": {"goal_rtol": GOAL_RTOL, "residual_rtol": RESIDUAL_RTOL,
                       "residual_cap": RESIDUAL_CAP, "dual_defect_limit": DUAL_DEFECT_LIMIT,
                       "estimate_margin": ESTIMATE_MARGIN, "max_corrections": MAX_CORRECTIONS},
        "runs": [],
    }
    output = args.out / "benchmark.json"
    try:
        for order, filename in (("forward", "gpu_sequence.json"), ("reverse", "gpu_sequence_reverse.json")):
            cases = load_cases(ROOT / "data" / filename)
            warmup = run_policy(cases[:1], backend, "fresh")
            if not warmup["pass"]:
                raise RuntimeError(f"{order} warmup failed")
            for repeat in range(args.repeats):
                shift = repeat % len(POLICIES)
                for policy in POLICIES[shift:] + POLICIES[:shift]:
                    run = run_policy(cases, backend, policy)
                    status["runs"].append({"order": order, "repeat": repeat, **run})
                    temporary = output.with_suffix(".tmp")
                    temporary.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
                    temporary.replace(output)
                    print(order, repeat, policy, f'{run["seconds"]:.3f}s',
                          f'{sum(c["corrections"] for c in run["cases"])} corrections',
                          f'{sum(c["dual_refresh"] for c in run["cases"])} dual refreshes',
                          f'pass={run["pass"]}', flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
