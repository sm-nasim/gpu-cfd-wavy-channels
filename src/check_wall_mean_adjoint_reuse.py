"""Check a reused wall-temperature adjoint on the exported thermal sequence."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import spsolve, spilu

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/wall_mean_adjoint_pilot"


def wall_mean_weights(folder):
    with np.load(folder / "fields.npz") as fields:
        points = fields["points"].T
        triangles = fields["triangles"].T
        locations = fields["temperature_doflocs"].T
    pairs = triangles[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    np.testing.assert_allclose(locations[:len(points)], points, atol=1e-13, rtol=0)
    np.testing.assert_allclose(locations[len(points):], points[edges].mean(axis=1),
                               atol=1e-13, rtol=0)
    edge_x = points[edges, 0]
    hot = (counts == 1) & np.all((edge_x >= 1 - 1e-12) & (edge_x <= 20 + 1e-12), axis=1)
    nodes = edges[hot]
    lengths = np.linalg.norm(points[nodes[:, 0]] - points[nodes[:, 1]], axis=1)
    weights = np.zeros(len(locations))
    # Simpson quadrature exactly integrates the P2 temperature on a straight edge.
    np.add.at(weights, nodes.ravel(), np.repeat(lengths / 6, 2))
    weights[len(points) + np.flatnonzero(hot)] = 2 * lengths / 3
    weights /= lengths.sum()
    return weights


def analyze_sequence(sequence):
    folder_names = json.loads(sequence.read_text())["systems"]
    rows = []
    previous = previous_dual = previous_factor = previous_re = None
    for system in folder_names:
        path = ROOT / system
        matrix = load_npz(path / "matrix.npz").tocsr()
        with np.load(path / "vectors.npz") as vectors:
            rhs = vectors["rhs"]
            free = vectors["free_indices"]
            known = vectors["known"]
        weights = wall_mean_weights(path.parent)
        goal = weights[free]
        known_mean = weights @ known
        assert np.all(known[free] == 0)
        reference = spsolve(matrix, rhs)
        started = perf_counter()
        dual = spsolve(matrix.T.tocsc(), goal)
        dual_seconds = perf_counter() - started
        metadata = json.loads((path / "metadata.json").read_text())
        summary = json.loads((path.parent / "summary.json").read_text())
        mean = goal @ reference + known_mean
        np.testing.assert_allclose(mean, summary["heated_wall_theta_mean"], rtol=1e-9)
        if previous is not None:
            for state, trial in (
                ("warm_start", previous),
                ("one_previous_ILU_correction", previous + previous_factor.solve(rhs - matrix @ previous)),
            ):
                residual = rhs - matrix @ trial
                exact_error = goal @ (reference - trial)
                exact_dual = dual @ residual
                estimate = previous_dual @ residual
                np.testing.assert_allclose(exact_dual, exact_error, atol=1e-12, rtol=1e-7)
                rows.append({
                    "from_Re": previous_re, "Re": metadata["Re"], "trial": state,
                    "wall_mean_reference": mean, "relative_residual": np.linalg.norm(residual) / np.linalg.norm(rhs),
                    "true_wall_mean_error": exact_error, "current_adjoint_estimate": exact_dual,
                    "previous_adjoint_estimate": estimate,
                    "signed_estimation_error": estimate - exact_error,
                    "relative_estimation_error": abs(estimate - exact_error) / abs(exact_error),
                    "current_direct_adjoint_seconds": dual_seconds,
                })
        previous, previous_dual, previous_re = reference, dual, metadata["Re"]
        previous_factor = spilu(matrix.tocsc(), drop_tol=.001, fill_factor=8)
    return rows


def main():
    rows = []
    for order, filename in (("forward", "gpu_sequence.json"), ("reverse", "gpu_sequence_reverse.json")):
        rows.extend({"order": order, **row} for row in analyze_sequence(ROOT / "data" / filename))
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "adjoint_error.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["order"], row["from_Re"], row["Re"], row["trial"],
              f'{row["relative_estimation_error"]:.1%}')


if __name__ == "__main__":
    main()
