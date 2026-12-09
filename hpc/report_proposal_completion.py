"""Summarize matched-power lengths, end-to-end GPU CFD, and held-out thermal solves."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COLORS = ("#2a5b87", "#a1502a", "#2b7464", "#766b92")


def load(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, folder, name):
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=160)
    plt.close(fig)


def length_report():
    folder = RESULTS / "wave_length_study"
    data = load(folder / "run_manifest.json")
    rows = [{key: r[key] for key in (
        "block_length_L", "nx_requested", "ny", "Re", "delta_p_star", "power_hat", "power_error_percent",
        "heated_wall_theta_mean", "heated_wall_theta_max", "source_folder"
    )} for r in data["results"]]
    assert len(rows) == 6
    assert all(abs(row["power_error_percent"]) < .3 for row in rows)
    save_csv(folder / "comparison.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    for ax, key, label in zip(axes, ("heated_wall_theta_max", "heated_wall_theta_mean"),
                              ("Peak wall temperature rise", "Mean wall temperature rise")):
        for nx, color in zip((200, 400), COLORS):
            group = [row for row in rows if row["nx_requested"] == nx]
            ax.plot([row["block_length_L"] for row in group], [row[key] for row in group],
                    "o-", color=color, label=f"{nx} × {group[0]['ny']}")
        ax.set(xlabel="Length of each wavy block (L)", ylabel="Normalized temperature",
               title=label, xticks=[2, 4, 6])
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Fixed block centers, total heat and pumping power")
    save_plot(fig, folder, "wave_lengths")


def length_contour_report():
    folder = RESULTS / "wave_length_study"
    fine = [r for r in load(folder / "run_manifest.json")["results"] if r["nx_requested"] == 400]
    fields = []
    for row in fine:
        with np.load(ROOT / row["source_folder"] / "fields.npz") as data:
            fields.append((data["points"], data["triangles"], np.linalg.norm(data["velocity"], axis=0),
                           data["theta"]))
    bounds = [(min(f[j].min() for f in fields), max(f[j].max() for f in fields)) for j in (2, 3)]
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 4.8), sharex=True, sharey=True, layout="constrained")
    for j, title in enumerate(("Velocity magnitude / inlet mean speed", "Normalized temperature rise")):
        for i, (row, (points, triangles, *values)) in enumerate(zip(fine, fields)):
            contour = axes[i, j].tricontourf(*points, triangles.T, values[j],
                                            levels=np.linspace(*bounds[j], 30), cmap="viridis")
            axes[i, j].set_aspect("equal")
            axes[i, j].set_yticks([-1, 0, 1])
            if j == 0:
                axes[i, j].set_ylabel(f'{row["block_length_L"]}L block\ny/L')
        axes[0, j].set_title(title)
        axes[-1, j].set_xlabel("x/L")
        fig.colorbar(contour, ax=axes[:, j], shrink=.85)
    fig.suptitle("Matched-power wave length sweep on the 400 × 64 mesh")
    save_plot(fig, folder, "wave_length_contours")


def flow_report():
    folder = RESULTS / "proposal_gpu_flow"
    rows = []
    for size in ("100x16", "200x32"):
        for repeat in range(3):
            cases = {b: ROOT / f"runs/proposal_gpu_flow/{size}_{b}_r{repeat}"
                     for b in ("scipy", "cuda")}
            for backend, case in cases.items():
                summary = load(case / "summary.json")
                flow = summary["flow_solver_metrics"]
                assert flow["backend"] == summary["thermal_backend"] == backend
                assert summary["momentum_residual"] < 1e-9
                assert max(summary["mass_imbalance_relative"], summary["energy_imbalance_relative"]) < 1e-8
                row = {
                    "mesh": size, "backend": backend, "repeat": repeat,
                    "end_to_end_seconds": summary["runtime_seconds"], "flow_seconds": flow["wall_seconds"],
                    "flow_linear_seconds": flow["linear_seconds"], "flow_linear_solves": flow["linear_solves"],
                    "thermal_seconds": summary["thermal_wall_seconds"],
                    "wall_mean": summary["heated_wall_theta_mean"], "wall_peak": summary["heated_wall_theta_max"],
                    "momentum_residual": summary["momentum_residual"], "source": str(case.relative_to(ROOT)),
                }
                with np.load(cases["scipy"] / "fields.npz") as ref, np.load(case / "fields.npz") as test:
                    np.testing.assert_array_equal(ref["points"], test["points"])
                    for field in ("velocity_coefficients", "pressure", "temperature_coefficients"):
                        rel = np.linalg.norm(test[field] - ref[field]) / np.linalg.norm(ref[field])
                        assert rel < 1e-7, (size, backend, field, rel)
                        row[f"{field}_relative_difference"] = float(rel)
                rows.append(row)
    save_csv(folder / "comparison.csv", rows)
    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    for i, backend in enumerate(("scipy", "cuda")):
        for j, size in enumerate(("100x16", "200x32")):
            times = [r["end_to_end_seconds"] for r in rows if r["backend"] == backend and r["mesh"] == size]
            mid = median(times)
            ax.errorbar(j + .18 * i - .09, mid, yerr=[[mid - min(times)], [max(times) - mid]],
                        fmt="o", capsize=4, color=COLORS[i], label=backend if j == 0 else None)
    ax.set(xticks=[0, 1], xticklabels=["100 × 16", "200 × 32"], ylabel="CFD runtime (s)",
           title="CPU vs GPU-backed flow and thermal solves")
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    save_plot(fig, folder, "flow_and_thermal_timings")


def policy_report():
    folder = RESULTS / "cost_policy"
    rows = []
    policies = ("always", "periodic3", "adaptive", "cost")
    for size in ("400x64", "600x96"):
        manifest = load(ROOT / f"data/cost_policy_layout_I_{size}.json")
        for backend in ("cpu", "cuda"):
            run_dir = folder / f"eval_{size}_{backend}"
            data = load(run_dir / "benchmark.json")
            frozen = load(folder / f"model_{backend}.json")
            assert data["backend"] == backend and not data["collect_cost_calibration"]
            assert data["cost_model"] == frozen and data["cuda_cache_analysis"] == (backend == "cuda")
            runs = data["runs"]
            assert data["completed"] and len(runs) == 12
            for policy in policies:
                group = [r for r in runs if r["policy"] == policy]
                assert {r["repeat"] for r in group} == {0, 1, 2}
                cases = [c for r in group for c in r["cases"]]
                valid = all(
                    r["pass"] and [c["source_folder"] for c in r["cases"]] == manifest["systems"]
                    and all(c["pass"] and c["equilibrated_relative_residual"] < 1e-9
                            and c["original_relative_residual"] < 1e-8
                            and c["relative_solution_error_vs_direct_CPU"] < 1e-7 for c in r["cases"])
                    for r in group
                )
                times = [r["seconds"] for r in group] if valid else []
                rows.append({
                    "mesh": size, "backend": backend, "policy": policy, "n": cases[0]["n"],
                    "nnz": cases[0]["nnz"], "pass": valid, "passed_cases": sum(c["pass"] for c in cases),
                    "median_seconds": median(times) if times else None,
                    "min_seconds": min(times) if times else None, "max_seconds": max(times) if times else None,
                    "median_builds": median(r["rebuilds"] for r in group),
                    "median_arnoldi_steps": median(sum(c["arnoldi_steps"] for c in r["cases"]) for r in group),
                    "max_original_residual": max(c["original_relative_residual"] for c in cases),
                    "max_solution_error": max(c["relative_solution_error_vs_direct_CPU"] for c in cases),
                })
    save_csv(folder / "comparison.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, size in zip(axes, ("400x64", "600x96")):
        for i, backend in enumerate(("cpu", "cuda")):
            for j, policy in enumerate(policies):
                row = next(r for r in rows if (r["mesh"], r["backend"], r["policy"]) == (size, backend, policy))
                if row["pass"]:
                    mid = row["median_seconds"]
                    ax.errorbar(j + .18 * i - .09, mid,
                                yerr=[[mid - row["min_seconds"]], [row["max_seconds"] - mid]],
                                fmt="o", capsize=3, color=COLORS[i], label=backend.upper() if j == 0 else None)
                else:
                    ax.text(j, .06 + .07 * i, f"{backend.upper()} failed", fontsize=8,
                            va="bottom", ha="center", color=COLORS[i], transform=ax.get_xaxis_transform())
        ax.set(title=size, xticks=range(len(policies)), xticklabels=policies)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Sequence time (s)")
    axes[0].legend()
    fig.suptitle("Held-out layout I thermal systems")
    save_plot(fig, folder, "mesh_size_timing")


if __name__ == "__main__":
    length_report()
    length_contour_report()
    flow_report()
    policy_report()
