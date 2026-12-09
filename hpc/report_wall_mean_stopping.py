"""Check wall-mean benchmark completeness and plot results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report_gpu_comparison import FORWARD, require

POLICIES = ("residual", "cap only", "fresh", "guarded")


def analyze(folder):
    rows = []
    thresholds = None
    for backend in ("cpu", "cuda"):
        data = json.loads((folder / f"{backend}_verified" / "benchmark.json").read_text())
        require(data["backend"] == backend, f"Wrong backend for {backend}")
        thresholds = thresholds or data["thresholds"]
        require(thresholds == data["thresholds"], "CPU and CUDA thresholds differ")
        repeats = data["repeats"]
        require(repeats == 3, "Expected three repeats")
        expected = {(o, p, r) for o in ("forward", "reverse") for p in POLICIES if p != "cap only" for r in range(repeats)}
        runs = data["runs"]
        require(len(runs) == len(expected)
                and {(r["order"], r["policy"], r["repeat"]) for r in runs} == expected,
                f"Incomplete runs for {backend}")
        cap_data = json.loads((folder / f"{backend}_cap" / "benchmark.json").read_text())
        require(cap_data["backend"] == backend and cap_data["repeats"] == repeats,
                f"Wrong cap baseline for {backend}")
        require(cap_data["thresholds"] == {**thresholds, "residual_rtol": thresholds["residual_cap"]},
                "Cap-only baseline thresholds differ")
        cap_runs = cap_data["runs"]
        require(len(cap_runs) == 2 * repeats and
                {(r["order"], r["policy"], r["repeat"]) for r in cap_runs} ==
                {(o, "residual", r) for o in ("forward", "reverse") for r in range(repeats)},
                "Incomplete cap baseline")
        runs.extend({**r, "policy": "cap only"} for r in cap_runs)
        for order, sequence in (("forward", FORWARD), ("reverse", FORWARD[::-1])):
            for policy in POLICIES:
                samples = [r for r in runs if r["order"] == order and r["policy"] == policy]
                for sample in samples:
                    require([case["Re"] for case in sample["cases"]] == sequence, "Unexpected sequence")
                cases = [case for r in samples for case in r["cases"]]
                times = [r["seconds"] for r in samples]
                defects = [c["candidate_dual_defect"] for c in cases
                           if c["candidate_dual_defect"] is not None]
                rows.append({
                    "backend": backend, "order": order, "policy": policy,
                    "median_seconds": median(times), "min_seconds": min(times), "max_seconds": max(times),
                    **{f"median_{key}": median(sum(c[key] for c in r["cases"]) for r in samples)
                       for key in ("corrections", "arnoldi_steps", "dual_refresh", "dual_seconds")},
                    "min_candidate_dual_defect": min(defects, default=None),
                    "max_candidate_dual_defect": max(defects, default=None),
                    "max_true_relative_goal_error": max(c["true_relative_goal_error"] for c in cases),
                    "cases": len(cases), "passed_cases": sum(c["pass"] for c in cases),
                    "goal_stops": sum(c["stop"] == "goal" for c in cases),
                    "unsafe_goal_accepts": sum(c["unsafe_goal_accept"] for c in cases),
                    "goal_vetoes_after_residual_cap": sum(
                        h["relative_residual"] < thresholds["residual_cap"] for c in cases
                        for h in c["history"][:-1] if h["estimated_signed_error"] is not None
                    ),
                })
    return thresholds, rows


def plot(folder, rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for column, backend in enumerate(("cpu", "cuda")):
        for order, color, offset in (("forward", "#275985", -.1), ("reverse", "#a24b25", .1)):
            group = [r for r in rows if r["order"] == order and r["backend"] == backend]
            x = [i + offset for i in range(len(POLICIES))]
            times = [r["median_seconds"] for r in group]
            errors = [[t - r["min_seconds"] for t, r in zip(times, group)],
                      [r["max_seconds"] - t for t, r in zip(times, group)]]
            axes[0, column].errorbar(x, times, yerr=errors, fmt="o", capsize=3, color=color, label=order)
            axes[1, column].scatter(x, [r["median_corrections"] for r in group], color=color)
        for ax in axes[:, column]:
            ax.set_xticks(range(len(POLICIES)), POLICIES)
            ax.grid(axis="y", alpha=.2)
        axes[0, column].set_title(backend.upper())
        axes[0, column].legend()
    axes[0, 0].set_ylabel("Sequence time (s)")
    axes[1, 0].set_ylabel("FP32 GMRES corrections")
    fig.savefig(folder / "wall_mean_stopping.pdf")
    fig.savefig(folder / "wall_mean_stopping.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    thresholds, rows = analyze(folder)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps({"thresholds": thresholds, "rows": rows},
                                                    indent=2) + "\n")
    plot(folder, rows)


if __name__ == "__main__":
    main()
