"""Verify and summarize the optional CUDA triangular-analysis cache experiment."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report_gpu_comparison import FORWARD, LIMITS, POLICIES, load_runs, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = []
    repeat_counts = {"cpu": 3, "cached": 3, "stock": 1}
    for order, sequence in (("forward", FORWARD), ("reverse", FORWARD[::-1])):
        for mode, repeats in repeat_counts.items():
            path = folder / f"{mode}_{order}/benchmark.json"
            data = json.loads(path.read_text())
            require(data["cuda_cache_analysis"] == (mode == "cached"), f"Wrong mode in {path}")
            backend = "cpu" if mode == "cpu" else "cuda"
            policies = ("adaptive",) if mode == "stock" else POLICIES
            runs = load_runs(path, backend, sequence, policies, repeats)
            for policy in policies:
                samples = [run for run in runs if run["policy"] == policy]
                times = [run["seconds"] for run in samples]
                cases = [case for run in samples for case in run["cases"]]
                rows.append({
                    "order": order, "mode": mode, "policy": policy, "repeats": repeats,
                    "median_seconds": median(times), "min_seconds": min(times),
                    "max_seconds": max(times),
                    "median_rebuilds": median(run["rebuilds"] for run in samples),
                    "median_arnoldi_steps": median(sum(case["arnoldi_steps"] for case in run["cases"])
                                                   for run in samples),
                    "passed_cases": len(cases),
                    **{f"max_{key}": max(case[key] for case in cases) for key in LIMITS},
                })
    with (folder / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "comparison.json").write_text(json.dumps({
        "timed_cases_passed": sum(row["passed_cases"] for row in rows),
        "acceptance_limits": LIMITS,
        "rows": rows,
    }, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    for ax, order in zip(axes, ("forward", "reverse")):
        for mode, offset, color, marker, label in (
            ("cpu", -.16, "#245886", "o", "CPU"),
            ("cached", 0, "#236e57", "o", "CUDA, cached analysis"),
            ("stock", .16, "#a44929", "D", "CUDA, stock (one repeat)"),
        ):
            points = [row for row in rows if row["order"] == order and row["mode"] == mode]
            values = [row["median_seconds"] for row in points]
            limits = [[row["median_seconds"] - row["min_seconds"] for row in points],
                      [row["max_seconds"] - row["median_seconds"] for row in points]]
            ax.errorbar([POLICIES.index(row["policy"]) + offset for row in points], values,
                        yerr=limits, fmt=marker, capsize=3, color=color, label=label)
        ax.set_xticks(range(len(POLICIES)), POLICIES)
        ax.set_title(f"{order.title()} sequence")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Sequence time (s)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Reusing triangular analysis for each CUDA ILU factor")
    fig.savefig(folder / "comparison.pdf")
    fig.savefig(folder / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
