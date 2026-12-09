"""Validate and plot the same-host thermal-system comparison."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = ("always", "periodic3", "never", "adaptive")
FORWARD = [100, 105, 110, 160, 165, 250, 120]
REPEATS = 3
LIMITS = {
    "equilibrated_relative_residual": 1e-9,
    "original_relative_residual": 1e-8,
    "relative_solution_error_vs_direct_CPU": 1e-7,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_run(run, sequence, path):
    cases = run["cases"]
    require(run["pass"] and [case["Re"] for case in cases] == sequence,
            f"Failed or unexpected sequence in {path}")
    require(math.isfinite(run["seconds"]) and run["seconds"] > 0,
            f"Invalid timing in {path}")
    require(run["rebuilds"] == sum(case["rebuild_count"] for case in cases),
            f"Invalid rebuild count in {path}")
    for case in cases:
        require(case["pass"] and case["n"] == 28600 and case["nnz"] == 324956
                and all(0 <= case[key] < limit for key, limit in LIMITS.items()),
                f"Numerical check failed in {path} for {run['policy']} Re={case['Re']}")
        require(0 <= case["arnoldi_steps"] <= 90 * case["correction_solves"],
                f"Unexpected Arnoldi work in {path} for Re={case['Re']}")


def load_runs(path, backend, sequence, policies, repeats):
    data = json.loads(path.read_text())
    expected = {(policy, repeat) for policy in policies for repeat in range(repeats)}
    runs = data["runs"]
    require(data["backend"] == backend and data["completed"], f"Incomplete {path}")
    require(data["repeats_requested"] == repeats and len(runs) == len(expected)
            and {(run["policy"], run["repeat"]) for run in runs} == expected,
            f"Unexpected policies or repeats in {path}")
    require(data["gmres"]["max_arnoldi_steps"] == 90 and data["gmres"]["restart"] == 30
            and data["gmres"]["rtol"] == .01 and data["ILU"] == {"drop_tol": .001, "fill_factor": 8},
            f"Unexpected solver settings in {path}")
    validate_run(data["warmup"], sequence[:1], path)
    for run in runs:
        validate_run(run, sequence, path)
    return runs


def summarize(forward_folder, reverse_folder):
    rows = []
    for order, sequence, folder in (
        ("forward", FORWARD, forward_folder),
        ("reverse", FORWARD[::-1], reverse_folder),
    ):
        for backend in ("cpu", "cuda"):
            path = folder / f"{backend}_{order}" / "benchmark.json"
            runs = load_runs(path, backend, sequence, POLICIES, REPEATS)
            for policy in POLICIES:
                samples = [run for run in runs if run["policy"] == policy]
                cases = [case for run in samples for case in run["cases"]]
                times = [run["seconds"] for run in samples]
                rows.append(dict(
                    order=order, backend=backend, policy=policy,
                    median_seconds=median(times), min_seconds=min(times), max_seconds=max(times),
                    rebuilds_median=median(run["rebuilds"] for run in samples),
                    factor_seconds_median=median(sum(case["factor_seconds"] for case in run["cases"])
                                                 for run in samples),
                    configure_seconds_median=median(sum(case["configure_seconds"] for case in run["cases"])
                                                    for run in samples),
                    arnoldi_steps_median=median(sum(case["arnoldi_steps"] for case in run["cases"])
                                                for run in samples),
                    nonconverged_inner_corrections=sum(info != 0 for case in cases
                                                       for info in case["gmres_info"]),
                    cases_passed=len(cases),
                    **{f"max_{key}": max(case[key] for case in cases) for key in LIMITS},
                ))
    timings = {(row["order"], row["policy"], row["backend"]): row["median_seconds"]
               for row in rows}
    for row in rows:
        key = row["order"], row["policy"]
        row["cpu_over_cuda"] = timings[(*key, "cpu")] / timings[(*key, "cuda")]
    return rows


def plot(rows, folder):
    colors = {"cpu": "#275985", "cuda": "#a24b25"}
    for metrics, filename in [
        ({"median_seconds": "Sequence time (s)"}, "policy_timings"),
        ({f"max_{key}": label for key, label in zip(LIMITS, (
            "Equilibrated residual", "Original-system residual", "Relative solution error"
        ))}, "numerical_checks"),
    ]:
        fig, axes = plt.subplots(len(metrics), 2, figsize=(10, 3 * len(metrics)), squeeze=False,
                                 layout="constrained", sharey="row")
        fig.suptitle("Median sequence time and repeat range" if filename == "policy_timings"
                     else "Worst numerical check across all cases and repeats")
        for row_number, (key, label) in enumerate(metrics.items()):
            for column, order in enumerate(("forward", "reverse")):
                ax = axes[row_number, column]
                for backend, offset in (("cpu", -.15), ("cuda", .15)):
                    group = [row for row in rows if row["order"] == order and row["backend"] == backend]
                    values = [row[key] for row in group]
                    x = [i + offset for i in range(len(group))]
                    if key == "median_seconds":
                        errors = [[value - row["min_seconds"] for value, row in zip(values, group)],
                                  [row["max_seconds"] - value for value, row in zip(values, group)]]
                        ax.errorbar(x, values, yerr=errors, fmt="o", capsize=4,
                                    color=colors[backend], label=backend.upper())
                    else:
                        ax.scatter(x, values, color=colors[backend], label=backend.upper())
                if key != "median_seconds":
                    ax.set_yscale("log")
                    ax.axhline(LIMITS[key.removeprefix("max_")], color="0.3", linestyle="--",
                               label="Acceptance limit")
                ax.set_xticks(range(len(POLICIES)), POLICIES)
                if column == 0:
                    ax.set_ylabel(label)
                ax.set_title(f"{order.title()} sequence")
                ax.grid(axis="y", alpha=.25)
                if row_number == 0 and column == 1:
                    ax.legend()
        fig.savefig(folder / f"{filename}.pdf")
        fig.savefig(folder / f"{filename}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reverse-folder", type=Path, help="Use a separately recorded reverse run")
    args = parser.parse_args()
    folder = args.folder
    reverse_folder = args.reverse_folder or folder
    if args.reverse_folder:
        forward_source = folder / "benchmark_source_forward.py"
        reverse_source = reverse_folder / "benchmark_source.py"
        require(forward_source.read_bytes() == reverse_source.read_bytes(),
                "Forward and reverse benchmark source snapshots differ")
    else:
        forward_source = folder / "benchmark_source.py"
    source_hash = hashlib.sha256(forward_source.read_bytes()).hexdigest()
    for run_folder in (folder, reverse_folder):
        require(f"{source_hash}  src/benchmark_sequence_solver.py" in
                (run_folder / "environment.txt").read_text().splitlines(),
                f"Source hash does not match recorded provenance in {run_folder}")
    smoke = load_runs(folder / "cuda_smoke" / "benchmark.json", "cuda", FORWARD, ("always",), 1)
    rows = summarize(folder, reverse_folder)
    with (folder / "policy_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "numerical_checks.json").write_text(json.dumps({
        "acceptance_limits": LIMITS,
        "benchmark_source_sha256": source_hash,
        "raw_results": {"forward": str(folder), "reverse": str(reverse_folder)},
        "timed_cases_passed": sum(row["cases_passed"] for row in rows),
        "smoke_cases_passed": len(smoke[0]["cases"]),
        "warmups_passed": 5,
        "maxima": {key: max(row[f"max_{key}"] for row in rows) for key in LIMITS},
        "policy_summary": rows,
    }, indent=2) + "\n")
    plot(rows, folder)


if __name__ == "__main__":
    main()
