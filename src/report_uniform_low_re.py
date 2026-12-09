"""Compare the printed-inlet low-Re sweep with digitized Figure 6(b)."""
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "uniform_inlet_low_re"
LAYOUTS = ("I", "II", "III")
REYNOLDS = (5, 25, 50)
LIMIT = 2.0


def summarize():
    with (RESULTS / "paper_validation/comparison_data.csv").open() as stream:
        references = {(row["case"], int(row["Re"])): row for row in csv.DictReader(stream)}
    rows = []
    for layout in LAYOUTS:
        for re in REYNOLDS:
            folders = [f"runs/paper_uniform_low_re/{layout}_{mesh}/re_{re}"
                       for mesh in ("200x32", "400x64")]
            coarse, fine = [json.loads((ROOT / folder / "summary.json").read_text())
                            for folder in folders]
            for data in (coarse, fine):
                assert data["inlet_profile"] == "uniform" and data["Re"] == re
                assert data["thermal_order"] == 2 and data["graded_heating_transitions"]
                assert data["momentum_residual"] < 1e-9
                assert data["mass_imbalance_relative"] < 1e-8
                assert data["energy_imbalance_relative"] < 1e-8
            ref = references[layout, re]
            published = float(ref["Nu_paper"])
            uncertainty = float(ref["reference_reading_uncertainty"])
            nu = fine["Nu_projected_reaction"]
            error = 100 * (nu / published - 1)
            low = 100 * (nu / (published + uncertainty) - 1)
            high = 100 * (nu / (published - uncertainty) - 1)
            if low >= -LIMIT and high <= LIMIT:
                verdict = "within 2% throughout digitization interval"
            elif low > LIMIT or high < -LIMIT:
                verdict = "outside 2% throughout digitization interval"
            else:
                verdict = "digitization interval overlaps 2% boundary"
            rows.append({
                "layout": layout, "Re": re, "paper_Nu_digitized": published,
                "paper_Nu_reading_uncertainty": uncertainty,
                "coarse_Nu": coarse["Nu_projected_reaction"], "fine_Nu": nu,
                "fine_boundary_gradient_Nu": fine["Nu_projected_boundary_gradient"],
                "mesh_change_percent": 100 * (nu / coarse["Nu_projected_reaction"] - 1),
                "center_error_percent": error, "error_low_percent": low,
                "error_high_percent": high, "verdict": verdict,
                "coarse_source": folders[0], "fine_source": folders[1],
            })
    return rows


def main():
    rows = summarize()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "reference": "Digitized Figure 6(b), amplitude 0.4, Pr 6.93",
        "inlet": "uniform",
        "mesh_dimensions": ["200x32", "400x64"],
        "numerical_cases_passed": 2 * len(rows),
        "comparison_threshold_percent": LIMIT,
        "digitization_reading_error_Nu": rows[0]["paper_Nu_reading_uncertainty"],
        "verdict_counts": dict(Counter(row["verdict"] for row in rows)),
        "max_absolute_mesh_shift_percent": max(abs(row["mesh_change_percent"]) for row in rows),
        "comparisons": rows,
    }
    (OUTPUT / "comparison_status.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, layout in zip(axes, LAYOUTS):
        group = [row for row in rows if row["layout"] == layout]
        errors = [row["center_error_percent"] for row in group]
        yerr = [[row["center_error_percent"] - row["error_low_percent"] for row in group],
                [row["error_high_percent"] - row["center_error_percent"] for row in group]]
        ax.axhspan(-LIMIT, LIMIT, color="#e1efe7")
        ax.errorbar(REYNOLDS, errors, yerr=yerr, fmt="o", capsize=4, color="#24547c")
        ax.axhline(0, color="0.45", linewidth=.8)
        ax.set(title=f"Layout {layout}", xlabel="Reynolds number", xticks=REYNOLDS)
    axes[0].set_ylabel("Signed difference in Nu (%)")
    fig.suptitle("Printed uniform inlet versus digitized Figure 6(b)")
    for extension in ("pdf", "png"):
        fig.savefig(OUTPUT / f"uniform_low_re.{extension}", dpi=170)
    for row in rows:
        print(row["layout"], row["Re"], f'{row["center_error_percent"]:+.2f}%',
              row["verdict"])


if __name__ == "__main__":
    main()
