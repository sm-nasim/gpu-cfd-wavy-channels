"""Cross-check the developing straight-channel FEM transport with independent FV."""
import json
from pathlib import Path

from verify_straight_channel import developing_energy

ROOT = Path(__file__).resolve().parents[1]
FEM = "runs/final_parabolic_straight_400x64/re_50/summary.json"
LIMIT_PERCENT = 2.0


def relative_percent(value, reference):
    return 100 * abs(value / reference - 1)


def main():
    fem = json.loads((ROOT / FEM).read_text())
    assert fem["layout"] == "straight" and fem["inlet_profile"] == "parabolic"
    assert fem["Re"] == 50 and fem["Pr"] == 6.93
    fv = [developing_energy(nx, ny, 50)[3] for nx, ny in ((400, 64), (800, 128), (1200, 192))]
    for record in fv:
        record["Nu_projected"] = record["wall_heat_input_dimensionless"] * 50 * 6.93 / 38
    checks = {
        "projected_Nu_difference_percent": relative_percent(
            fv[-1]["Nu_projected"], fem["Nu_projected_reaction"]
        ),
        "outlet_heat_difference_percent": relative_percent(
            fv[-1]["outlet_advective_heat_dimensionless"], fem["outlet_advective_heat"]
        ),
        "FV_last_Nu_mesh_change_percent": relative_percent(
            fv[-1]["Nu_projected"], fv[-2]["Nu_projected"]
        ),
    }
    passed = all(value <= LIMIT_PERCENT for value in checks.values()) and all(
        row["energy_imbalance_relative"] < 1e-8 and row["linear_residual_relative"] < 1e-8
        for row in fv
    )
    result = {"scope": "Numerical cross-check of straight-channel developing thermal transport",
              "Re_half_height": 50, "Pr": 6.93, "FEM_source": FEM,
              "FEM_projected_Nu": fem["Nu_projected_reaction"],
              "FEM_outlet_advective_heat": fem["outlet_advective_heat"],
              "acceptance_difference_percent": LIMIT_PERCENT, "passed": passed,
              "checks": checks, "FV_meshes": fv}
    (ROOT / "results/fem_thermal_fv_crosscheck.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
