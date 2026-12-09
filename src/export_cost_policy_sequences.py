"""Export size-matched layout-I fixed-heat systems from accepted saved flow fields."""
from argparse import Namespace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skfem import Basis, ElementTriP1, ElementTriP2, ElementVector

from fem_reference_solver import build_mesh, finish

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "400x64": (
        "runs/placement_extension/I_400x64_re125.9986663",
        "runs/final_parabolic_sweep_I_400x64/re_250",
        "runs/final_parabolic_sweep_I_400x64/re_400",
    ),
    "600x96": (
        "runs/placement_extension/I_600x96_re125.9986663",
        "runs/fem_final_parabolic_I_re250_600x96",
        "runs/fem_final_parabolic_I_re400_600x96",
    ),
}


def export(size, source, index):
    source = ROOT / source
    original = json.loads((source / "summary.json").read_text())
    assert (original["layout"], original["inlet_profile"], original["alpha"], original["Pr"]) == (
        "I", "parabolic", .4, 6.93
    )
    assert original["graded_heating_transitions"] and original["momentum_residual"] < 1e-9
    assert original["mass_imbalance_relative"] < 1e-8
    out = ROOT / f"runs/cost_policy/{size}/case_{index}"
    out.mkdir(parents=True)
    args = Namespace(
        out=out, re=original["Re"], layout=original["layout"], alpha=original["alpha"],
        nx=original["nx_requested"], ny=original["ny"], cluster=original["cluster"],
        thermal_order=2, inlet_profile="parabolic", thermal_form="conservative",
        viscous_form=original.get("viscous_form", "laplacian"), heating="fixed-total-heat",
        thermal_backend="scipy", supg="streamline", streamline_length="area",
        graded_transitions=True, exact_straight=False, export_thermal_system=True,
    )
    assert f"{args.nx}x{args.ny}" == size
    started = perf_counter()
    mesh = build_mesh(args.layout, args.nx, args.ny, args.alpha, args.cluster, True)
    uv = Basis(mesh, ElementVector(ElementTriP2()), intorder=5)
    pb = Basis(mesh, ElementTriP1(), intorder=5)
    path = source / "fields.npz"
    with np.load(path) as fields:
        np.testing.assert_array_equal(mesh.p, fields["points"])
        np.testing.assert_array_equal(mesh.t, fields["triangles"])
        np.testing.assert_array_equal(uv.doflocs, fields["velocity_doflocs"])
        state = np.concatenate((fields["velocity_coefficients"], fields["pressure"]))
    history = json.loads((source / "newton_history.json").read_text())
    finish(args, mesh, uv, pb, state, history, started)
    thermal = out / "thermal_system"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["energy_imbalance_relative"] < 1e-8
    provenance = {
        "source": str(source.relative_to(ROOT)),
        "fields_sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        "original_heating": original.get("heating", "isothermal"),
        "source_momentum_residual": original["momentum_residual"],
        "thermal_export_sha256": {},
    }
    for name in ("matrix.npz", "vectors.npz", "metadata.json"):
        with (thermal / name).open("rb") as stream:
            provenance["thermal_export_sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "flow_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return str(thermal.relative_to(ROOT))


def main():
    for size, sources in SOURCES.items():
        systems = [export(size, source, i) for i, source in enumerate(sources)]
        manifest = {"description": f"Held-out layout I, fixed-total heat, {size}, Re 125.9987/250/400",
                    "systems": systems}
        path = ROOT / f"data/cost_policy_layout_I_{size}.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
