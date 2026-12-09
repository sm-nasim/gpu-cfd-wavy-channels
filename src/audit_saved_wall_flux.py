"""Reintegrate the P2 wall heat flux from saved fields, without the FEM library."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL_EDGES = ((0, 1), (1, 2), (2, 0))


def integrate(path):
    with np.load(path / "fields.npz") as data:
        points = data["points"].T
        triangles = data["triangles"].T
        locations = data["temperature_doflocs"].T
        temperature = data["temperature_coefficients"]
    local_edges = np.asarray(LOCAL_EDGES)
    pairs = np.sort(triangles[:, local_edges], axis=-1).reshape(-1, 2)
    edges, first, inverse, count = np.unique(
        pairs, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    node_count = len(points)
    np.testing.assert_allclose(locations[:node_count], points, atol=1e-13, rtol=0)
    np.testing.assert_allclose(locations[node_count:], points[edges].mean(axis=1), atol=1e-13, rtol=0)
    edge_x = points[edges, 0]
    hot = (count == 1) & np.all((edge_x >= 1 - 1e-12) & (edge_x <= 20 + 1e-12), axis=1)
    normals_ds, gradients, dx, ds = [], [], [], []
    for edge_id in np.flatnonzero(hot):
        owner, side = divmod(first[edge_id], 3)
        nodes = triangles[owner]
        xy = points[nodes]
        i, j = LOCAL_EDGES[side]
        tangent = xy[j] - xy[i]
        normal = np.array([tangent[1], -tangent[0]])
        midpoint = (xy[i] + xy[j]) / 2
        if normal @ (xy.mean(axis=0) - midpoint) > 0:
            normal *= -1
        bary_gradient = np.linalg.inv(np.column_stack((np.ones(3), xy)))[1:, :].T
        bary = np.zeros(3)
        bary[[i, j]] = .5
        vertex_gradient = (4 * bary - 1)[:, None] * bary_gradient
        edge_gradient = np.array([
            4 * (bary[a] * bary_gradient[b] + bary[b] * bary_gradient[a])
            for a, b in LOCAL_EDGES
        ])
        edge_dofs = node_count + inverse[3 * owner:3 * owner + 3]
        gradient = temperature[nodes] @ vertex_gradient + temperature[edge_dofs] @ edge_gradient
        normals_ds.append(normal)
        gradients.append(gradient)
        dx.append(abs(tangent[0]))
        ds.append(np.linalg.norm(tangent))
    normals_ds, gradients = np.asarray(normals_ds), np.asarray(gradients)
    flux_ds = np.einsum("ij,ij->i", normals_ds, gradients)
    upper = normals_ds[:, 1] > 0
    summary = json.loads((path / "summary.json").read_text())
    projected = float(sum(dx))
    physical = float(sum(ds))
    np.testing.assert_allclose(projected, 38., atol=1e-11, rtol=0)
    if "heated_arclength" in summary:
        np.testing.assert_allclose(physical, summary["heated_arclength"], rtol=1e-10)
    nu = float(flux_ds.sum() / projected)
    np.testing.assert_allclose(nu, summary["Nu_projected_boundary_gradient"], rtol=1e-9)
    return {
        "normal_ds_over_projected_length": nu,
        "normal_ds_over_wall_arclength": float(flux_ds.sum() / physical),
        "normal_dx_over_projected_length": float((flux_ds / ds * dx).sum() / projected),
        "upper_normal_ds_over_19": float(flux_ds[upper].sum() / 19),
        "lower_normal_ds_over_19": float(flux_ds[~upper].sum() / 19),
        "saved_reaction_Nu": summary["Nu_projected_reaction"],
    }


def main():
    audit_dir = ROOT / "results/uniform_inlet_audit"
    audit = json.loads((audit_dir / "audit_status.json").read_text())
    rows = []
    for reference in audit["finest_uniform_comparisons"]:
        case = reference["case"]
        sources = {
            "uniform": reference["source_folder"],
            "parabolic": f"runs/fem_final_parabolic_{case}_re250_600x96",
        }
        for inlet, source in sources.items():
            published = reference["Nu_paper"]
            values = integrate(ROOT / source)
            errors = {k: 100 * (value / published - 1) for k, value in values.items()}
            rows.append({"case": case, "inlet": inlet, "source": source, "paper_Nu": published,
                         "Nu": values, "error_percent": errors})
    (audit_dir / "wall_flux_reintegration.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["case"], row["inlet"], {k: round(v, 3) for k, v in row["error_percent"].items()})


if __name__ == "__main__":
    main()
