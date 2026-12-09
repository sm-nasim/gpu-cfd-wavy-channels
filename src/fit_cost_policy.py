"""Freeze the stale-versus-fresh Arnoldi work model using upstream calibration only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.benchmark.read_bytes()
    result = json.loads(source)
    expected = json.loads((ROOT / "data/gpu_sequence.json").read_text())["systems"]
    assert result["completed"] and result["collect_cost_calibration"]
    groups = {run["policy"]: run for run in result["runs"]}
    assert set(groups) == {"always", "never"} and len(result["runs"]) == 2
    for run in groups.values():
        assert run["pass"] and [case["source_folder"] for case in run["cases"]] == expected
    pairs = []
    for fresh, stale in zip(groups["always"]["cases"][1:], groups["never"]["cases"][1:]):
        ratio = stale["arnoldi_steps"] / fresh["arnoldi_steps"]
        pairs.append({"Re": fresh["Re"], "defect": stale["probe_defect"], "work_ratio": ratio,
                      "fresh_steps": fresh["arnoldi_steps"], "stale_steps": stale["arnoldi_steps"]})
    defects = np.log1p([pair["defect"] for pair in pairs])
    log_ratios = np.log([pair["work_ratio"] for pair in pairs])
    slope = max(0., float(np.cov(defects, log_ratios, ddof=0)[0, 1] / np.var(defects)))
    intercept = float(np.mean(log_ratios - slope * defects))
    model = {"backend": result["backend"], "intercept": intercept, "slope": slope,
             "calibration_sha256": hashlib.sha256(source).hexdigest(), "calibration_pairs": pairs,
             "predictor": "exp(intercept + slope*log(1+defect)), clipped to [1,12]",
             "decision": "Rebuild if predicted added correction time exceeds recent fresh setup time"}
    with args.output.open("x") as stream:
        stream.write(json.dumps(model, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
