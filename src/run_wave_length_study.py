"""Match pumping power for three wave lengths at fixed block centers."""
import json

from run_placement_extension import ROOT, match

TARGET = 6e6


def main():
    output = ROOT / "results/wave_length_study"
    output.mkdir()
    runs = ROOT / "runs/wave_length_study"
    runs.mkdir()
    reference = ROOT / "runs/placement_extension/I_400x64_re125.9986663"
    accepted = {}
    results = []
    for nx, ny in ((200, 32), (400, 64)):
        for length in (2, 4, 6):
            layout = f"length{length}"
            initial, seed = accepted.get(layout, (reference, 126.))
            result, path = match(layout, nx, ny, TARGET, runs, initial, seed)
            accepted[layout] = path, result["Re"]
            results.append({"block_length_L": length, **result})
            data = {"target_power_hat": TARGET, "block_centers_L": [4, 17],
                    "power_tolerance_percent": .3, "results": results}
            tmp = output / "run_manifest.tmp"
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(output / "run_manifest.json")


if __name__ == "__main__":
    main()
