#!/usr/bin/python3
"""Check saved QMCPACK spinor setup rejections."""

import argparse
import json
from pathlib import Path

ESTIMATORS = (
    "SpinDensity",
    "PairCorrelation",
    "OneBodyDensityMatrices",
    "EnergyDensity",
    "MomentumDistribution",
    "StructureFactor",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing results.json and the case logs")
    directory = parser.parse_args().directory
    results = json.loads((directory / "results.json").read_text())
    recorded = {"{type}-{option}-{form}".format(**row): row for row in results}
    expected = {
        f"{estimator}-{option}-{form}"
        for estimator in ESTIMATORS
        for option in ("yes", "no")
        for form in ("attribute", "parameter")
    }
    expected.add("SpinDensity-omitted-absent")
    if recorded.keys() != expected or len(recorded) != len(results):
        raise SystemExit("results.json must contain one exit status for each of the 25 spinor setup cases")

    failures = []
    for case, row in recorded.items():
        case_dir = directory / case
        diagnostics = [
            line for line in (case_dir / "run.log").read_text().splitlines() if line.startswith("Fatal Error.")
        ]
        reasons = []
        if row["option"] != "omitted":
            reasons.append("spin_resolved")
        if row["type"] == "SpinDensity":
            reasons.append("SpinDensity: spinor")
        if row["exit"] <= 0 or not any(reason in line for line in diagnostics for reason in reasons):
            failures.append(case)
        elif any(case_dir.glob("*.stat.h5")):
            failures.append(case)

    if failures:
        raise SystemExit("Unexpected setup results for " + ", ".join(failures))
    print(f"{len(recorded)} saved setup rejections passed")


if __name__ == "__main__":
    main()
