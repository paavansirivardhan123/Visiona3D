"""Compare --record-frames summary JSON with independent measured annotations.

    python scripts/evaluate_scenarios.py --summary run.json --labels labels.json --out checks.json

Label schema v1::

    {"schema_version": 1, "source_sha256": "<SHA256 of the actual video>",
     "scenarios": [{"name": "measured scenario", "frames": [
       {"frame_index": 10, "allowed_decisions": ["GUIDE", "CAUTION"],
        "expected_heading_deg": [-10, 10], "max_latency_ms": 500},
       {"frame_index": 20, "allowed_decisions": ["STOP_BLOCKED", "STOP_UNCLEAR"],
        "ground_distance_m": 1.0, "max_distance_error_m": 0.2}]}]}

This example illustrates structure, not annotations for any supplied video.
The first decoded source frame has index 1 (after --start-frame N, index N+1).
Ground distance means the
measured horizontal range to the nearest obstacle represented by telemetry,
not camera-Z depth. No route outcomes or physical labels are inferred.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.scenario_checks import ScenarioValidationError, evaluate_scenarios


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ScenarioValidationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ScenarioValidationError(f"nonstandard JSON number: {value}")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs, parse_constant=_invalid_constant)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        output = Path(args.out)
        if output.resolve() in (Path(args.summary).resolve(), Path(args.labels).resolve()):
            raise ScenarioValidationError("output must not overwrite evaluation inputs")
        report = evaluate_scenarios(_read(args.summary), _read(args.labels))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    except (ValueError, OSError, UnicodeError) as exc:
        print(f"ERROR: cannot evaluate scenarios: {exc}", file=sys.stderr)
        return 2
    metrics = report["overall"]
    print(f"Recorded expectation checks: {'PASS' if report['passed'] else 'FAIL / INCOMPLETE'}")
    print(f"  frames {metrics['evaluated_frames']}/{metrics['expected_frames']}; missed required STOP {metrics['missed_required_stop']}; unnecessary STOP {metrics['unnecessary_stop']}")
    print(f"  direction errors {metrics['direction_errors']}; late frames {metrics['late_frames']}; missing distances {metrics['missing_distance']}")
    print(f"Saved checks to {output}; navigation_validated=false")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
