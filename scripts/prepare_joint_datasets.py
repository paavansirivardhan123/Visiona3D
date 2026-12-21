"""Download and prepare optional, official data for joint-model research."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.visiona_mtl.dataset_setup import (  # noqa: E402
    DEFAULT_RESERVE_BYTES, DatasetSetupError, prepare_bdd100k,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "notebooks" / "Datasets")
    parser.add_argument("--download", action="store_true", help="Explicitly fetch the official BDD100K semantic subset")
    parser.add_argument("--no-convert", action="store_true", help="Validate and extract without semantic conversion")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4,
                        help="Bounded parallel HTTP ranges (default: 4)")
    parser.add_argument("--reserve-gib", type=float, default=DEFAULT_RESERVE_BYTES / (1024 ** 3))
    args = parser.parse_args(argv)
    if not 6 <= args.reserve_gib <= 1024:
        parser.error("--reserve-gib must be finite and between 6 and 1024")
    last_report = {}

    def progress(name, done, total):
        now = time.monotonic()
        if now - last_report.get(name, float("-inf")) >= 5 or done == total:
            print(f"{name}: {done / (1024 ** 2):.1f}/{total / (1024 ** 2):.1f} MiB", flush=True)
            last_report[name] = now

    try:
        result = prepare_bdd100k(args.data_root, download=args.download, convert=not args.no_convert,
                                reserve_bytes=int(args.reserve_gib * (1024 ** 3)), progress=progress, workers=args.workers)
    except (DatasetSetupError, OSError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"source": result["source"], "extracted_split_counts": result["extracted_split_counts"],
                      "conversion": {k: v["records"] for k, v in (result["conversion"] or {}).items()},
                      "manifest": str(args.data_root.resolve() / "bdd100k" / "dataset_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
