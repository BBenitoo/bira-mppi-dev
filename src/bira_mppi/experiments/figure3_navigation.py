"""Fig. 3: run native recording or aggregate recordings into figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bira_mppi.paths import PROJECT_ROOT
from .navigation import config as navigation_config
from .shared import artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true", help="capture native planner decisions")
    actions.add_argument("--aggregate", action="store_true", help="generate offline PNG/PDF from recorded arrays")
    parser.add_argument("--output-dir", type=Path, required=True)
    recorder = parser.add_argument_group("recording options (--run)")
    recorder.add_argument("--source", type=Path, default=PROJECT_ROOT / "outputs/socnavgym" / navigation_config.protocols()["table1"]["output_family"])
    recorder.add_argument("--condition", choices=("avoid00", "avoid05", "avoid10"), default="avoid00")
    recorder.add_argument("--seed", type=int, default=1030)
    recorder.add_argument("--reference-replay", type=Path, help="optional prior replay for exact control/pose comparison")
    recorder.add_argument("--allow-runtime-change", action="store_true", help="exploratory recording: explicitly mark differing runtime")
    renderer = parser.add_argument_group("figure options (--aggregate)")
    renderer.add_argument("--recording", type=Path, help="required with --aggregate")
    renderer.add_argument("--times", type=float, nargs="+", default=None)
    renderer.add_argument("--formats", choices=("png", "pdf"), nargs="+", default=("png", "pdf"))
    renderer.add_argument("--dpi", type=int, default=300)
    renderer.add_argument("--bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    renderer.add_argument("--allow-unverified", action="store_true", help="explicitly render exploratory runtime recordings")
    args = parser.parse_args(argv)
    try:
        if args.run:
            if args.recording is not None:
                raise artifacts.ExperimentError("--recording applies to --aggregate")
            from .navigation.recording import record
            result = record(args.source, args.output_dir, condition=args.condition, seed=args.seed,
                            reference_replay=args.reference_replay, allow_runtime_change=args.allow_runtime_change)
        else:
            if args.recording is None:
                raise artifacts.ExperimentError("--aggregate requires --recording")
            from .navigation.plotting import plot
            result = plot(args.recording, args.output_dir, times=args.times, formats=args.formats,
                          dpi=args.dpi, bounds=args.bounds, allow_unverified=args.allow_unverified)
    except (artifacts.ExperimentError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
