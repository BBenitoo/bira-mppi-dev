"""Fig. 4: three-pedestrian paired responsiveness belief evolution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bira_mppi.paths import PROJECT_ROOT
from .navigation import config as navigation_config
from .shared import artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "aggregate"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path, help="complete Fig. 4 run_config.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/socnavgym" / navigation_config.protocols()["figure4"]["output_family"])
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", help="explicit seed override; defaults to saved config")
    parser.add_argument("--max-steps", type=int, help="shortened diagnostic run, recorded as such")
    args = parser.parse_args(argv)
    try:
        if args.run:
            from .belief.run import run_belief_separation
            with artifacts.run_lock(args.output_dir):
                result = run_belief_separation(args.output_dir, config_path=args.config,
                    seeds=args.seeds, device=args.device, max_steps=args.max_steps, plots=False)
        else:
            if any(value is not None for value in (args.config, args.device, args.seeds, args.max_steps)):
                raise artifacts.ExperimentError("Aggregation uses the saved run config")
            # Analysis and rendering import no simulation runner.
            from .belief.analysis import aggregate_run
            result = aggregate_run(args.output_dir, plots=True)
    except (artifacts.ExperimentError, RuntimeError, KeyError, TypeError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
