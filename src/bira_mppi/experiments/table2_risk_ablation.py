"""Table II: run and aggregate risk ablations."""
from __future__ import annotations
import json
from .navigation import config, run
from .shared.artifacts import ExperimentError


def main(argv=None):
    parser = run.build_parser(__doc__, table="table2")
    args = parser.parse_args(argv)
    try:
        if args.config is not None:
            config.validate_variants(config.load_config(args.config))
        if args.aggregate:
            config.validate_variants(config.load_config(args.output_root / "run_config.json"), allow_extra=True)
        result = run.execute(args, table="table2")
    except (ExperimentError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
