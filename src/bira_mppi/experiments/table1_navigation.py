"""Table I: matched-seed CV-MPPI, VRC-MPPI and BIRA-MPPI navigation."""
from __future__ import annotations
import json
from .navigation import config, run
from .shared.artifacts import ExperimentError


def main(argv=None):
    parser = run.build_parser(__doc__)
    args = parser.parse_args(argv)
    try:
        result = run.execute(args, validator=config.validate_paper_config)
    except (ExperimentError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
