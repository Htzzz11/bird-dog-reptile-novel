"""Make a leaderboard submission CSV from a model run. See ``bdrn.shared.submission`` for the details.

    uv run python scripts/make_submission.py outputs/<model>/<run> --pairs maxcos:energy --temperature on
"""

import sys

from bdrn.shared.submission import main

if __name__ == "__main__":
    sys.exit(main())
