"""Score model runs on the folds. See ``bdrn.shared.scoring`` for the details.

    uv run python scripts/score.py outputs/<model>/<run> [--pairs msp:energy] [--temperature both]
"""

import sys

from bdrn.shared.scoring import main

if __name__ == "__main__":
    sys.exit(main())
