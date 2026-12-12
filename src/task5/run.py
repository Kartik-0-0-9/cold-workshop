"""Run the Task 5 (sequential allocation) sweep and save its plot."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plot import plot_task5  # noqa: E402

if __name__ == "__main__":
    plot_task5()
