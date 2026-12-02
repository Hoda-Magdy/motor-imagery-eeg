"""Headless entry point: ``python -m mi_bci``."""

import matplotlib

matplotlib.use("Agg")

from mi_bci.analysis import main

if __name__ == "__main__":
    main()
