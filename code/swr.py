#!/usr/bin/env python3
"""SWR command line (same as the `swr` console script): python swr.py <stage> [options]; see README.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True                      # never write .pyc into the code tree

from spectral_world_renderer.entry import main  # noqa: E402

if __name__ == '__main__':
    main()
