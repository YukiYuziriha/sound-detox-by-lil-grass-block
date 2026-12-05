"""Entry point for indexing sample and Serum 2 preset libraries (used by SerumFinderSetup.exe).

Runnable from any working directory: `python path/to/index_library.py [--json-progress]`.
"""

from src.indexer import main

if __name__ == "__main__":
    raise SystemExit(main())
