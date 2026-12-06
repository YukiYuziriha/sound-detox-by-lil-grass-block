"""Entry point for indexing the preset library (used by SerumFinderSetup.exe).

Runnable from any working directory: `python path/to/index_library.py [--json-progress]`.
"""

import sys

from src.indexer import main

if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    raise SystemExit(main())
