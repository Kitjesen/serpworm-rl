"""Module entrypoint for ``python -m flexgraph <command>``."""
from __future__ import annotations

import sys

from flexgraph.cli import main

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
