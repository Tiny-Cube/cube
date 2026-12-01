#!/usr/bin/env python3
"""Compatibility launcher for Cube workflows."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from cube.workflow.cli import main
if __name__ == '__main__':
    raise SystemExit(main())
