#!/usr/bin/env python3
"""Script to run SVD++ recommendation experiment."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.experiment import main

if __name__ == "__main__":
    main()
