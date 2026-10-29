import os
import sys

sys.path.insert(0, os.getcwd())

from .run_generators import run_generators

__all__ = ["run_generators"]
