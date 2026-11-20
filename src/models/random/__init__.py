# todo
import os
import sys

sys.path.insert(0, os.getcwd())

from .random import train_random

__all__ = ["train_random"]
