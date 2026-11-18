# todo
import os
import sys

sys.path.insert(0, os.getcwd())

from .justcopy import train_justcopy

__all__ = ["train_justcopy"]
