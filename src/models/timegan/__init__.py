import os
import sys

sys.path.insert(0, os.getcwd())

from .training_utils import train_TimeGAN

__all__ = ["train_TimeGAN"]
