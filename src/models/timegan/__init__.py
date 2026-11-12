import os
import sys

sys.path.insert(0, os.getcwd())

from .TimeGAN import TimeGAN
from .training_utils import train_TimeGAN

__all__ = ["TimeGAN", "train_TimeGAN"]
