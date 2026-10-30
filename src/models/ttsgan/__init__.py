import os
import sys

sys.path.insert(0, os.getcwd())

from .training_utils import train_TTSGAN

__all__ = ["train_TimeGAN"]
