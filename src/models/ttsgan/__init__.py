import os
import sys

sys.path.insert(0, os.getcwd())

from .training_utils import train_TTSGAN
from .TTSGAN import Generator

__all__ = ["Generator", "train_TTSGAN"]
