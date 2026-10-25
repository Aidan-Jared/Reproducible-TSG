import argparse

import jax
import jax.numpy as jnp

from src.evaluate.evaluate import *
from src.utils import Dataset, dataloader
from src.utils.data import datasets

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode", type=str, default="evaluate", choices=["evaluate", "train"]
)
parser.add_argument(
    "--dataset", type=str, default="dodgers_loop", choices=datasets.keys()
)

parser.add_argument("--model", type=str, default="TimeGAN")

parser.add_argument("--seed", type=int, default=0)

args = parser.parse_args()


def main():
    dataset = Dataset(name=args.dataset)
    if args.mode == "train":
        print("not implimented yet")
        return


if __name__ == "__main__":
    main()
