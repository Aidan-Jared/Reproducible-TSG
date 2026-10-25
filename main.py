import jax
import jax.numpy as jnp
from src.evaluate.evaluate import *
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode", type=str, default="evaluate", choices=["evaluate", "train"]
)
parser.add_argument("--dataset", type=int, default=1, choices=list(range(1, 9)))

parser.add_argument("--model", type=str, default="TimeGAN")

parser.add_argument("--seed", type=int, default=0)

args = parser.parse_args()


def main():
    if args.mode == "train":
        print("not implimented yet")
        return


if __name__ == "__main__":
    main()
