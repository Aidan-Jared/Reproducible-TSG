import os

import hydra
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from src.utils import load_npy_glob


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:

    syn_dir = os.path.join(
        cfg.dataset.root,
        "syn",
        cfg.dataset.name,
        f"{cfg.psuedo.name}_seed_*.npy",
    )
    X_syn = load_npy_glob(syn_dir)

if __name__ == "__main__":
    main()
