"""Hydra CLI entry point for orchestrating time-series synthetic data experiments.

Supports three execution modes configured via Hydra (`cfg.mode.name`):
    - `pseudo`: Runs STEB-style intensity-modulated pseudo-generators combining real
      training data and pre-generated synthetic data (`run_generators`).
    - `train`: Trains a generative time-series model, samples synthetic sequences, and
      persists both the generated `.npy` dataset and wall-clock timing metrics.
    - `evaluate`: Evaluates saved synthetic sample runs against the original training
      split across model-, feature-, and distance-based metrics and diagnostic plots.
"""

import glob
import json
import logging
import os
from time import time

import jax
import jax.numpy as jnp

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
logging.getLogger("orbax").setLevel(logging.WARNING)
logging.getLogger("jax").setLevel(logging.WARNING)
logging.getLogger("absl").setLevel(logging.WARNING)


import hydra
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf

from src.evaluate.evaluate import *
from src.utils import Dataset, generate, load_npy_glob


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Executes the configured time-series experiment workflow (`pseudo`, `train`, or `evaluate`).

    Resolves Hydra configuration dictionaries and dispatches to the active mode:
        - `pseudo`: Loads real training windows (`Dataset`) and pre-generated synthetic
          samples (`{root}/syn/{dataset}/{model}_{seed}.npy`) and invokes `cfg.mode._target_`.
        - `train`: Instantiates train/validation `Dataset` splits, trains the target model
          via `cfg.model._target_`, samples synthetic data with `generate`, and writes
          `{root}/syn/{dataset}/{name}_{seed}.npy` alongside `{cfg.save}_metrics.json`.
        - `evaluate`: Loads real training windows and matching synthetic `.npy` runs
          (either standard model outputs or `pseudo` intensity sweeps when `cfg.mode.kappa`
          is set), runs `evaluate`, and writes results to `{cfg.save}_evaluation.json`.

    Args:
        cfg: Hydra `DictConfig` specifying `dataset`, `model`, `checkpoint`, `mode`,
            `evaluate`, `seed`, and `save` paths.
    """
    print(OmegaConf.to_yaml(cfg, resolve=True))
    # convert config sections to plain dictionaries
    data = OmegaConf.to_container(cfg.dataset, resolve=True)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(data, dict)
    assert isinstance(model_cfg, dict)

    if cfg.mode.name == "pseudo":
        # initialise:
        mode = OmegaConf.to_container(cfg.mode, resolve=True)
        assert isinstance(mode, dict)
        # key = jax.random.PRNGKey(cfg.seed)
        train_fn = get_method(mode.pop("_target_"))

        name = model_cfg.pop("name")
        # load previously generated synthetic data + corresponding real training data
        print(f"generating psuedo data from {data['name']} and {name}")

        syn_dir = os.path.join(
            cfg.dataset.root,
            "syn",
            cfg.dataset.name,
            f"{cfg.model.name}_{cfg.seed}.npy",
        )
        X_syn = jnp.load(syn_dir)

        train_ds = Dataset(**data, split="train")
        mode["seed"] = cfg.seed
        mode["model"] = cfg.model.name
        mode["save"] = cfg.save

        train_fn(train_ds._data, X_syn, **mode)

    if cfg.mode.name == "train":
        # combine model and checkpoint configuration into one dictionary:
        checkpoint_cfg = OmegaConf.to_container(cfg.checkpoint, resolve=True)
        model_cfg.update(checkpoint_cfg)  # ty: ignore[no-matching-overload]

        # Loading train / validation subsets
        train_ds = Dataset(**data, split="train")  # ty: ignore[invalid-argument-type]
        valid_ds = Dataset(**data, split="valid")  # ty: ignore[invalid-argument-type]

        # split the seed key so training and generation use independent randomness
        key = jax.random.PRNGKey(cfg.seed)
        subkey1, subkey2 = jax.random.split(key)
        train_fn = get_method(model_cfg.pop("_target_"))

        name = model_cfg.pop("name")

        # devices = " ".join(str(d) for d in jax.devices())
        print(f"training {name}")

        # time the training run
        start = time()
        model = train_fn(train_ds, valid_ds, seed=cfg.seed, key=subkey1, **model_cfg)  # ty: ignore[invalid-argument-type]
        end = time()

        training_time = end - start

        # time sample generation
        start = time()
        syn_data = generate(
            model,
            train_ds._data,
            key=subkey2,
            batch_size=cfg.model.get("gen_batch_size"),
        )
        end = time()

        gen_time = end - start

        # lo, hi = train_ds.minmax
        # syn_data = syn_data * (hi - lo) + lo
        out_dir = os.path.join(cfg.dataset.root, "syn", cfg.dataset.name)
        os.makedirs(out_dir, exist_ok=True)
        jnp.save(
            os.path.join(out_dir, f"{name}_{cfg.seed}.npy"),
            jnp.asarray(syn_data),
        )

        time_data = {"train time": training_time, "gen time": gen_time}

        os.makedirs("/".join(cfg.save.split("/")[:-1]), exist_ok=True)

        with open(cfg.save + "_metrics.json", "w") as f:
            json.dump(time_data, f)

    if cfg.mode.name == "evaluate":
        # load original training data and prev. generated synthetic samples
        data_dir = os.path.join(
            cfg.dataset.root, "ori", cfg.dataset.name, f"{cfg.dataset.name}_train.npy"
        )
        X = jnp.load(data_dir)
        if cfg.mode.kappa is None:
            syn_dir = os.path.join(
                cfg.mode.root,
                # "syn",
                cfg.dataset.name,
                cfg.model.name.lower(),
                f"{cfg.model.name}_*.npy",
            )
        else:
            syn_dir = os.path.join(
                cfg.dataset.root,
                "syn",
                cfg.dataset.name,
                "pseudo",
                f"{cfg.model.name}_k_{cfg.evaluate.kapps}_*.npy",
            )
        X_syn = load_npy_glob(syn_dir)
        results = evaluate(X, X_syn, seed=cfg.seed, **cfg.mode)
        results["synthetic_files"] = [
            os.path.basename(path) for path in sorted(glob.glob(syn_dir))
        ]

        evaluation_path = cfg.save + "_evaluation.json"
        os.makedirs(os.path.dirname(evaluation_path) or ".", exist_ok=True)

        with open(evaluation_path, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
