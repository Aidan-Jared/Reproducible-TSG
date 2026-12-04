"""Orbax and Grain checkpoint management utilities for saving and restoring training state.

Provides helpers to configure an `orbax.checkpoint.CheckpointManager` (`make_manager`) and
atomically persist or restore composite training snapshots containing Equinox model parameters,
Optax optimizer states, JAX PRNG keys, JSON metadata, and Grain `DatasetIterator` state.
"""

import os

import equinox as eqx
import orbax.checkpoint as ocp
from grain import DatasetIterator
from grain.checkpoint import CheckpointRestore, CheckpointSave
from jaxtyping import PRNGKeyArray, PyTree
from orbax.checkpoint import CheckpointManager


def make_manager(path: str, every: int = 1000, keep: int = 3) -> CheckpointManager:
    """Creates an Orbax `CheckpointManager` configured with periodic saving and retention limits.

    Args:
        path: Directory path where checkpoint subdirectories are stored (resolved to an absolute path).
        every: Step interval between automatic checkpoint saves (`save_interval_steps`).
        keep: Maximum number of most recent checkpoints to retain (`max_to_keep`).

    Returns:
        Configured `orbax.checkpoint.CheckpointManager` instance.
    """
    opts = ocp.CheckpointManagerOptions(
        save_interval_steps=every, max_to_keep=keep, create=True
    )
    return ocp.CheckpointManager(os.path.abspath(path), options=opts)


def save(
    mgr: CheckpointManager,
    step: int,
    models: eqx.Module,
    opt: PyTree,
    key: PRNGKeyArray,
    it: DatasetIterator,
    done: bool = False,
    force: bool = False,
    **kwargs,
) -> None:
    """Saves a composite checkpoint of models, optimizer state, PRNG key, metadata, and data iterator.

    Filters array leaves from `models`, `opt`, and `key` via `eqx.filter(..., eqx.is_array)`
    and writes them alongside JSON metadata and Grain iterator state under `step`.

    Args:
        mgr: Active `CheckpointManager` handling checkpoint scheduling and retention.
        step: Current training step number used as the checkpoint identifier.
        models: Equinox module or tuple/PyTree of modules to persist.
        opt: Optax optimizer state (or tuple of optimizer/EMA states).
        key: Current JAX PRNG key.
        it: Active Grain `DatasetIterator` whose cursor position is checkpointed.
        done: Boolean flag indicating whether training has completed.
        force: If `True`, forces a save regardless of `save_interval_steps`.
        **kwargs: Additional JSON-serializable metadata entries stored in the `"meta"` handler.
    """
    mgr.save(
        step,
        force=force,
        args=ocp.args.Composite(
            state=ocp.args.StandardSave(
                eqx.filter(dict(models=models, opt=opt, key=key), eqx.is_array)
            ),
            meta=ocp.args.JsonSave(dict(done=done, **kwargs)),
            data=CheckpointSave(it),
        ),
    )


def restore(
    mgr: CheckpointManager,
    template: PyTree,
    it: DatasetIterator,
) -> tuple[PyTree, int, DatasetIterator, dict]:
    """Restores the latest composite checkpoint from `mgr` into `template` and `it`.

    If no checkpoints exist in `mgr`, returns `(template, 0, it, {})` unchanged.

    Args:
        mgr: `CheckpointManager` pointing to the checkpoint directory.
        template: PyTree matching the structure of `dict(models=..., opt=..., key=...)`
            used to supply array shapes/dtypes and static non-array leaves.
        it: Initialized Grain `DatasetIterator` into which saved iterator state is restored.

    Returns:
        A 4-tuple `(state, step, data_iterator, meta)` containing the recombined PyTree state,
        the restored step number (`0` if none found), the restored `DatasetIterator`, and the
        saved metadata dictionary.
    """
    step = mgr.latest_step()
    if step is None:
        return template, 0, it, {}
    arrays, static = eqx.partition(template, eqx.is_array)
    out = mgr.restore(
        step,
        args=ocp.args.Composite(
            state=ocp.args.StandardRestore(arrays),
            meta=ocp.args.JsonRestore(),
            data=CheckpointRestore(it),
        ),
    )
    state = eqx.combine(out["state"], static)
    return state, step, out["data"], out["meta"]
