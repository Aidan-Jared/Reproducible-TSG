import os

import equinox as eqx
import orbax.checkpoint as ocp
from grain import DatasetIterator
from grain.checkpoint import CheckpointRestore, CheckpointSave
from jaxtyping import PRNGKeyArray, PyTree
from orbax.checkpoint import CheckpointManager


def make_manager(path: str, every: int = 1000, keep: int = 3) -> CheckpointManager:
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
    mgr.save(
        step,
        force=force,
        args=ocp.args.Composite(
            state=ocp.args.StandardSave(
                eqx.filter(
                    kwargs.update(dict(models=models, opt=opt, key=key)), eqx.is_array
                )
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
    step = mgr.latest_step()
    if step is None:
        return template, 0, it, dict()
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
