import os

import grain
import jax
import jax.numpy as jnp
from jaxtyping import Array
from numpy import array
from pyprojroot import here


class Dataset(grain.sources.RandomAccessDataSource):
    def __init__(self, dataset: str | Array | dict, train: bool = True):
        if type(dataset) == "str":
            dir = os.path.dirname(os.path.realpath(__file__))
            data_dir = os.path.join(dir, "../data/")
            data = os.path.join(data_dir, "ori/")
            if train:
                path = f"{data}{dataset}/{dataset}_train.npy"
            else:
                path = f"{data}{dataset}/{dataset}_valid.npy"
            self._data = jnp.load(path)
        elif type(dataset) == jnp.array:
            self._data = dataset

    def __getitem__(self, index):
        return jax.tree_util.tree_map(lambda a: a[index], self._data)

    def __len__(self):
        return len(jax.tree_util.tree_leaves(self._data)[0])


def dataloader(
    data: str | Array | dict,
    train: bool = True,
    num_epochs: int | None = None,
    batch_size: int = 16,
    seed: int | None = 0,
):
    source = Dataset(data, train=train)
    ds = grain.MapDataset.source(source)
    if seed is None:
        ds = (
            ds.repeat(num_epochs=num_epochs)
            .batch(batch_size=batch_size, drop_remainder=True)
            .to_iter_dataset()
        )
    else:
        ds = (
            ds.shuffle(seed=seed)
            .repeat(num_epochs=num_epochs)
            .batch(batch_size=batch_size, drop_remainder=True)
            .to_iter_dataset()
        )

    devices = jax.devices()
    if len(devices) > 1:
        mesh = jax.sharding.Mesh(array(devices), axis_names=("data",))
        d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    else:
        d = devices[0]

    return grain.experimental.device_put(
        ds=ds,
        device=d,
        cpu_buffer_size=4,
        device_buffer_size=2,
    )


def load(
    dataset: int, type: str = "real", model: str | None = None
) -> tuple[Array, Array] | Array | None:

    assert type in {"real", "syn", "synthetic", "generated"}

    if type == "real":
        path = next(here("data").glob(f"D{dataset}/D{dataset}*train.npy"))
        train = jnp.load(str(path))

        path = next(here("data").glob(f"D{dataset}/D{dataset}*valid.npy"))

        valid = jnp.load(str(path))
        return train, valid

    if type in {"syn", "synthetic", "generated"}:
        assert model is not None, "must provide model"
        path = next(here("data").glob(f"D{dataset}/syn/{model}.npy"))
        return jnp.load(path)
