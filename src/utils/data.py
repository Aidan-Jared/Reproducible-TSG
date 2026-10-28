import gzip
import io
import os
import zipfile

import grain
import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import polars.selectors as cs
import requests
from fontTools.misc.plistlib import Data
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import arff
from tqdm import tqdm

datasets = {
    "dodgers_loop": {
        "path": "https://archive.ics.uci.edu/static/public/157/dodgers+loop+sensor.zip",
        "seq_length": 16,
    },
    "stock_short": {
        "path": "https://github.com/jsyoon0823/TimeGAN/raw/refs/heads/master/data/stock_data.csv",
        "seq_length": 24,
    },
    "stock_long": {
        "path": "https://github.com/jsyoon0823/TimeGAN/raw/refs/heads/master/data/stock_data.csv",
        "seq_length": 128,
    },
    "exchange": {
        "path": "https://github.com/laiguokun/multivariate-time-series-data/raw/refs/heads/master/exchange_rate/exchange_rate.txt.gz",
        "seq_length": 128,
    },
    "energy_short": {
        "path": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "seq_length": 24,
    },
    "energy_long": {
        "path": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "seq_length": 25,
    },
    "eeg": {
        "path": "https://archive.ics.uci.edu/static/public/264/eeg+eye+state.zip",
        "seq_length": 128,
    },
    "hapt": {
        "path": "https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
        "seq_length": 128,
    },
}


def _read_dodgers(path: str) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower() == "dodgers.data")
        df = pl.read_csv(io.BytesIO(z.read(name)), has_header=False)

    return (
        df.select(
            pl.when(pl.last() == -1)
            .then(None)
            .otherwise(pl.last())
            .cast(pl.Float32)
            .interpolate()
            .alias("count")
        )
        .drop_nulls()
        .to_numpy()
        .astype(np.float32)
    )


def _read_stock(path: str) -> np.ndarray:
    return pl.read_csv(path).select(cs.numeric()).to_numpy().astype(np.float32)


def _read_exchange(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        df = pl.read_csv(io.BytesIO(f.read()), has_header=False)
    return df.to_numpy().astype(np.float32)


def _read_energy(path: str) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("energydata_complete.csv"))
        df = pl.read_csv(io.BytesIO(z.read(name)))
    return df.select(cs.numeric()).to_numpy().astype(np.float32)


def _read_eeg(path: str) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".arff"))
        text = z.read(name).decode("utf-8")
    data, _meta = arff.loadarff(io.StringIO(text))
    cols = [c for c in data.dtype.names if c.lower != "eyedetection"]
    return np.stack([data[c] for c in cols], axis=1).astype(np.float32)


def _read_hapt(path: str) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower() == "Train/X_train.txt")
        df = pl.read_csv(io.BytesIO(z.read(name)), has_header=False, separator=" ")
    return df.select(cs.all() - cs.by_index(0)).to_numpy().astype(np.float32)


READERS = {
    "dodgers_loop": _read_dodgers,
    "stock_short": _read_stock,
    "stock_long": _read_stock,
    "exchange": _read_exchange,
    "energy_short": _read_energy,
    "energy_long": _read_energy,
    "eeg": _read_eeg,
    "hapt": _read_hapt,
}


class Dataset(grain.sources.RandomAccessDataSource):
    def __init__(
        self,
        data: jnp.ndarray | None = None,
        name: str | None = None,
        root: str = "./data",
        train: bool = True,
        train_frac: float = 0.7,
    ):
        if name is None and data is None:
            raise ValueError("must provide dataset name or data array")
        if name is not None and data is not None:
            raise ValueError("must only provide dataset name or data array")

        if name is not None:
            self.name, self.root, self.train, self.train_frac = (
                name,
                root,
                train,
                train_frac,
            )

            if not os.path.isfile(self.raw_path):
                self.download()
            if not self._processed_exists():
                self.preprocess()
            self._data = jnp.load(self.train_path if train else self.valid_path)
        if data is not None:
            self._data = data

    def __getitem__(self, index):
        return self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    @property
    def url(self) -> str:
        return datasets[self.name]["path"]

    @property
    def seq_length(self) -> int:
        return datasets[self.name]["seq_length"]

    @property
    def raw_path(self) -> str:
        return os.path.join(self.root, "raw", os.path.basename(self.url))

    @property
    def out_dir(self) -> str:
        return os.path.join(self.root, "ori", self.name)

    @property
    def train_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.name}_train.npy")

    @property
    def valid_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.name}_valid.npy")

    @property
    def stats_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.name}_minmax.npy")

    def _processed_exists(self) -> bool:
        return os.path.isfile(self.train_path) and os.path.isfile(self.valid_path)

    def download(self):
        os.makedirs(os.path.dirname(self.raw_path), exist_ok=True)
        tmp = self.raw_path + ".part"
        r = requests.get(self.url, stream=True, timeout=30)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with (
            open(tmp, "wb") as f,
            tqdm(
                total=total, unit="B", unit_scale=True, desc=f"Downloading {self.name}"
            ) as bar,
        ):
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        os.replace(tmp, self.raw_path)

    def preprocess(self):
        if self.name not in READERS:
            raise NotImplementedError(f"No reader for '{self.name}'")
        series = READERS[self.name](self.raw_path)  # (T, F)

        split = int(len(series) * self.train_frac)
        train, valid = series[:split], series[split:]

        lo, hi = train.min(0), train.max(0)
        norm = lambda x: (x - lo) / (hi - lo + 1e-7)

        def windows(x):
            w = sliding_window_view(norm(x), self.seq_length, axis=0)
            return np.ascontiguousarray(w.transpose(0, 2, 1))

        os.makedirs(self.out_dir, exist_ok=True)

        def save(path, arr):
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, path)

        save(self.stats_path, np.stack([lo, hi]))
        save(self.train_path, windows(train))
        save(self.valid_path, windows(valid))


def dataloader(
    source: Dataset,
    num_epochs: int | None = None,
    batch_size: int = 16,
    seed: int | None = 0,
):
    ds = grain.MapDataset.source(source)
    if seed is not None:
        ds = ds.shuffle(seed=seed)
    ds = (
        ds.repeat(num_epochs=num_epochs)
        .batch(batch_size=batch_size, drop_remainder=True)
        .to_iter_dataset()
    )

    devices = jax.devices()
    if len(devices) > 1:
        mesh = jax.sharding.Mesh(np.array(devices), axis_names=("data",))
        d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    else:
        d = devices[0]

    return grain.experimental.device_put(
        ds=ds, device=d, cpu_buffer_size=4, device_buffer_size=2
    )


def load_syn_data(
    name: str,
    seed: int,
) -> Dataset:
    path = f"./data/syn/{name}_seed_{seed}.npy"
    return Dataset(data=jnp.load(path))
