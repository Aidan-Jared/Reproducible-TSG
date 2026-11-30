"""
data.py: handles dataset loading and preparation for time-series models. 
To do this, it provides dataset-specific readers for parsing raw data, preprocessing routines for creating time-series windows, 
and grain-based data loading. 
"""

import gzip
import io
import os
import zipfile

import grain
import jax.numpy as jnp
import numpy as np
import polars as pl
import polars.selectors as cs
import requests
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import arff
from tqdm import tqdm

from .utils import Sharding

"""
RAW FILE READERS: 
each function / reader takes the path to a raw download and returns a float32 array of 
shape (time, features). Readers handle format quirks (zip/gzip/arff) and select only the 
columns that should be modelled.
"""

def _read_dodgers(path: str) -> np.ndarray:
    """Reads / interpolates Dodgers Loop dataset.
    
    Args:
        path: Path to the compressed dataset file.
 
    Returns:
        Array containing the interpolated traffic count observations.
    """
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
    """Reads numeric features from a stock market dataset."""
    return pl.read_csv(path).select(cs.numeric()).to_numpy().astype(np.float32)


def _read_exchange(path: str) -> np.ndarray:
    """Reads the compressed exchange rate dataset."""
    with gzip.open(path, "rb") as f:
        df = pl.read_csv(io.BytesIO(f.read()), has_header=False)
    return df.to_numpy().astype(np.float32)


def _read_energy(path: str) -> np.ndarray:
    """Reads numeric features from the household energy dataset."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("energydata_complete.csv"))
        df = pl.read_csv(io.BytesIO(z.read(name)))
    df = df.drop("date")
    return df.select([
        (pl.col(column).str.strip_chars() if dtype == pl.String
         else pl.col(column)).cast(pl.Float32, strict=True)
        for column, dtype in df.schema.items()
    ]).to_numpy()


def _read_eeg(path: str) -> np.ndarray:
    """Reads EEG measurements, excluding the eye detection target."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".arff"))
        text = z.read(name).decode("utf-8")
    data, _meta = arff.loadarff(io.StringIO(text))
    cols = [c for c in data.dtype.names if c.lower() != "eyedetection"]
    return np.stack([data[c] for c in cols], axis=1).astype(np.float32)


def _read_hapt(path: str) -> np.ndarray:
    """Read HAPT sensor measurements, excluding the first column."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower() == "Train/X_train.txt")
        df = pl.read_csv(io.BytesIO(z.read(name)), has_header=False, separator=" ")
    return df.select(cs.all() - cs.by_index(0)).to_numpy().astype(np.float32)


def _read_air(path: str) -> np.ndarray:
    """Reads selected air quality measurements from a monitoring station."""
    selected_columns = [
        "PM25_Concentration",
        "PM10_Concentration",
        "NO2_Concentration",
        "CO_Concentration",
        "O3_Concentration",
        "SO2_Concentration"
    ]
    selected_station = "031003"

    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower() == "data/airquality.csv")
        df = pl.read_csv(
            io.BytesIO(z.read(name)),
            null_values="NULL",
            infer_schema_length=None,
            schema_overrides={"station_id": pl.String},
        )

    df = df.filter(
        pl.col("station_id") == selected_station
    ).with_columns(
        pl.col("time").str.to_datetime("%Y-%m-%d %H:%M:%S")
    ).sort("time").select(["time"] + selected_columns)

    if df.is_empty():
        raise ValueError(f"No rows for station {selected_station}")
    if df["time"].n_unique() != df.height:
        raise ValueError("Duplicate timestamps for station")

    # OPTIONAL: 
    # insert the missing hourly rows (all null) so we have hourly intervals
    # comment in if you want this regularisation, otherwise we're retaining the original observations
    #df = df.upsample(time_column="time", every="1h")

    data = df.select(selected_columns).to_numpy().astype(np.float32)
    return data


def _read_boiler(path: str) -> np.ndarray:
    """Reads selected boiler measurements and validate their values.

    Raises:
        ValueError: If the dataset contains non-finite values."""
    df = pl.read_csv(path)

    selected_columns = [ # switched to a list for readability
        "Steam Pressure", # steam pressure was excluded in the 'existing' branch but I believe it should be included. it has low correlation with main header.
        "Steam Pressure_Main Header",
        "outdoor temperature",
        "Temperature_Concentrated Water",
        "Temperature_Exhaust Gas",
        "Volume_Feed water_delta",
        "Temperature_Feed water",
        "Temperature_Tube Wall",
        "Damper Angle",
        "Temperature_Scale",
        "Temperature_External",
        "Input Status"
    ]

    data = (
        df.select(selected_columns)
        .select(cs.numeric())
        .to_numpy()
        .astype(np.float32)
    )

    if not np.isfinite(data).all():
        raise ValueError("Boiler dataset contains NaN or infinite values")
    return data



READERS = {
    "dodgers_loop": _read_dodgers,
    "stock_short": _read_stock,
    "stock_long": _read_stock,
    "exchange": _read_exchange,
    "energy_short": _read_energy,
    "energy_long": _read_energy,
    "eeg": _read_eeg,
    "eeg_short": _read_eeg,
    "eeg_long": _read_eeg,
    "hapt": _read_hapt,
    "air": _read_air,
    "boiler": _read_boiler,
}


def prepare_dataset(
    name: str,
    root: str,
    url: str,
    seq_length: int,
    train_frac: float,
    valid_frac: float,
    drop_nonfinite: bool = False, # True: raise on inf, nan-safe scaling, drop non-finite windows. False: original behaviour
) -> None:
    """Create train, validation, and test window subsets.
 
    Args:
        name: Dataset identifier used to select the reader and name output files.
        root: Root directory containing raw and processed datasets.
        url: URL of the original dataset.
        seq_length: Number of time steps in each sliding window.
        train_frac: Fraction of observations allocated to training.
        valid_frac: Fraction of observations allocated to validation.
        drop_nonfinite: Whether to reject infinite values and discard windows
            containing NaN values.
 
    Raises:
        ValueError: If a feature contains only NaN values in the full series
            or has no finite observations in the training subset.
        ValueError: If the series contains infinite values and
            ``drop_nonfinite`` is enabled.
    """

    raw_path = os.path.join(root, "raw", os.path.basename(url))

    series = READERS[name](raw_path)

    if drop_nonfinite: # handle NaN and inf values prior to split
        if np.isnan(series).all(axis=0).any():
            raise ValueError("A column is entirely NaN")
        if np.isinf(series).any():
            raise ValueError("Series contains infinite values")

    train_end = int(len(series) * train_frac)
    valid_end = int(len(series) * (train_frac + valid_frac))

    portions = {
        "train": series[:train_end],
        "valid": series[train_end:valid_end],
        "test": series[valid_end:],
    }

    """Scale everything on the training dataset."""
    if drop_nonfinite:
        if not np.isfinite(portions["train"]).any(axis=0).all():
            raise ValueError("A training feature has no finite observations")
        lo = np.nanmin(portions["train"], axis=0)
        hi = np.nanmax(portions["train"], axis=0)
    else: 
        lo = (portions["train"].min(axis=0))
        hi = (portions["train"].max(axis=0))

    def windows(part: np.ndarray) -> np.ndarray:
        scaled = (part - lo) / (hi - lo + 1e-7)
        result = sliding_window_view(scaled, seq_length, axis=0)
        result = np.ascontiguousarray(result.transpose(0, 2, 1))
        if not drop_nonfinite:
            return result
        keep = np.isfinite(result).all(axis=(1, 2)) # drop a window touching a non-finite entry
        if not keep.all():
            print(f"{name}: dropped {(~keep).sum()}/{len(keep)} windows with NaNs")
        return result[keep]

    out_dir = os.path.join(root, "ori", name)
    os.makedirs(out_dir, exist_ok=True)

    def save(path: str, array: np.ndarray) -> None:
        tmp = path + ".part"
        with open(tmp, "wb") as file:
            np.save(file, array)
        os.replace(tmp, path)

    save(os.path.join(out_dir, f"{name}_minmax.npy"), np.stack([lo, hi]))
    for split, part in portions.items():
        save(os.path.join(out_dir, f"{name}_{split}.npy"), windows(part))


class Dataset(grain.sources.RandomAccessDataSource):
    """Random-access dataset for time-series samples.
 
    Loads a preprocessed dataset split and its associated scaling parameters,
    or accepts an existing array of samples.
    """
    def __init__(
        self,
        data: jnp.ndarray | None = None,
        name: str | None = None,
        root: str = "./data",
        url: str | None = None,
        seq_length: int | None = None,
        split: str = "train",
    ):
        if name is None and data is None:
            raise ValueError("must provide dataset name or data array")
        if name is not None and data is not None:
            raise ValueError("must only provide dataset name or data array")

        self.url = url
        self.seq_length = seq_length
        if name is not None:
            self.name = name
            self.root = root

            paths = {
                "train": self.train_path,
                "valid": self.valid_path,
                "test": self.test_path,
            }
            minmax_path = self.stats_path

            if not os.path.isfile(self.raw_path) and not (
                    os.path.isfile(paths[split]) and os.path.isfile(minmax_path)
            ):
                self.download()

            self._data = jnp.load(paths[split])
            self.lo, self.hi = jnp.load(minmax_path)
        if data is not None:
            self._data = data

    def __getitem__(self, index):
        return self._data[index]

    def __len__(self) -> int:
        return len(self._data)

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
    def test_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.name}_test.npy")

    @property
    def stats_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.name}_minmax.npy")

    @property
    def minmax(self) -> tuple[int | float | np.ndarray, int | float | np.ndarray]:
        return self.lo, self.hi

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


def dataloader(
    source: Dataset,
    num_epochs: int | None = None,
    batch_size: int = 16,
    seed: int | None = 0,
    repeat: bool = False,
    shard: Sharding | None = None,
):
    """
    Creates Grain data pipeline for batching and device placement. 
 
        Args: 
            source: Dataset to iterate over.
            num_epochs: Number of passes when `repeat` is True (None = repeat forever).
            batch_size: Samples per batch; a trailing partial batch is dropped.
            seed: Shuffle seed; None disables shuffling.
            repeat: Whether to loop over the data.
            shard: Device sharding for batches; defaults to `Sharding()`.
    """
    if shard is None:
        shard = Sharding()
    ds = grain.MapDataset.source(source)
    if seed is not None:
        ds = ds.shuffle(seed=seed)
    if repeat:
        ds = ds.repeat(num_epochs=num_epochs)
    ds = ds.batch(batch_size=batch_size, drop_remainder=True).to_iter_dataset()

    return grain.experimental.device_put(
        ds=ds, device=shard.data, cpu_buffer_size=4, device_buffer_size=2
    )


def load_syn_data(
    name: str,
    seed: int,
) -> Dataset: # Load pre-generated synthetic samples for 'name' and a given seed
    path = f"./data/syn/{name}_seed_{seed}.npy"
    return Dataset(data=jnp.load(path))
