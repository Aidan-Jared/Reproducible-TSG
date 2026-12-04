"""Multi-device JAX sharding, hardware resource telemetry, and batched sample generation utilities."""

import contextlib
import csv
import glob
import threading
import time
from datetime import datetime
from typing import Any

import jax
import jax.sharding as js
import psutil
import pynvml

pynvml.nvmlInit()
import jax.numpy as jnp
from equinox import filter_shard, filter_vmap
from jaxtyping import Array, PRNGKeyArray, PyTree


class Sharding:
    """1D data-parallel JAX device mesh helper for replicating models and sharding batches.

    Attributes:
        mesh: 1D `jax.sharding.Mesh` spanning all visible JAX devices along `axis`.
        data: `NamedSharding` partitioning the leading batch dimension across devices.
        rep: `NamedSharding` replicating parameters and state across all devices.
        n: Total number of JAX devices in the mesh.
    """

    def __init__(self, axis: str = "batch") -> None:
        """Initializes the 1D JAX device mesh and named sharding specifications.

        Args:
            axis: Mesh axis name used for batch-dimension partitioning (defaults to `"batch"`).
        """
        n = len(jax.devices())
        self.mesh = jax.make_mesh((n,), (axis,), axis_types=(js.AxisType.Auto,))
        self.data = js.NamedSharding(self.mesh, js.PartitionSpec(axis))
        self.rep = js.NamedSharding(self.mesh, js.PartitionSpec())
        self.n = n
        devs = list(self.mesh.devices.flat)
        print(
            f"training on {len(devs)}x {devs[0].platform} ({devs[0].device_kind}), ids={[d.id for d in devs]}"
        )

    def replicate(self, tree: PyTree) -> PyTree:
        """Replicates all array leaves in `tree` across every device in the mesh.

        Args:
            tree: Arbitrary PyTree of model parameters, optimizer states, or PRNG keys.

        Returns:
            Device-replicated PyTree.
        """
        return filter_shard(tree, self.rep)

    def batch(self, tree: PyTree) -> Array:
        """Shards the leading axis of array leaves in `tree` across the mesh devices.

        Args:
            tree: Batch array or PyTree whose leading dimension is divisible by `self.n`.

        Returns:
            Batch-sharded array or PyTree.
        """
        return filter_shard(tree, self.data)


MB = 1024**2


class ResourceMonitor:
    """Background daemon logger recording CPU, host RAM, NVIDIA GPU, and JAX allocator metrics to CSV.

    Supports context-manager usage (`with ResourceMonitor(...):`) and phase annotations
    (`with monitor.phase("train"):`) synchronized with `jax.profiler.TraceAnnotation`.

    Attributes:
        path: Output CSV file path.
        interval: Polling interval in seconds.
        profile_dir: Optional directory for writing JAX profiler traces.
    """

    def __init__(self, path="jax_usage.csv", interval=1.0, profile_dir=None) -> None:
        """Initializes the ResourceMonitor.

        Args:
            path: Destination CSV path for resource telemetry (defaults to `"jax_usage.csv"`).
            interval: Sampling period in seconds (defaults to `1.0`).
            profile_dir: Optional directory path enabling `jax.profiler` trace capture.
        """
        self.path = path
        self.interval = interval
        self.profile_dir = profile_dir
        self._label = ""
        self._stop = threading.Event()
        self._thread = None
        self._proc = psutil.Process()

    def mark(self, label: str) -> None:
        """Sets the current execution phase label attached to subsequent telemetry rows.

        Args:
            label: Phase name string (e.g., `"train"`, `"eval"`).
        """
        self._label = label

    @contextlib.contextmanager
    def phase(self, label: str) -> Any:
        """Context manager tagging telemetry rows and JAX profiler traces with `label`.

        Args:
            label: Execution phase identifier.
        """
        self.mark(label)
        ctx = jax.profiler.TraceAnnotation(label)
        with ctx:
            yield
        self.mark("")

    def start(self) -> "ResourceMonitor":
        """Opens the CSV log, optionally starts JAX tracing, and spawns the sampling thread.

        Returns:
            The active `ResourceMonitor` instance (`self`).
        """
        self._t0 = time.time()
        if self.profile_dir and jax is not None:
            jax.profiler.start_trace(self.profile_dir)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            [
                "timestamp",
                "elapsed_s",
                "label",
                "cpu_percent",
                "host_ram_used_mb",
                "process_rss_mb",
                "gpu_index",
                "gpu_util_percent",
                "gpu_mem_used_mb",
                "gpu_mem_total_mb",
                "gpu_temp_c",
                "gpu_power_w",
                "jax_bytes_in_use_mb",
                "jax_peak_bytes_mb",
            ]
        )
        psutil.cpu_percent(None)  # prime the counter
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Signals the background thread to stop, writes a final sample, and closes the CSV/trace."""
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()  # one final sample
        self._file.close()
        if self.profile_dir and jax is not None:
            jax.profiler.stop_trace()

    def __enter__(self) -> "ResourceMonitor":
        """Starts resource monitoring upon entering a `with` block."""
        return self.start()

    def __exit__(self, *exc) -> None:
        """Stops resource monitoring and flushes logs upon exiting a `with` block."""
        self.stop()

    # ---- internals --------------------------------------------------------
    def _run(self) -> None:
        """Background polling loop executed in a daemon thread."""
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def _jax_stats(self) -> dict[int, tuple[int, int]]:
        """Queries `(bytes_in_use, peak_bytes_in_use)` per accelerator from JAX device memory stats."""
        out = {}
        try:
            for i, d in enumerate(jax.local_devices()):
                if d.platform == "cpu":
                    continue
                s = d.memory_stats()  # None on CPU
                if s:
                    out[i] = (s.get("bytes_in_use", 0), s.get("peak_bytes_in_use", 0))
        except Exception:
            pass
        return out

    def _sample(self) -> None:
        """Collects one snapshot of host, NVML GPU, and JAX memory statistics and flushes to CSV."""
        now = time.time()
        base = [
            datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
            round(now - self._t0, 3),
            self._label,
            psutil.cpu_percent(None),
            round(psutil.virtual_memory().used / MB, 1),
            round(self._proc.memory_info().rss / MB, 1),
        ]
        jax_stats = self._jax_stats()

        rows = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = ""
            try:
                power = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)
            except Exception:
                power = ""
            used, peak = jax_stats.get(i, (None, None))
            rows.append(
                base
                + [
                    i,
                    util.gpu,
                    round(mem.used / MB, 1),
                    round(mem.total / MB, 1),
                    temp,
                    power,
                    "" if used is None else round(used / MB, 1),
                    "" if peak is None else round(peak / MB, 1),
                ]
            )
        if not rows:  # no NVML (CPU-only or non-NVIDIA): still log host + JAX stats
            rows.append(base + ["", "", "", "", "", "", "", ""])

        for r in rows:
            self._writer.writerow(r)
        self._file.flush()


def load_npy_glob(pattern: str, recursive: bool = False) -> Array:
    """Loads and stacks all `.npy` arrays matching a sorted glob pattern.

    Args:
        pattern: Glob pattern matching target `.npy` files.
        recursive: Whether `**` recursive directory matching is enabled.

    Returns:
        Stacked JAX array of shape `(num_files, ...)`.

    Raises:
        FileNotFoundError: If no files match `pattern`.
    """
    files = sorted(glob.glob(pattern, recursive=recursive))
    if not files:
        raise FileNotFoundError(f"No files match {pattern}")
    return jnp.asarray(jnp.stack([jnp.load(f) for f in files]))


@jax.tree_util.Partial(filter_vmap, in_axes=(None, 0, 0))
def _step(model, z: Array, key: PRNGKeyArray) -> Array:
    """Vectorized single-batch generative sampling pass across prior noise `z` and PRNG keys."""
    return model(z, key=key)


def generate(
    model, data: Array, *, key: PRNGKeyArray, batch_size: int | None = None
) -> Array:
    """Generates synthetic time-series samples matching the sample count of `data`.

    Draws initial latent/prior noise via `model.noise(key, len(data))` and runs `model`
    either in a single vectorized pass (`batch_size=None`) or in sequential chunks of `batch_size`.

    Args:
        model: Trained Equinox generative model implementing `.noise(key, n)` and `__call__(z, key=...)`.
        data: Reference dataset array whose leading dimension determines the number of samples.
        key: JAX PRNG key for prior noise and stochastic sampling steps.
        batch_size: Optional chunk size to bound peak device memory during sampling.

    Returns:
        Generated synthetic dataset array of shape `(len(data), seq_len, feat_dim)`.
    """
    z = model.noise(key, data.shape[0])
    sample_keys = jax.random.split(jax.random.fold_in(key, 1), data.shape[0])
    if batch_size is None:
        syn_data = _step(model, z, sample_keys)
    else:
        batches = []
        for i in range(0, z.shape[0], batch_size):
            batches.append(
                _step(model, z[i : i + batch_size], sample_keys[i : i + batch_size])
            )
        syn_data = jnp.concatenate(batches, axis=0)

    return syn_data
