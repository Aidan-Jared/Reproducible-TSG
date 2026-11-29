import contextlib
import csv
import glob
import threading
import time
from datetime import datetime

import jax
import jax.sharding as js
import psutil
import pynvml

pynvml.nvmlInit()
import jax.numpy as jnp
from equinox import filter_shard, filter_vmap
from jaxtyping import Array, PRNGKeyArray

# from models import TTSGAN, TimeGAN, TimeVAE


class Sharding:
    def __init__(self, axis: str = "batch"):
        n = len(jax.devices())
        self.mesh = jax.make_mesh((n,), (axis,), axis_types=(js.AxisType.Auto,))
        self.data = js.NamedSharding(self.mesh, js.PartitionSpec(axis))
        self.rep = js.NamedSharding(self.mesh, js.PartitionSpec())
        self.n = n
        devs = list(self.mesh.devices.flat)
        print(
            f"training on {len(devs)}x {devs[0].platform} ({devs[0].device_kind}), ids={[d.id for d in devs]}"
        )

    def replicate(self, tree):
        return filter_shard(tree, self.rep)

    def batch(self, tree):
        return filter_shard(tree, self.data)


MB = 1024**2


class ResourceMonitor:
    def __init__(self, path="jax_usage.csv", interval=1.0, profile_dir=None):
        self.path = path
        self.interval = interval
        self.profile_dir = profile_dir
        self._label = ""
        self._stop = threading.Event()
        self._thread = None
        self._proc = psutil.Process()

    def mark(self, label):
        self._label = label

    @contextlib.contextmanager
    def phase(self, label):
        self.mark(label)
        ctx = jax.profiler.TraceAnnotation(label)
        with ctx:
            yield
        self.mark("")

    def start(self):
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

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()  # one final sample
        self._file.close()
        if self.profile_dir and jax is not None:
            jax.profiler.stop_trace()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---- internals --------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def _jax_stats(self):
        """Return {gpu_index: (bytes_in_use, peak_bytes)} from JAX's allocator."""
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

    def _sample(self):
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

def load_npy_glob(pattern, recursive=False):
    files = sorted(glob.glob(pattern, recursive=recursive))
    if not files:
        raise FileNotFoundError(f"No files match {pattern}")
    return jnp.asarray(jnp.stack([jnp.load(f) for f in files]))

@jax.tree_util.Partial(filter_vmap, in_axes=(None, 0, 0))
def _step(model, z: Array, key: PRNGKeyArray) -> Array:
    return model(z, key=key)


def generate(model, data: Array, *, key: PRNGKeyArray, batch_size: int | None = None) -> Array:
    z = model.noise(key, data.shape[0])
    sample_keys = jax.random.split(jax.random.fold_in(key, 1), data.shape[0])
    if batch_size is None:
        syn_data = _step(model, z, sample_keys)
    else:
        batches = []
        for i in range(0, z.shape[0], batch_size):
            batches.append(_step(model, z[i: i + batch_size], sample_keys[i: i + batch_size]))
        syn_data = jnp.concatenate(batches, axis=0)

    return syn_data
