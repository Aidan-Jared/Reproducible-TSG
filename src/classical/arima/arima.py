import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray
from scipy.special import inv_boxcox
from scipy.stats import boxcox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults
from statsmodels.tsa.stattools import kpss
from threadpoolctl import threadpool_limits

from src.utils import Dataset

TRENDS = {0: ("n", "c"), 1: ("n", "t"), 2: ("n",)}


def windows_to_series(windows: np.ndarray) -> np.ndarray:
    series = np.concatenate([windows[0], windows[1:, -1]])
    assert np.allclose(windows[-1], series[-windows.shape[1] :])
    return series


def n_diffs(x: np.ndarray, max_d: int = 2, alpha: float = 0.05) -> int:
    for d in range(max_d):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            p_value = kpss(np.diff(x, n=d), regression="c", nlags="auto")[1]
        if p_value >= alpha:
            return d
    return max_d


def _fit(x: np.ndarray, order: tuple[int, int, int], trend: str) -> ARIMAResults | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = ARIMA(x, order=order, trend=trend).fit()
        except (np.linalg.LinAlgError, ValueError):
            return None
    converged = res.mle_retvals is None or res.mle_retvals.get("converged", True)
    return res if converged and np.isfinite(res.bic) else None


def auto_arima(x: np.ndarray, max_p: int, max_q: int) -> ARIMAResults:
    d = n_diffs(x)
    grid = [
        ((p, d, q), trend)
        for p, q in itertools.product(range(max_p + 1), range(max_q + 1))
        for trend in TRENDS[d]
    ]
    # multithreaded BLAS on these tiny matrices is several times slower than single-threaded
    with threadpool_limits(1):
        fits = [f for order, trend in grid if (f := _fit(x, order, trend)) is not None]
    assert fits, "no ARIMA candidate converged"
    return min(fits, key=lambda f: f.bic)


class ChannelModel:
    def __init__(self, raw: np.ndarray, max_p: int, max_q: int):
        self.lmbda = boxcox(raw)[1] if raw.min() > 0 else 1.0
        self.mean = raw.mean()
        self.res = auto_arima(self.transform(raw), max_p, max_q)
        assert np.allclose(self.inverse(self.transform(raw)), raw, rtol=1e-4)

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return boxcox(raw, self.lmbda) if self.lmbda != 1.0 else raw

    def inverse(self, y: np.ndarray) -> np.ndarray:
        if self.lmbda == 1.0:
            return y
        # inv_boxcox is only defined for lmbda * y + 1 > 0; simulated paths can leave that domain
        bound = -1.0 / self.lmbda
        eps = 1e-6 * abs(bound)
        y = np.maximum(y, bound + eps) if self.lmbda > 0 else np.minimum(y, bound - eps)
        return inv_boxcox(y, self.lmbda)

    def simulate(
        self, anchors: np.ndarray, length: int, rng: np.random.Generator
    ) -> np.ndarray:
        paths = np.empty((len(anchors), length))
        for i, t in enumerate(anchors):
            sim = self.res.simulate(length, anchor=int(t), rng=rng)
            paths[i] = self.inverse(np.asarray(sim))
        return paths

    def simulate_from_mean(
        self, n: int, length: int, rng: np.random.Generator
    ) -> np.ndarray:
        # a constant history makes all lagged differences and innovations zero, so every path starts at the mean
        history = np.full(64, self.transform(np.array([self.mean]))[0])
        sim = self.res.apply(history).simulate(
            length, anchor="end", repetitions=n, rng=rng
        )
        return self.inverse(np.asarray(sim).reshape(length, n).T)

    def describe(self) -> str:
        p, d, q = self.res.model.order
        return f"ARIMA({p},{d},{q}) trend={self.res.model.trend} lambda={self.lmbda:.3f} BIC={self.res.bic:.1f}"


class ARIMAGenerator:
    def __init__(
        self,
        windows: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        max_p: int,
        max_q: int,
        start: str,
    ):
        assert start in ("anchor", "mean")
        self.start = start
        self.seq_len = windows.shape[1]
        self.lo, self.hi = lo, hi
        raw = windows_to_series(windows) * (hi - lo + 1e-7) + lo
        self.T = raw.shape[0]
        self.channels = []
        for c in range(raw.shape[1]):
            self.channels.append(ChannelModel(raw[:, c], max_p, max_q))
            print(f"channel {c}: {self.channels[-1].describe()}")

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        seed = int(jax.random.randint(key, (), 0, np.iinfo(np.int32).max))
        rng = np.random.default_rng(seed)
        if self.start == "anchor":
            anchors = rng.integers(1, self.T + 1, size=n)
            paths = [ch.simulate(anchors, self.seq_len, rng) for ch in self.channels]
        else:
            paths = [
                ch.simulate_from_mean(n, self.seq_len, rng) for ch in self.channels
            ]
        raw = np.stack(paths, axis=-1)
        out = (raw - self.lo) / (self.hi - self.lo + 1e-7)
        assert out.shape == (n, self.seq_len, len(self.channels))
        assert np.isfinite(out).all()
        return jnp.asarray(out, dtype=jnp.float32)

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        return x


def train_ARIMA(
    train_ds: Dataset,
    valid_ds: Dataset,
    *,
    seed: int,
    key: PRNGKeyArray,
    max_p: int = 5,
    max_q: int = 5,
    start: str = "anchor",
    **kwargs,
) -> ARIMAGenerator:
    return ARIMAGenerator(
        np.asarray(train_ds._data, dtype=np.float64),
        np.asarray(train_ds.lo, dtype=np.float64),
        np.asarray(train_ds.hi, dtype=np.float64),
        max_p,
        max_q,
        start,
    )
