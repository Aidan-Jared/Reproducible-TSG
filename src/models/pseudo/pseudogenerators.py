"""Pseudo generators for floating-point arrays shaped (N, T, C) with rng seed."""

import numpy as np

#helpers

def _count(fraction: float, size: int) -> int:
    """Convert a fraction into a nearest-integer count, rounding up at >0.5."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    return int(np.floor(fraction * size + 0.5))

#pseudogenerators

def just_copy_shuffle(train, rng, replace: bool = False):
    """Copy and shuffle training records, optionally sampling with replacement."""
    return train[rng.choice(len(train), len(train), replace=replace)]


def noisy_copy(train, rng, noise_std: float = 0.01):
    """Add channel-scaled Gaussian noise to shuffled training records, control noise with noise_std ."""
    if not 0 <= noise_std < np.inf:
        raise ValueError("noise_std must be finite and nonnegative")
    copied = just_copy_shuffle(train, rng)
    scale = train.std(axis=(0, 1), keepdims=True)
    noise = rng.standard_normal(train.shape).astype(train.dtype)
    return copied + noise_std * scale * noise


def subset_copy(train, rng, keep_fraction: float = 0.1):
    """Repeat a random subset while retaining every selected record."""
    size = max(1, _count(keep_fraction, len(train)))
    if keep_fraction == 0:
        raise ValueError("keep_fraction must be greater than zero")
    #select indices to keep
    retained = rng.permutation(len(train))[:size]
    indices = np.concatenate((retained, rng.choice(retained, len(train) - size)))
    return train[rng.permutation(indices)]


def copy_mixture(train, rng, base, fraction: float = 0.5):
    """Replace a fraction of model baseline outputs with training records."""
    count = _count(fraction, len(train))
    rows = rng.permutation(len(train))[:count]
    donors = rng.permutation(len(train))[:count]
    output = base.copy()
    output[rows] = train[donors]
    return output


def segment_copy(train, rng, base, fraction: float = 0.5,
                 segment_fraction: float = 0.25):
    """Replace time blocks with contiguous multichannel training segments."""
    n_records, length, _ = train.shape
    budget = _count(fraction, length)
    block = max(1, _count(segment_fraction, length))
    if segment_fraction == 0:
        raise ValueError("segment_fraction must be greater than zero")
    starts = np.arange(0, length, block)
    output = base.copy()
    for row in range(n_records):
        targets = rng.permutation(starts)
        donors = rng.integers(n_records, size=len(starts))
        sources = rng.integers(length - block + 1, size=len(starts))
        remaining = budget
        for target, donor, source in zip(targets, donors, sources):
            width = min(block, length - target, remaining)
            if width == 0:
                break
            output[row, target:target + width] = train[donor, source:source + width]
            remaining -= width
    return output


def channel_shuffle(train, rng, fraction: float = 1.0):
    """Permute channel trajectories independently across selected records."""
    if train.shape[2] < 2:
        raise ValueError("ChannelShuffle requires at least two channels.")
    rows = rng.permutation(len(train))[:_count(fraction, len(train))]
    output = train.copy()
    for channel in range(train.shape[2]):
        output[rows, :, channel] = train[rng.permutation(rows), :, channel]
    return output


def time_shuffle(train, rng, fraction: float = 1.0, block_size: int = 1):
    """Permute time blocks using the same ordering for all channels."""
    length = train.shape[1]
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if block_size >= length:
        raise ValueError("TimeShuffle requires at least two time blocks.")
    blocks = [np.arange(start, min(start + block_size, length))
              for start in range(0, length, block_size)]
    rows = rng.permutation(len(train))[:_count(fraction, len(train))]
    output = train.copy()
    for row in rows:
        order = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        output[row] = train[row, order]
    return output


def mode_drop(train, rng, labels, fraction: float = 1.0, label=None):
    """Replace records from one mode, defaulting to the smallest mode."""
    groups, counts = np.unique(labels, return_counts=True)
    if len(groups) < 2:
        raise ValueError("ModeDrop requires at least two modes.")
    target = groups[np.argmin(counts)] if label is None else label
    if target not in groups:
        raise ValueError(f"label {target!r} does not occur in the training labels")
    selected = np.flatnonzero(labels == target)
    rows = rng.permutation(selected)[:_count(fraction, len(selected))]
    donors = np.flatnonzero(labels != target)
    output = train.copy()
    output[rows] = train[rng.choice(donors, len(rows))]
    return output
