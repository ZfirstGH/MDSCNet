"""SCRL data preparation adapted only to the manuscript data protocol.

This file is intentionally local to this model.  It reproduces the
manuscript's 1024-point windows, 1124-point stride, per-window min-max
normalization, CWRU/HUST sample counts, source-only stratified split, and
exactly two source plus two target domains.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from CIR_data_utils import amplitude_intervention
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    TensorDataset,
    WeightedRandomSampler,
)


def clip_probability(probability, rate=0.75, epsilon=1e-20):
    """Released utils.py clipping/softmax, performed in NumPy on CPU."""
    probability = np.asarray(probability)
    if not probability.size or not np.isfinite(probability).all():
        raise FloatingPointError("invalid indicator sampling probabilities")
    zero_size = np.sum(probability == 0) / probability.size
    upper = max(np.quantile(probability, max(zero_size, rate)), epsilon)
    lower = max(np.quantile(probability, max(zero_size, 1 - rate)), epsilon)
    probability = np.clip(probability, a_min=lower, a_max=upper)
    exponential = np.exp(probability / np.max(probability))
    return exponential / exponential.sum(axis=0)


class SCRLTripletDataset(torch.utils.data.Dataset):
    """Released LoadDataset sampling, over source TRAINING samples only."""

    def __init__(self, pool_x, pool_y, pool_probability, sigma):
        self.x = pool_x.detach().cpu()
        self.y = pool_y.detach().cpu()
        self.probability = pool_probability.detach().cpu().numpy()
        self.labels = self.y.numpy()
        self.sigma = sigma
        if self.probability.shape[0] != len(self.x):
            raise ValueError("indicator probabilities and training pool do not align")
        if len(np.unique(self.labels)) < 2:
            raise ValueError("affinity mining requires at least two classes")
        # Posterior probabilities stay fixed in the released LoadDataset.
        # Caching the deterministic distributions preserves each NumPy draw.
        self.pairs = []
        for index, label in enumerate(self.labels):
            positive = np.flatnonzero(self.labels == label)
            positive = positive[positive != index]
            negative = np.flatnonzero(self.labels != label)
            if not positive.size:
                raise ValueError("each class needs at least two source training samples")
            wp = clip_probability(1 - self.probability[positive, int(label)])
            wn = clip_probability(self.probability[negative, int(label)])
            self.pairs.append((positive, negative, wp, wn))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        positive, negative, wp, wn = self.pairs[index]
        pos = np.random.choice(positive, p=wp / wp.sum())
        neg = np.random.choice(negative, p=wn / wn.sum())
        anchor = self.x[index].unsqueeze(0)
        augmented = amplitude_intervention(anchor, self.sigma)
        # This unused draw is present in the author's released __getitem__.
        np.random.choice(list(range(len(self))))
        return (anchor, augmented, self.x[pos].unsqueeze(0),
                self.x[neg].unsqueeze(0), self.y[index])


def make_triplet_loader(indicator_state, batch_size, workers, sigma,
                        persistent_workers=True, *, seed=None):
    dataset = SCRLTripletDataset(indicator_state['pool_x'],
                                indicator_state['pool_y'],
                                indicator_state['pool_prob'], sigma)
    counts = torch.bincount(dataset.y).double()
    weights = counts.reciprocal()[dataset.y]
    # Weight the order of anchors while including each anchor exactly once.
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    sampler = WeightedRandomSampler(weights, len(dataset), replacement=False,
                                    generator=generator)
    if len(dataset) < batch_size:
        raise ValueError("SCRL source training pool is smaller than one full batch")
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=workers, pin_memory=True, drop_last=True,
                      generator=generator,
                      persistent_workers=bool(persistent_workers and workers > 0))


class _InfiniteSampler(torch.utils.data.Sampler):
    """Repeat a batch sampler without recreating its DataLoader iterator."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from self.sampler


class InfiniteDataLoader:
    """Model-local equivalent of the authors' persistent infinite loader."""

    def __init__(self, dataset, sampler, batch_size: int, workers: int):
        self.dataset = dataset
        batch_sampler = BatchSampler(sampler, batch_size=batch_size, drop_last=True)
        self._iterator = iter(DataLoader(
            dataset, batch_sampler=_InfiniteSampler(batch_sampler),
            num_workers=workers,
        ))

    def __iter__(self):
        while True:
            yield next(self._iterator)

    def __len__(self):
        raise ValueError("InfiniteDataLoader has no finite length")


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo <= 1e-8:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _awgn(x: np.ndarray, snr_db: float | None,
          rng: np.random.Generator) -> np.ndarray:
    if snr_db is None:
        return x
    x = np.asarray(x, dtype=np.float64)
    power = float(np.mean(x * x))
    noise_power = power / (10.0 ** (float(snr_db) / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape)
    return x + noise


def _windows(signal: np.ndarray, count: int, length: int, stride: int,
             snr_db: float | None, rng: np.random.Generator) -> np.ndarray:
    signal = np.asarray(signal).reshape(-1)
    required = count * stride
    if signal.size < required:
        raise ValueError(
            f"signal length {signal.size} is smaller than required {required}"
        )
    return np.asarray([
        _minmax(_awgn(signal[i * stride:i * stride + length], snr_db, rng))
        for i in range(count)
    ], dtype=np.float32)


def _cwru_signal(path: Path) -> np.ndarray:
    mat = sio.loadmat(path)
    keys = [key for key in mat if not key.startswith("__") and "DE_time" in key]
    if not keys:
        raise KeyError(f"no DE_time variable found in {path}")
    preferred = [key for key in keys if "099" in key]
    return np.asarray(mat[preferred[0] if preferred else keys[0]]).reshape(-1)


def _hust_signal(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, skiprows=100, usecols=[2], header=None, sep="\t")
    return frame.iloc[:, 0].to_numpy(dtype=np.float32)


def _supported(dataset: str, path: Path) -> bool:
    suffix = path.suffix.lower()
    return ((dataset == "cwru" and suffix == ".mat") or
            (dataset == "hust" and suffix in {".csv", ".txt", ".tsv", ".xls"}))


def _label_name(dataset: str, path: Path) -> str:
    return path.stem[:5] if dataset == "cwru" else path.stem


def _domain_files(dataset: str, root: Path, domain: str) -> list[Path]:
    folder = root / str(domain)
    if not folder.is_dir():
        raise FileNotFoundError(f"missing domain directory: {folder}")
    # Sort names as strings, matching MDSCNet on Windows and Linux.
    files = sorted((path for path in folder.iterdir()
                    if path.is_file() and _supported(dataset, path)),
                   key=lambda path: path.name)
    class_names = [_label_name(dataset, path) for path in files]
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"duplicate class recording in {folder}")
    if not files:
        raise ValueError(f"no supported signal files found in {folder}")
    return files


def _class_map(dataset: str, root: Path, domains: list[str]) -> dict[str, int]:
    per_domain = [
        {_label_name(dataset, path) for path in _domain_files(dataset, root, domain)}
        for domain in domains
    ]
    expected = per_domain[0]
    for domain, labels in zip(domains[1:], per_domain[1:]):
        if labels != expected:
            missing = sorted(expected - labels)
            extra = sorted(labels - expected)
            raise ValueError(
                f"class set mismatch in domain {domain}: missing={missing}, extra={extra}"
            )
    # Match MDSCNet class IDs, including healthy=0 in HUST.
    order = (("B007_", "B014_", "B021_", "IR007", "IR014", "IR021",
              "norma", "OR007", "OR014", "OR021") if dataset == "cwru"
             else ("H", "0.5X_B", "0.5X_C", "0.5X_I", "0.5X_O",
                   "B", "C", "I", "O"))
    rank = {label: index for index, label in enumerate(order)}
    ordered = sorted(expected, key=lambda label: (rank.get(label, len(rank)), label))
    return {label: index for index, label in enumerate(ordered)}


def _domain_samples(dataset: str, root: Path, domain: str, count: int,
                    length: int, stride: int, labels: dict[str, int],
                    snr_db: float | None, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random if seed is None else np.random.default_rng(seed)
    xs, ys = [], []
    for path in _domain_files(dataset, root, domain):
        label = labels[_label_name(dataset, path)]
        signal = _cwru_signal(path) if dataset == "cwru" else _hust_signal(path)
        windows = _windows(signal, count, length, stride, snr_db, rng)
        xs.append(windows)
        ys.extend([label] * count)
    return np.vstack(xs), np.asarray(ys, dtype=np.int64)


def _loader(parts, batch_size: int, workers: int, *, shuffle: bool,
            drop_last: bool = False, infinite: bool = False,
            class_balanced: bool = False) -> list[DataLoader]:
    loaders = []
    for x, y, metadata in parts:
        meta = (torch.full((len(y),), int(metadata), dtype=torch.long)
                if np.isscalar(metadata)
                else torch.as_tensor(metadata, dtype=torch.long))
        dataset = TensorDataset(
            torch.from_numpy(x), torch.from_numpy(y), meta
        )
        sampler = None
        if shuffle:
            if class_balanced:
                labels = dataset.tensors[1]
                counts = torch.bincount(labels).float().clamp_min(1.0)
                sample_weights = counts.reciprocal()[labels]
                sample_count = batch_size if infinite else len(dataset)
                sampler = WeightedRandomSampler(
                    sample_weights, sample_count, replacement=infinite
                )
            elif infinite:
                sampler = RandomSampler(dataset, replacement=True)
            else:
                sampler = RandomSampler(dataset, replacement=False)
        if drop_last and len(dataset) < batch_size:
            raise ValueError("source training set is smaller than one full batch")
        if infinite:
            loaders.append(InfiniteDataLoader(
                dataset, sampler, batch_size=batch_size, workers=workers
            ))
            continue
        loaders.append(DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=shuffle and sampler is None,
            num_workers=workers,
            drop_last=drop_last,
        ))
    return loaders


def make_loaders(dataset: str, data_root: str | Path,
                 source: Iterable[str], target: Iterable[str], seed: int,
                 batch_size: int, snr_db: float | None = None,
                 workers: int = 0, input_length: int = 1024,
                 stride: int = 1124, *, drop_last: bool = False,
                 infinite: bool = False, class_balanced: bool = False,
                 pool_sources: bool = False,
                 samples_per_class_domain: int | None = None,
                 source_train_fraction: float | None = None):
    dataset = dataset.lower()
    if dataset not in {"cwru", "hust"}:
        raise ValueError("dataset must be 'cwru' or 'hust'")
    source, target = list(source), list(target)
    if len(source) != 2 or len(target) != 2:
        raise ValueError("manuscript tasks require exactly 2 source and 2 target domains")
    if len(set(source + target)) != 4:
        raise ValueError("all four domains must be distinct")
    if set(source) & set(target):
        raise ValueError("source and target domains must be disjoint")
    input_length, stride = int(input_length), int(stride)
    if input_length <= 0 or stride < input_length:
        raise ValueError("input_length must be positive and stride >= input_length")

    root = Path(data_root)
    labels = _class_map(dataset, root, source + target)
    if samples_per_class_domain is None:
        samples_per_class_domain = 100 if dataset == "cwru" else 150
    if source_train_fraction is None:
        source_train_fraction = 0.6 if dataset == "cwru" else 0.7
    sample_count = int(samples_per_class_domain)
    source_train_fraction = float(source_train_fraction)
    if sample_count <= 0:
        raise ValueError("samples_per_class_domain must be positive")
    if not 0.0 < source_train_fraction < 1.0:
        raise ValueError("source_train_fraction must be between 0 and 1")

    source_train, source_val = [], []
    for domain_index, domain in enumerate(source):
        x, y = _domain_samples(
            dataset, root, domain, sample_count, input_length, stride,
            labels, snr_db, None,
        )
        train_indices, val_indices = [], []
        # Preserve original sorted FILE order as in MDSCNet.get_data.
        for class_index in dict.fromkeys(y.tolist()):
            indices = np.flatnonzero(y == class_index)
            np.random.default_rng(seed).shuffle(indices)
            split_at = int(source_train_fraction * len(indices) + 0.5)
            train_indices.extend(indices[:split_at])
            val_indices.extend(indices[split_at:])
        source_train.append((x[train_indices], y[train_indices], domain_index))
        source_val.append((x[val_indices], y[val_indices], domain_index))

    target_x, target_y = [], []
    for domain_index, domain in enumerate(target):
        x, y = _domain_samples(
            dataset, root, domain, sample_count, input_length, stride,
            labels, snr_db, None,
        )
        target_x.append(x)
        target_y.append(y)

    if pool_sources:
        pooled_x = np.vstack([part[0] for part in source_train])
        pooled_y = np.concatenate([part[1] for part in source_train])
        sample_indices = np.arange(len(pooled_y), dtype=np.int64)
        train_loaders = _loader(
            [(pooled_x, pooled_y, sample_indices)], batch_size, workers,
            shuffle=True, drop_last=drop_last, infinite=infinite,
            class_balanced=class_balanced,
        )
    else:
        train_loaders = _loader(
            source_train, batch_size, workers, shuffle=True,
            drop_last=drop_last, infinite=infinite,
            class_balanced=class_balanced,
        )
    # The released SCRL trainer iterates ONE finite validation loader per
    # epoch. Pool both source domains before batching: two separate iterators
    # would consume an extra CPU base-seed and alter the next epoch's sampler.
    if pool_sources:
        source_val = [(np.vstack([part[0] for part in source_val]),
                       np.concatenate([part[1] for part in source_val]),
                       np.concatenate([np.full(len(part[1]), part[2], dtype=np.int64)
                                       for part in source_val]))]
    val_loaders = _loader(source_val, batch_size, 0, shuffle=False, drop_last=False)
    test_dataset = TensorDataset(
        torch.from_numpy(np.vstack(target_x)),
        torch.from_numpy(np.concatenate(target_y)),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )
    return train_loaders, val_loaders, test_loader, len(labels)
