"""Data streams for the unified model.

Two streams feed one shared trunk (nothing here trains anything):

* instance stream: the standard Ultralytics COCO loader (objects fully labeled, all Ultralytics augmentations)
* semantic stream: this module. Image + 8-class semantic PNG + the list of classes the image supervises.

They are kept separate on purpose: mosaic / perspective augmentation would have to be applied identically to an
image, its polygons and its semantic mask. Separate streams avoid that, and avoid ever treating an image whose
objects are not fully labeled as a "no objects" example.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler, get_worker_info

from . import taxonomy as T


def letterbox_pair(img: np.ndarray, sem: np.ndarray | None, size: int, train: bool, rng: np.random.Generator):
    """Resize (keeping aspect) and pad image + mask to size x size. Mask is resized with nearest and padded with 255."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    if train:
        scale *= float(rng.uniform(0.6, 1.3))
    nh, nw = max(int(round(h * scale)), 8), max(int(round(w * scale)), 8)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if sem is not None:
        sem = cv2.resize(sem, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas_sem = np.full((size, size), T.IGNORE, dtype=np.uint8)
    # place: centred when evaluating, random offset (crop if larger than the canvas) when training
    def offsets(n, m):
        if n <= m:
            return (int(rng.integers(0, m - n + 1)) if train else (m - n) // 2), 0, n
        o = int(rng.integers(0, n - m + 1)) if train else (n - m) // 2
        return 0, o, m
    y0, sy, hh = offsets(nh, size)
    x0, sx, ww = offsets(nw, size)
    canvas[y0:y0 + hh, x0:x0 + ww] = img[sy:sy + hh, sx:sx + ww]
    if sem is not None:
        canvas_sem[y0:y0 + hh, x0:x0 + ww] = sem[sy:sy + hh, sx:sx + ww]
    return canvas, canvas_sem


class SemanticDataset(Dataset):
    """Images with a converted semantic mask. `records` come from coverage.jsonl (see convert.py)."""

    def __init__(self, records, base: Path, imgsz: int = 640, augment: bool = True, seed: int = 0):
        self.records = list(records)
        self.base = Path(base)
        self.imgsz = int(imgsz)
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self._rng = None

    def set_epoch(self, epoch: int):
        """Start a reproducible, advancing augmentation stream for the next epoch."""
        self.epoch = int(epoch)
        self._rng = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        if self._rng is None:
            worker = get_worker_info()
            self._rng = np.random.default_rng((self.seed, self.epoch, 0 if worker is None else worker.seed))
        rng = self._rng
        img = cv2.imread(str(self.base / r["image"]), cv2.IMREAD_COLOR)
        sem = cv2.imread(str(self.base / r["sem_mask"]), cv2.IMREAD_UNCHANGED)
        if img is None or sem is None:
            raise FileNotFoundError(f"unreadable pair: {r['image']} / {r['sem_mask']}")
        if sem.ndim == 3 and sem.shape[2] == 1:  # Ultralytics' patched OpenCV reader keeps a singleton channel.
            sem = sem[..., 0]
        if sem.ndim != 2 or sem.shape != img.shape[:2]:
            raise ValueError(f"invalid semantic mask shape: {r['sem_mask']}: {sem.shape} vs {img.shape[:2]}")
        if not np.isin(sem, list(range(T.N_SEM)) + [T.OTHER_LABELED, T.IGNORE]).all():
            raise ValueError(f"invalid semantic mask values: {r['sem_mask']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, sem = letterbox_pair(img, sem, self.imgsz, self.augment, rng)
        if self.augment:
            if rng.random() < 0.5:                                  # horizontal flip only: left/right are symmetric,
                img, sem = img[:, ::-1], sem[:, ::-1]               # up/down is NOT (floor is below, sky above)
            hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
            hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 1.4), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        sup = torch.zeros(T.N_SEM, dtype=torch.bool)
        sup[list(r["supervised"])] = True
        return {
            "img": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous(),   # uint8 (3,H,W)
            "sem": torch.from_numpy(np.ascontiguousarray(sem)),                                  # uint8 (H,W)
            "supervised": sup,
            "source": r["source"],
        }


class EpochInstanceDataset(Dataset):
    """Reset vendor image buffers and private augmentation RNGs at reconstructible epoch boundaries.

    The instance dataset's Mosaic cache and optional Albumentations RNG are not part of torch's global RNG state.
    Starting them from a declared epoch/worker seed prevents a resumed process from silently using fresh state while
    an uninterrupted process keeps old caches. DataLoader workers are deliberately recreated for every iterator.
    """
    def __init__(self, dataset, seed=0):
        self.dataset = dataset
        self.seed, self.epoch, self._prepared = int(seed), 0, False

    @property
    def im_files(self):
        return self.dataset.im_files

    @property
    def label_files(self):
        return self.dataset.label_files

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch, self._prepared = int(epoch), False

    def __getitem__(self, index):
        if not self._prepared:
            ds = self.dataset
            if getattr(ds, "cache", None) != "ram":
                if hasattr(ds, "buffer"):
                    ds.buffer.clear()
                for key in ("ims", "im_hw0", "im_hw"):
                    values = getattr(ds, key, None)
                    if values is not None:
                        values[:] = [None] * len(values)
            worker = get_worker_info()
            seed = int(np.random.SeedSequence((self.seed, self.epoch, 0 if worker is None else worker.seed))
                       .generate_state(1)[0])
            seen = set()

            def seed_transform(node):
                if node is None or id(node) in seen:
                    return
                seen.add(id(node))
                if hasattr(node, "set_random_seed"):
                    node.set_random_seed(seed)
                    return
                if isinstance(node, (list, tuple)):
                    for child in node:
                        seed_transform(child)
                else:
                    for name in ("transforms", "pre_transform", "transform"):
                        seed_transform(getattr(node, name, None))

            seed_transform(getattr(ds, "transforms", None))
            self._prepared = True
        return self.dataset[index]


def collate_semantic(batch):
    return {
        "img": torch.stack([b["img"] for b in batch]),
        "sem": torch.stack([b["sem"] for b in batch]),
        "supervised": torch.stack([b["supervised"] for b in batch]),
        "source": [b["source"] for b in batch],
    }


def load_coverage(path: Path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def make_semantic_loader(sources: dict, base: Path, batch: int, imgsz: int = 640, augment: bool = True,
                         workers: int = 0, seed: int = 0, num_samples: int | None = None):
    """sources: {name: {"records": [...], "weight": float}}. `weight` is the share of the sampling mass the SOURCE gets,
    so rare sources (stairs, glass) can be oversampled without copying files. Returns a DataLoader."""
    datasets, per_item = [], []
    for name, spec in sources.items():
        if not spec["records"] or not np.isfinite(spec["weight"]) or spec["weight"] <= 0:
            raise ValueError(f"source {name!r} needs records and a positive finite sampling weight")
        ds = SemanticDataset(spec["records"], base, imgsz, augment, seed)
        datasets.append(ds)
        per_item.append(np.full(len(ds), spec["weight"] / max(len(ds), 1), dtype=np.float64))
    if not datasets:
        raise ValueError("at least one nonempty semantic source is required")
    full = ConcatDataset(datasets)
    weights = torch.from_numpy(np.concatenate(per_item))
    samples = len(full) if num_samples is None else num_samples
    if batch <= 0 or samples < batch:
        raise ValueError("semantic samples must provide at least one full positive-size batch")
    sampler = WeightedRandomSampler(weights, num_samples=samples, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    return DataLoader(full, batch_size=batch, sampler=sampler, num_workers=workers, collate_fn=collate_semantic,
                      drop_last=True, persistent_workers=False, generator=torch.Generator().manual_seed(seed + 1))


def make_instance_loader(data_yaml: str, imgsz: int, batch: int, mode: str = "train", workers: int = 0,
                         fraction: float = 1.0, overrides: dict | None = None):
    """The standard Ultralytics COCO segmentation loader (objects fully labeled). `data_yaml` must not contain a
    `download:` block (so nothing is ever fetched implicitly)."""
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.build import seed_worker
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(DEFAULT_CFG, overrides={"task": "segment", "imgsz": imgsz, "batch": batch, "fraction": fraction,
                                          "workers": workers, **(overrides or {})})
    data = check_det_dataset(data_yaml, autodownload=False)
    split = data["train"] if mode == "train" else data["val"]
    ds = build_yolo_dataset(cfg, split, batch, data, mode=mode, rect=False, stride=32)
    # Finite epoch streams can be reconstructed at checkpoint boundaries. The vendor's infinite loader retains
    # prefetched batches and an internal iterator that cannot be faithfully restored from an epoch checkpoint.
    wrapped = EpochInstanceDataset(ds, seed=int(getattr(cfg, "seed", 0)))
    loader = DataLoader(wrapped, batch_size=batch, num_workers=workers, shuffle=(mode == "train"),
                        collate_fn=ds.collate_fn, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(int(getattr(cfg, "seed", 0))),
                        persistent_workers=False)
    loader.visiona_data_yaml = str(Path(data_yaml).resolve())
    loader.visiona_data_config = vars(cfg).copy()
    return loader, data
