"""Reusable steps shared by the notebook: subset selection, dataset layouts, evaluation loops, speed benchmark."""
from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat

import cv2
import numpy as np
import torch

from . import convert as C
from . import taxonomy as T
from .evaluate import SemanticMeter


# ------------------------------------------------------------------------------------------------
# convert everything that is on disk (missing datasets are skipped, never faked)
# ------------------------------------------------------------------------------------------------
def convert_all(data_root: Path, cocostuff_labels: Path, only=None, limit: int | None = None, verbose: bool = True):
    """Convert each available dataset under `data_root` to semantic PNGs + coverage.jsonl in data_root/_converted/<name>.

    Returns {name: {"records": [...], "pixel_counts": ndarray, "note": str}}. Datasets whose folders are missing are
    reported as skipped. Nothing is downloaded here.
    """
    data_root = Path(data_root)
    out = data_root / "_converted"
    results, skipped = {}, {}

    def run(name, available, fn, note=""):
        if only and name not in only:
            return
        if not available:
            skipped[name] = "folder not found"
            return
        t0 = time.time()
        recs, counts = fn()
        C.write_coverage(out / name / "coverage.jsonl", recs)
        results[name] = {"records": recs, "pixel_counts": counts, "note": note}
        if verbose:
            print(f"converted {name:22s} {len(recs):6d} images in {time.time() - t0:6.1f}s")

    for split, folder in (("gdd_train", "GDD (glass)_train/train"), ("gdd_test", "GDD (glass)_test/test")):
        root = data_root / folder
        run(split, root.exists(), lambda r=root, s=split: C.convert_gdd(s, r, out / s, data_root, limit))
    stairs = data_root / "stairs segmentation.v1i.yolo26"
    for split in ("train", "valid"):
        name = f"stairs_kaist_{split}"
        run(name, (stairs / split / "labels").exists(),
            lambda s=split: C.convert_yolo_polygons("stairs_kaist", stairs / s / "images", stairs / s / "labels",
                                                    out / f"stairs_kaist_{s}", {0: "staircase"}, data_root, limit)[:2])
    ade = data_root / "ADEChallengeData2016"
    for split, folder in (("ade20k_train", "training"), ("ade20k_val", "validation")):
        run(split, (ade / "images" / folder).exists(),
            lambda f=folder, s=split: C.convert_png_masks("ade20k", ade / "images" / f, ade / "annotations" / f,
                                                          out / s, C.ade20k_lut(), data_root, limit=limit))
    stuff = data_root / "COCO-Stuff" / "stuffthingmaps"
    for split, folder in (("coco_stuff_train", "train2017"), ("coco_stuff_val", "val2017")):
        imgs = data_root / "coco" / "images" / folder
        run(split, (stuff / folder).exists() and imgs.exists(),
            lambda f=folder, s=split, i=imgs: C.convert_png_masks(
                "coco_stuff", i, stuff / f, out / s, C.cocostuff_lut(cocostuff_labels), data_root, limit=limit,
                objects_labeled=True))
    hf = data_root / "hf_sidewalk_semantic"
    if (hf / "images").exists():
        run("hf_sidewalk", True, lambda: C.convert_png_masks("hf_sidewalk", hf / "images", hf / "labels", out / "hf_sidewalk",
                                                           C.hf_sidewalk_lut(), data_root, limit=limit, objects_labeled=False))
    elif not only or "hf_sidewalk" in only:
        skipped["hf_sidewalk"] = "gated dataset: download it after accepting its terms and logging in"
    if verbose and skipped:
        print("skipped:", skipped)
    return results, skipped


# ------------------------------------------------------------------------------------------------
# COCO subset (Colab): choose images that are rich in navigation-relevant stuff, then fetch only those
# ------------------------------------------------------------------------------------------------
def env_share(stuff_png: Path, lut: np.ndarray) -> float:
    """Share of pixels that map to one of the 8 environment classes."""
    label = cv2.imread(str(stuff_png), cv2.IMREAD_UNCHANGED)
    if label is None:
        return 0.0
    sem = lut[label]
    return float((sem < T.N_SEM).mean())


def select_coco_subset(stuff_dir: Path, lut: np.ndarray, n: int, min_env_share: float = 0.25, seed: int = 0,
                       label_dir: Path | None = None, limit_scan: int | None = None):
    """Pick up to `n` image stems whose COCO-Stuff map has >= min_env_share environment pixels (and, if label_dir is
    given, that also have a COCO instance label file, so objects are labeled). Reproducible via `seed`."""
    stems = sorted(p.stem for p in Path(stuff_dir).glob("*.png"))
    if limit_scan:
        stems = stems[:limit_scan]
    keep = []
    for s in stems:
        if label_dir is not None and not (Path(label_dir) / f"{s}.txt").exists():
            continue
        if env_share(Path(stuff_dir) / f"{s}.png", lut) >= min_env_share:
            keep.append(s)
    rng = np.random.default_rng(seed)
    if len(keep) > n:
        keep = sorted(rng.choice(keep, size=n, replace=False).tolist())
    return keep, len(stems)


def download_images(stems, url_template: str, out_dir: Path, workers: int = 16, retries: int = 3):
    """Fetch only the listed COCO images (`url_template` contains {stem}). Skips files that already exist."""
    import urllib.request
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def valid(path: Path) -> bool:
        """Full decode with PIL: OpenCV silently accepts truncated JPEGs, Ultralytics (rightly) does not."""
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.load()
            return True
        except Exception:
            return False

    def one(stem):
        dst = out_dir / f"{stem}.jpg"
        if dst.exists() and dst.stat().st_size > 0 and valid(dst):
            return True
        for _ in range(retries):
            try:
                req = urllib.request.Request(url_template.format(stem=stem), headers={"User-Agent": "curl/8.4.0", "Accept": "*/*"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    dst.write_bytes(r.read())
                if valid(dst):
                    return True
                dst.unlink(missing_ok=True)
            except Exception:
                time.sleep(1.0)
        return False

    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(one, stems))
    return sum(ok), len(ok) - sum(ok)


def write_instance_yaml(path: Path, coco_root: Path, train_list: str, val_list: str):
    """Ultralytics data YAML for the instance stream. Deliberately has no `download:` block."""
    lines = [f"path: {Path(coco_root).as_posix()}", f"train: {train_list}", f"val: {val_list}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(T.COCO80)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------
# native Ultralytics semantic task: dataset layout with our label_mapping
# ------------------------------------------------------------------------------------------------
def native_lut(full_label: bool, other_as_class: bool) -> np.ndarray:
    """Value map for the SOFTMAX semantic task. 254 ('labeled other') becomes class 8 'other' only for fully labeled
    sources and only when other_as_class is on; for single-class sources (glass-only, stairs-only) 254 is unknown
    (a softmax cannot say 'not glass'), so it becomes 255."""
    lut = np.arange(256, dtype=np.uint8)
    lut[T.IGNORE] = T.IGNORE
    lut[T.OTHER_LABELED] = T.N_SEM if (full_label and other_as_class) else T.IGNORE
    return lut


def export_native_semantic(records_by_split: dict, out_root: Path, other_as_class: bool = False, link: bool = True):
    """Create <out_root>/images/<split>/ and <out_root>/annotations/<split>/ for Ultralytics' semantic task.

    records_by_split: {"train": [coverage records], "val": [...]}. Images are symlinked (copied if symlinks fail);
    masks are rewritten with native_lut so 254 never reaches a softmax unless 'other' is a real class.
    """
    out_root = Path(out_root)
    counts = {}
    for split, recs in records_by_split.items():
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "annotations" / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for r in recs:
            full = len(r["supervised"]) == T.N_SEM
            stem = f"{r['source']}__{Path(r['image']).stem}"
            src_img = Path(r["_base"]) / r["image"]
            dst_img = out_root / "images" / split / f"{stem}{src_img.suffix.lower()}"
            if not dst_img.exists():
                try:
                    if link:
                        os.symlink(src_img, dst_img)
                    else:
                        shutil.copy2(src_img, dst_img)
                except OSError:
                    shutil.copy2(src_img, dst_img)
            mask_file = Path(r["_base"]) / r["sem_mask"]
            sem = cv2.imread(str(mask_file), cv2.IMREAD_UNCHANGED)
            if sem is None:
                raise FileNotFoundError(f"semantic mask not readable: {mask_file}")
            cv2.imwrite(str(out_root / "annotations" / split / f"{stem}.png"), native_lut(full, other_as_class)[sem])
            n += 1
        counts[split] = n
    return counts


def native_semantic_yaml(path: Path, root: Path, other_as_class: bool = False):
    names = list(T.SEM_CLASSES) + (["other"] if other_as_class else [])
    lines = [f"path: {Path(root).as_posix()}", "train: images/train", "val: images/val", "masks_dir: annotations", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------
# evaluation loops
# ------------------------------------------------------------------------------------------------
def evaluate_semantic_records(predict_fn, records, base: Path, limit: int | None = None, imgsz: int = 640):
    """predict_fn(image_rgb_uint8) -> class map (H,W) uint8 at the image's own size (0..7 or 255).

    Loops over coverage records, resizes the ground truth to the prediction size when needed (nearest), accumulates a
    SemanticMeter and returns its summary dict plus the per-image runtime.
    """
    meter = SemanticMeter()
    times = []
    for n, r in enumerate(records):
        if limit is not None and n >= limit:
            break
        img = cv2.imread(str(Path(base) / r["image"]))
        gt = cv2.imread(str(Path(base) / r["sem_mask"]), cv2.IMREAD_UNCHANGED)
        if img is None or gt is None:
            raise ValueError(f"evaluation pair is missing/unreadable: {r['image']} / {r['sem_mask']}")
        if gt.ndim == 3 and gt.shape[2] == 1:
            gt = gt[..., 0]
        if gt.ndim != 2:
            raise ValueError(f"evaluation mask must be single-channel: {r['sem_mask']}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        pred = predict_fn(rgb)
        times.append((time.perf_counter() - t0) * 1000.0)
        if pred.shape != gt.shape:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
        meter.update(pred, gt, r["supervised"])
    out = meter.summary()
    out["predict_ms_median"] = float(np.median(times)) if times else None
    return out


def segformer_predict_fn(weights_dir: Path, input_size: int = 256, *, device: str = "cpu"):
    """The EXISTING system's segmentation (SegFormer-B0) mapped to our ids, for the three-way comparison.

    Existing labels: 1 floor, 2 wall, 3 obstacle, 4 other (+ a sky mask). Mapped: floor->0, wall->3, sky->7, everything
    else -> 255 (the old model has no walkable_path/road/glass/stairs/door classes, so only floor, wall and sky are
    comparable; false-walkable is comparable only through the floor class).
    """
    from perception.seg_backend import SegFormerBackend
    backend = SegFormerBackend(weights_dir=weights_dir, input_size=input_size, device=device)

    def fn(rgb):
        out = backend.predict(rgb)
        pred = np.full(out.labels.shape, T.IGNORE, np.uint8)
        pred[out.labels == 1] = T.SEM_ID["floor"]
        pred[out.labels == 2] = T.SEM_ID["wall"]
        pred[out.sky_mask] = T.SEM_ID["sky"]
        return pred
    return fn


# ------------------------------------------------------------------------------------------------
# speed benchmark helper (CPU latency of any callable on one image)
# ------------------------------------------------------------------------------------------------
def time_callable(fn, repeat: int = 15, warmup: int = 3, *, synchronize=None):
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeat):
        if synchronize is not None:
            synchronize()
        t0 = time.perf_counter()
        fn()
        if synchronize is not None:
            synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts)
    return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "fps_median": float(1000.0 / np.median(a)), "n": int(a.size)}


# ------------------------------------------------------------------------------------------------
# remote zip: read a zip's directory over HTTP and fetch ONLY the members you need (byte ranges)
# ------------------------------------------------------------------------------------------------
class HTTPRangeFile:
    """Minimal read-only, seekable file over HTTP Range requests (enough for zipfile to read a central directory)."""

    def __init__(self, url: str, user_agent: str = "curl/8.4.0"):
        import urllib.request
        self.url, self.ua = url, user_agent
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": user_agent, "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def _range(self, start: int, end_inclusive: int) -> bytes:
        import urllib.request
        req = urllib.request.Request(self.url, headers={"User-Agent": self.ua, "Accept": "*/*",
                                                        "Range": f"bytes={start}-{end_inclusive}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if len(data) != end_inclusive - start + 1:
            raise IOError(f"short range read: wanted {end_inclusive - start + 1}, got {len(data)}")
        return data

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self._range(self.pos, self.pos + n - 1)
        self.pos += n
        return data


def remote_zip_infos(url: str):
    """Open a remote zip's central directory. Returns (list of ZipInfo, HTTPRangeFile)."""
    import zipfile
    f = HTTPRangeFile(url)
    return zipfile.ZipFile(f).infolist(), f


def safe_zip_destination(out_root: Path, name: str) -> Path:
    """Validate ZIP names with both POSIX and Windows rules, including existing symlink parents."""
    normalized = name.replace("\\", "/")
    parts = PurePosixPath(normalized)
    if not normalized or "\x00" in normalized or parts.is_absolute() or PureWindowsPath(name).drive:
        raise ValueError(f"unsafe archive member: {name!r}")
    if any(p in {"..", "."} or ":" in p or (p and (p.rstrip(" .") != p or PureWindowsPath(p).is_reserved()))
           for p in normalized.split("/")):
        raise ValueError(f"unsafe archive member: {name!r}")
    root = Path(out_root).resolve()
    dst = (root / normalized).resolve()
    if dst == root or not dst.is_relative_to(root):
        raise ValueError(f"archive member escapes output directory: {name!r}")
    return dst


def _zip_destinations(infos, out_root, strip_prefix="", max_member_bytes=512 * 1024 * 1024):
    destinations, seen = [], set()
    for info in infos:
        name = info.filename
        if strip_prefix:
            if not name.startswith(strip_prefix):
                raise ValueError(f"archive member is outside required prefix: {name!r}")
            name = name[len(strip_prefix):]
        dst = safe_zip_destination(out_root, name)
        mode = (info.external_attr >> 16) & 0o170000
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 1:
            raise ValueError(f"unsupported archive member: {info.filename!r}")
        if (info.compress_type not in (0, 8) or info.file_size < 0 or info.file_size > max_member_bytes
                or info.compress_size < 0 or info.compress_size > max_member_bytes * 2):
            raise ValueError(f"unsupported archive compression/size: {info.filename!r}")
        if dst in seen:
            raise ValueError(f"duplicate archive destination: {info.filename!r}")
        seen.add(dst)
        destinations.append((info, dst))
    return destinations


def extract_zip_safely(archive, out_root: Path, members=None):
    """Extract only regular files/directories inside out_root; validate all destinations before writing any."""
    import zipfile
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist() if members is None else [zf.getinfo(n) for n in members]
        destinations = _zip_destinations(infos, out_root)
        for info, dst in destinations:
            if info.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(info))  # ZipFile verifies uncompressed size and CRC.


def fetch_zip_members(url: str, infos, out_root: Path, strip_prefix: str = "", workers: int = 8, retries: int = 3):
    """Download and decompress only `infos` (ZipInfo objects) from the remote zip into out_root (parallel range GETs).
    Verifies each member's CRC32 and size. Returns (ok_count, failed_names)."""
    import struct
    import zlib
    destinations = _zip_destinations(list(infos), out_root, strip_prefix)
    f = HTTPRangeFile(url)

    def one(pair):
        info, dst = pair
        if info.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            return None
        if dst.exists() and dst.stat().st_size == info.file_size:
            if (zlib.crc32(dst.read_bytes()) & 0xFFFFFFFF) == info.CRC:
                return None
        for _ in range(retries):
            try:
                head = f._range(info.header_offset, info.header_offset + 29)          # local file header is 30 bytes
                n_len, e_len = struct.unpack("<HH", head[26:30])
                start = info.header_offset + 30 + n_len + e_len
                raw = f._range(start, start + info.compress_size - 1) if info.compress_size else b""
                if head[:4] != b"PK\x03\x04":
                    raise IOError("invalid ZIP local header")
                if info.compress_type == 0:
                    data = raw
                else:
                    decompressor = zlib.decompressobj(-15)
                    data = decompressor.decompress(raw, info.file_size + 1)
                    if not decompressor.eof or decompressor.unconsumed_tail or decompressor.unused_data:
                        raise IOError("invalid or oversized compressed ZIP member")
                if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
                    raise IOError("size or CRC mismatch")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                return None
            except Exception:
                time.sleep(1.0)
        return info.filename

    with ThreadPoolExecutor(workers) as ex:
        failed = [x for x in ex.map(one, destinations) if x]
    return len(destinations) - len(failed), failed


# ------------------------------------------------------------------------------------------------
# validation used DURING training (semantic side) and the unified prediction function
# ------------------------------------------------------------------------------------------------
def unified_predict_fn(model, device, imgsz: int = 416, threshold: float = 0.5):
    """Semantic prediction of the unified model on one RGB uint8 image, returned at the image's own size (0..7 or 255)."""
    import cv2
    from . import data as D, loss as L

    def fn(rgb):
        h, w = rgb.shape[:2]
        canvas, _ = D.letterbox_pair(rgb, None, imgsz, False, np.random.default_rng(0))
        x = torch.from_numpy(np.ascontiguousarray(canvas)).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            logits = model.forward_semantic(x)
        cm, _ = L.compose(torch.nn.functional.interpolate(logits, size=(imgsz, imgsz), mode="bilinear", align_corners=False), threshold)
        cm = cm[0].cpu().numpy()
        scale = imgsz / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        y0, x0 = (imgsz - nh) // 2, (imgsz - nw) // 2
        return cv2.resize(cm[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_NEAREST)
    return fn


def checkpoint_eligibility(semantic_metrics, instance_metrics, baseline, min_instance_retention=0.95,
                           max_false_walkable=0.05, max_hazard_miss=0.20,
                           min_path_recall=0.60, min_path_iou=0.30, min_floor_recall=0.60):
    """Research selection limits, including positive evidence of usable floor/path predictions.

    Every source with positive labeled support must pass its class limit. Partial-label sources cannot provide
    evidence for classes they do not supervise. These experimental limits are not a navigation safety certificate.
    """
    from numbers import Real

    def unit(value):
        return (not isinstance(value, (bool, np.bool_)) and isinstance(value, Real)
                and np.isfinite(value) and 0 <= value <= 1)

    limits = (min_instance_retention, max_false_walkable, max_hazard_miss,
              min_path_recall, min_path_iou, min_floor_recall)
    reasons = []
    if not all(unit(limit) for limit in limits) or min_instance_retention <= 0:
        raise ValueError("invalid checkpoint selection limits")
    for key in ("box_map50_95", "mask_map50_95"):
        base = baseline.get(key)
        value = instance_metrics.get(key)
        if not unit(base) or base <= 0 or not unit(value):
            reasons.append(f"missing or uninformative instance metric: {key}")
        elif value < min_instance_retention * base:
            reasons.append(f"instance retention failed: {key}")
    risks = [s["false_walkable_of_predicted_walkable"] for s in semantic_metrics.values()
             if s.get("false_walkable_of_predicted_walkable") is not None]
    if not risks:
        reasons.append("no false-walkable validation evidence")
    elif any(not unit(r) or r > max_false_walkable for r in risks):
        reasons.append("false-walkable limit exceeded")

    def supported_class(name):
        rows = [s.get("per_class", {}).get(name, {}) for s in semantic_metrics.values()]
        return [r for r in rows if (not isinstance(r.get("ground_truth_pixels"), (bool, np.bool_))
                and isinstance(r.get("ground_truth_pixels"), (int, np.integer))
                and r["ground_truth_pixels"] > 0)]

    for name, gates in (("walkable_path", (("pixel_recall", min_path_recall), ("iou", min_path_iou))),
                        ("floor", (("pixel_recall", min_floor_recall),))):
        evidence = supported_class(name)
        if not evidence:
            reasons.append(f"no labeled validation support for {name}")
        else:
            for metric, minimum in gates:
                if any(not unit(row.get(metric)) or row[metric] < minimum for row in evidence):
                    reasons.append(f"{name} {metric} below minimum")
    for hazard in ("glass", "staircase"):
        evidence = supported_class(hazard)
        if not evidence:
            reasons.append(f"no labeled validation support for {hazard}")
        elif any(not unit(row.get("pixel_miss_rate")) or row["pixel_miss_rate"] > max_hazard_miss
                 for row in evidence):
            reasons.append(f"hazard miss limit exceeded: {hazard}")
    return not reasons, reasons


def make_semantic_val_fn(val_sets: dict, base: Path, device, per_set: int = 100, imgsz: int = 416,
                          instance_val_fn=None, baseline=None, selection_limits=None,
                          report_diagnostics: bool = False, diagnostics_dir: Path | None = None):
    """Fixed semantic validation plus instance-retention/hazard gates for best-checkpoint selection.

    By default, the instance callback runs only for a semantic score better than fit's current best. Missing retention evidence
    makes a candidate ineligible; training can still save last/stage checkpoints for investigation.
    With report_diagnostics enabled, every validation also measures instance retention and returns full semantic
    metrics. Optional numbered JSON reports preserve each validation call across resumes; these call indices are
    not epoch numbers. Diagnostic measurement does not change checkpoint eligibility or selection reasons.
    """
    if any("test" in name.lower() for name in val_sets):
        raise ValueError("final test sets must never be used for checkpoint selection")
    if any(str(r.get("source", "")).lower().endswith("_test") for rows in val_sets.values() for r in rows):
        raise ValueError("final test records must never be used for checkpoint selection")
    if per_set <= 0:
        raise ValueError("per_set must be positive")
    subsets = {k: list(v)[:per_set] for k, v in val_sets.items() if len(v)}
    report_dir = Path(diagnostics_dir) if report_diagnostics and diagnostics_dir is not None else None
    report_index = 0
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        indices = [int(p.stem.removeprefix("validation_")) for p in report_dir.glob("validation_*.json")
                   if p.stem.removeprefix("validation_").isdigit()]
        report_index = max(indices, default=0)

    def finish(result, metrics, instance):
        nonlocal report_index
        if report_diagnostics:
            result.update(semantic=metrics, instance=instance)
        if report_dir is not None:
            report_index += 1
            path = report_dir / f"validation_{report_index:04d}.json"
            result["diagnostic_path"] = str(path)
            report = {"validation_call": report_index, "validation": result}
            # An empty/unscorable selection set can produce NaN. Keep the checkpoint's result intact, but write
            # standards-compliant JSON so diagnostic tools can read that report without special NaN support.
            if not np.isfinite(result["score"]):
                report["validation"] = {**result, "score": None}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
        return result

    def val_fn(model):
        was_training = model.training
        model.eval()
        metrics = {}
        try:
            for name, recs in subsets.items():
                metrics[name] = evaluate_semantic_records(unified_predict_fn(model, device, imgsz), recs, base, imgsz=imgsz)
        finally:
            model.train(was_training)
        per = {name: s["miou"] for name, s in metrics.items()}
        vals = [v for v in per.values() if v is not None]
        score = float(sum(vals) / len(vals)) if vals else float("nan")
        instance = {} if not report_diagnostics or instance_val_fn is None else instance_val_fn(model)
        if not np.isfinite(score) or score <= val_fn.best_score:
            return finish({"score": score, "per_set": per, "eligible": False,
                           "reasons": ["semantic score did not improve"]}, metrics, instance)
        stand_in = {"box_map50_95": 1.0, "mask_map50_95": 1.0}
        semantic_eligible, reasons = checkpoint_eligibility(metrics, stand_in, stand_in, **(selection_limits or {}))
        if not semantic_eligible:
            return finish({"score": score, "per_set": per, "eligible": False, "reasons": reasons}, metrics, instance)
        if not report_diagnostics:
            instance = {} if instance_val_fn is None else instance_val_fn(model)
        eligible, reasons = checkpoint_eligibility(metrics, instance, baseline or {}, **(selection_limits or {}))
        return finish({"score": score, "per_set": per, "eligible": eligible, "reasons": reasons,
                       "instance": instance}, metrics, instance)
    val_fn.best_score = -float("inf")
    return val_fn


# ------------------------------------------------------------------------------------------------
# Hugging Face sidewalk-semantic (gated; CC BY-NC): parquet -> images + raw label PNGs
# ------------------------------------------------------------------------------------------------
def export_hf_sidewalk(parquet: Path, out_root: Path):
    """Write the parquet's images to out_root/images/*.jpg and its label maps to out_root/labels/*.png (raw ids 0..34)."""
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    out_root = Path(out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "labels").mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(parquet)
    n = 0
    for batch in pf.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            stem = f"sidewalk_{n:05d}"
            img = Image.open(io.BytesIO(row["pixel_values"]["bytes"])).convert("RGB")
            lab = Image.open(io.BytesIO(row["label"]["bytes"]))
            img.save(out_root / "images" / f"{stem}.jpg", quality=95)
            lab.save(out_root / "labels" / f"{stem}.png")
            n += 1
    return n
