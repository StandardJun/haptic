"""Lossless uint8 ROI cache for repeated DSAD training; never prepares test data."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import PIL

from perception.dsad_data import DSADROIDataset


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_signature(dataset):
    directory = Path(__file__).parent
    return {"schema_version": 1, "split": dataset.split, "image_size": dataset.image_size,
            "samples": len(dataset), "manifest_sha256": sha256(dataset.root / "prepared" / f"{dataset.split}.jsonl"),
            "preprocess_source_sha256": {name: sha256(directory / name) for name in ("dsad_data.py", "camera.py")},
            "numpy": np.__version__, "Pillow": PIL.__version__}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class ROICache:
    def __init__(self, directory, dataset):
        self.directory = Path(directory) / dataset.split
        self.metadata = json.loads((self.directory / "cache.json").read_text(encoding="utf-8"))
        if not self.metadata.get("ready") or self.metadata["signature"] != cache_signature(dataset):
            raise ValueError("ROI cache is incomplete or differs from the manifest/preprocessing")
        n, s = len(dataset), dataset.image_size
        self.expected = {"images": ((n, 3, s, s), np.dtype("uint8")),
                         "masks": ((n, 1, s, s), np.dtype("uint8")),
                         "padding": ((n, 4), np.dtype("int32"))}
        self.arrays = None
        self._open()

    def _open(self):
        if self.arrays is None:
            arrays = {}
            for name, (shape, dtype) in self.expected.items():
                path = self.directory / f"{name}.npy"
                if path.stat().st_size != self.metadata["files"][path.name]["bytes"]:
                    raise ValueError(f"ROI cache file size changed: {name}")
                value = np.load(path, mmap_mode="r", allow_pickle=False)
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"ROI cache shape/dtype mismatch: {name}")
                arrays[name] = value
            self.arrays = arrays

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = None  # Windows workers reopen mappings, not pickle 10 GB.
        return state

    def get(self, index, record):
        self._open()
        return {"image": self.arrays["images"][index].astype(np.float32) / 255.0,
                "mask": self.arrays["masks"][index].astype(np.float32),
                "padding_ltrb": np.array(self.arrays["padding"][index], dtype=np.int64),
                "label": record["label_id"], "sample_id": record["sample_id"],
                "surgery_id": record["surgery_id"]}


def prepare_cache(root="data/dsad", out="data/dsad/vision_cache/512", image_size=512, workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    out = Path(out)
    reports = {}
    for split in ("train", "validation"):
        dataset = DSADROIDataset(root, split, image_size)
        destination = out / split
        if (destination / "cache.json").exists():
            reports[split] = ROICache(out, dataset).metadata
            continue
        signature = cache_signature(dataset)
        destination.mkdir(parents=True, exist_ok=True)
        pending = destination / "pending.json"
        if pending.exists() and json.loads(pending.read_text()) != signature:
            raise ValueError("Partial cache was created for different preprocessing")
        write_json(pending, signature)
        shapes = {"images": (len(dataset), 3, image_size, image_size),
                  "masks": (len(dataset), 1, image_size, image_size), "padding": (len(dataset), 4)}
        arrays = {name: np.lib.format.open_memmap(destination / f"{name}.npy", mode="w+", shape=shape,
                                                dtype="int32" if name == "padding" else "uint8")
                  for name, shape in shapes.items()}
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for offset in range(0, len(dataset), 64):
                indices = range(offset, min(offset + 64, len(dataset)))
                for index, row in zip(indices, executor.map(dataset.__getitem__, indices)):
                    arrays["images"][index] = np.rint(row["image"] * 255).astype(np.uint8)
                    arrays["masks"][index] = row["mask"].astype(np.uint8)
                    arrays["padding"][index] = row["padding_ltrb"]
                progress = {"split": split, "samples": min(offset + 64, len(dataset)),
                            "total": len(dataset), "elapsed_seconds": time.perf_counter() - started}
                write_json(out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        for value in arrays.values():
            value.flush()
        metadata = {"ready": True, "signature": signature,
                    "files": {f"{name}.npy": {"bytes": (destination / f"{name}.npy").stat().st_size,
                                               "sha256": sha256(destination / f"{name}.npy")}
                              for name in arrays}, "elapsed_seconds": time.perf_counter() - started}
        # Verify the first actual image of every class, including padding and masks.
        checks = []
        for label in range(4):
            index = next(i for i, row in enumerate(dataset.records) if row["label_id"] == label)
            source = dataset[index]
            result = {"image": arrays["images"][index].astype(np.float32) / 255,
                      "mask": arrays["masks"][index].astype(np.float32),
                      "padding_ltrb": arrays["padding"][index]}
            for key in ("image", "mask", "padding_ltrb"):
                if not np.array_equal(source[key], result[key]):
                    raise ValueError(f"Cache differs from source: {split}/{index}/{key}")
            checks.append(source["sample_id"])
        metadata["exact_source_equivalence_samples"] = checks
        write_json(destination / "cache.json", metadata)
        reports[split] = metadata
    write_json(out / "summary.json", {"splits": reports, "test_accessed": False})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/dsad")
    parser.add_argument("--out", default="data/dsad/vision_cache/512")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_cache(args.root, args.out, args.image_size, args.workers)


if __name__ == "__main__":
    main()
