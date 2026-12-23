"""Download the official DSAD single-organ mirror, pinned and SHA-256 checked.

Only the Python standard library is needed for downloading. Data stays under
data/ (gitignored). Downloads are resumable; no model training is started.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import threading
import time
from urllib.request import Request, urlopen

REPOSITORY = "nct-tso/dsad"
REVISION = "010f843e7231420408ab2c878eb46c8df70f390d"
SPLITS = ("train", "validation", "test")
EXPECTED_ROWS = {"train": 7889, "validation": 1978, "test": 3328}
_HEADERS = {"User-Agent": "HAPTIC-DSAD-preparation/1.0", "Accept-Encoding": "identity"}


def _get(url):
    with urlopen(Request(url, headers=_HEADERS), timeout=60) as response:
        return response.read()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover(root: Path, revision=REVISION):
    source = Path(root) / "source"
    source.mkdir(parents=True, exist_ok=True)
    tree_url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{revision}/single_organ"
    tree = json.loads(_get(tree_url))
    expected = {f"single_organ/{split}.parquet" for split in SPLITS}
    entries = []
    for item in tree:
        if item.get("path") not in expected:
            continue
        digest = item.get("lfs", {}).get("oid", "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Missing SHA-256 for {item['path']}")
        entries.append({"path": item["path"], "bytes": int(item["size"]), "sha256": digest})
    if {item["path"] for item in entries} != expected:
        raise ValueError("Official single_organ split files are incomplete")
    lock = {"repository": REPOSITORY, "revision": revision, "license": "CC-BY-4.0",
            "original_dataset_doi": "10.6084/m9.figshare.21702600",
            "paper_doi": "10.1038/s41597-022-01719-2", "expected_rows": EXPECTED_ROWS,
            "files": sorted(entries, key=lambda item: item["path"]),
            "total_bytes": sum(item["bytes"] for item in entries)}
    (source / "source.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    readme = _get(f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/README.md")
    (source / "SOURCE_README.md").write_bytes(readme)
    return lock


def download_file(entry, root: Path, revision=REVISION, progress=None):
    relative = entry["path"]
    if relative not in {f"single_organ/{split}.parquet" for split in SPLITS}:
        raise ValueError("Unexpected source path")
    target = Path(root) / "source" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size, expected_hash = int(entry["bytes"]), entry["sha256"]
    if target.exists():
        if target.stat().st_size != expected_size or sha256_file(target) != expected_hash:
            raise ValueError(f"Existing source failed integrity check: {target}")
        if progress:
            progress(relative, expected_size, expected_size, "verified")
        return target

    partial = target.with_suffix(target.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected_size:
        raise ValueError(f"Partial file exceeds expected size: {partial}")
    digest = hashlib.sha256()
    if offset:
        with partial.open("rb") as file:
            for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(block)
    attempts = 0
    while offset < expected_size:
        # Offset also changes the URL to avoid stale cached partial responses.
        url = (f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{relative}"
               f"?download=true&haptic_offset={offset}&attempt={attempts}")
        request = Request(url, headers={**_HEADERS, "Range": f"bytes={offset}-"})
        before = offset
        try:
            with urlopen(request, timeout=90) as response:
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or int(match[3]) != expected_size:
                        raise ValueError("Server returned an inconsistent byte range")
                elif response.status != 200 or offset != 0:
                    raise ValueError("Server did not honour the resume range")
                with partial.open("ab") as file:
                    while block := response.read(4 * 1024 * 1024):
                        if offset + len(block) > expected_size:
                            raise ValueError("Response exceeds official source size")
                        file.write(block)
                        digest.update(block)
                        offset += len(block)
                        if progress:
                            progress(relative, offset, expected_size, "downloading")
            if offset == before:
                raise OSError("Server returned no download data")
            attempts = 0
        except (OSError, TimeoutError) as error:
            attempts += 1
            if attempts >= 4:
                raise RuntimeError(f"Download interrupted; rerun to resume {partial}") from error
            time.sleep(min(attempts * 2, 6))
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch; kept incomplete source for inspection: {partial}")
    partial.replace(target)
    if progress:
        progress(relative, offset, expected_size, "verified")
    return target


def download_all(root=Path("data/dsad"), *, revision=REVISION, workers=3):
    root = Path(root)
    lock_path = root / "source/source.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else discover(root, revision)
    if lock["revision"] != revision or lock["repository"] != REPOSITORY:
        raise ValueError("Existing source lock differs from requested repository/revision")
    remaining = sum(max(0, entry["bytes"] - (root / "source" / (entry["path"] + ".partial")).stat().st_size)
                    if (root / "source" / (entry["path"] + ".partial")).exists() else entry["bytes"]
                    for entry in lock["files"] if not (root / "source" / entry["path"]).exists())
    # Keep room for extracted source images/masks, manifests, and previews.
    if shutil.disk_usage(root.resolve()).free < remaining + lock["total_bytes"] + 1024**3:
        raise OSError("Not enough free space for source plus extracted data")
    mutex = threading.Lock()
    state, last_report = {}, {}

    def report(name, current, total, status):
        now = time.monotonic()
        with mutex:
            if status != "verified" and now - last_report.get(name, 0) < 10:
                return
            last_report[name] = now
            state[name] = {"bytes": current, "total_bytes": total, "status": status}
            tmp = root / "source/download_progress.json.tmp"
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp.replace(root / "source/download_progress.json")
            print(f"{name}: {current / 2**30:.2f}/{total / 2**30:.2f} GiB [{status}]", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 3))) as pool:
        futures = [pool.submit(download_file, entry, root, revision, report) for entry in lock["files"]]
        paths = [future.result() for future in futures]
    print(f"All {len(paths)} official split files are verified.", flush=True)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/dsad"))
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        print(json.dumps(discover(args.root, args.revision), indent=2))
    else:
        download_all(args.root, revision=args.revision, workers=args.workers)


if __name__ == "__main__":
    main()
