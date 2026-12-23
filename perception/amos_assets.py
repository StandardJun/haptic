"""Acquire only selected CT label maps from the public AMOS v2 ZIP on Zenodo."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
import zipfile
import zlib

import requests

URL = "https://zenodo.org/records/7262581/files/amos22.zip"
SIZE = 24234336519
ROOT = Path("data/sim_amos")
SEED = 311


class RangeReader(io.RawIOBase):
    """Seekable HTTP file for zipfile. Bound downloads and verify the returned interval."""

    def __init__(self):
        self.session = requests.Session()
        self.position = 0
        self.cache_start = -1
        self.cache = b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, SIZE)[whence] + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        size = min(SIZE - start, size if size >= 0 else SIZE)
        if size <= 0:
            return b""
        if size > 8 * 1024**2 or start < 0:
            raise ValueError("Unexpected AMOS archive read")
        if not self.cache_start <= start < start + size <= self.cache_start + len(self.cache):
            end = min(SIZE, start + max(size, 256 * 1024)) - 1
            for attempt in range(4):
                response = self.session.get(URL, headers={"Range": f"bytes={start}-{end}"},
                                            stream=True, timeout=40)
                with response:
                    if response.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(min(60, int(response.headers.get("Retry-After", 4))))
                        continue
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                        raise OSError("Server did not return the requested byte range")
                    self.cache = response.content
                    if len(self.cache) != end - start + 1:
                        raise OSError("Incomplete AMOS archive range")
                    self.cache_start = start
                    break
        self.position += size
        return self.cache[start-self.cache_start:self.position-self.cache_start]

    def close(self):
        self.session.close()
        super().close()


def fetch(root=ROOT, *, training=False, testing=False):
    if training and testing:
        raise ValueError("Choose a single AMOS partition")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with RangeReader() as stream, zipfile.ZipFile(stream) as archive:
        names = sorted(n for n in archive.namelist() if re.fullmatch(
            r"(?:.*/)?labelsTr/amos_0[0-4]\d\d\.nii\.gz", n))
        random.Random(SEED).shuffle(names)
        if len(names) < 18:
            raise ValueError(f"Expected AMOS CT labelsTr members, got {len(names)}")
        dataset = next(n for n in archive.namelist() if Path(n).name == "dataset.json")
        metadata = json.loads(archive.read(dataset))
        splits = {}
        cursor = 0
        for split, count in (("development", 1), ("validation", 5), ("train", 8), ("test", 4)):
            members = names[cursor:cursor+count]
            splits[split] = [Path(n).name.split(".")[0] for n in members]
            cursor += count
        plan = {"seed": SEED, "archive": URL, "archive_bytes": SIZE,
                "source_doi": "10.5281/zenodo.7262581", "splits": splits}
        plan_path = root / "splits.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing AMOS split differs")
        if training or testing:
            if not plan_path.is_file() or json.loads((root / "dataset.json").read_text()) != metadata:
                raise ValueError("Prepare and verify the original AMOS split before fetching train")
        else:
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            (root / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        files = {}
        selected = splits["test"] if testing else splits["train"] if training else splits["development"] + splits["validation"]
        for member in (n for n in names if Path(n).name.split(".")[0] in selected):
            name = Path(member).name
            output = root / name
            info = archive.getinfo(member)
            if not output.exists() or zlib.crc32(output.read_bytes()) != info.CRC:
                data = archive.read(member)  # zipfile checks member CRC.
                temporary = output.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(output)
            files[name] = {"member": member, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            print(name, flush=True)
        source_path = root / ("test_sources.json" if testing else "train_sources.json" if training else "sources.json")
        source_path.write_text(json.dumps(files, indent=2), encoding="utf-8")
        print(metadata.get("labels"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Fetch only the eight reserved training subjects")
    group.add_argument("--test", action="store_true", help="Fetch the four predetermined test subjects")
    args = parser.parse_args()
    fetch(args.root, training=args.train, testing=args.test)
