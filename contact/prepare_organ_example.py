"""Recreate A's development liver NPZ without importing A's ML dependencies.

Only the development label map is fetched, using the same seed/order as A.
The exact extract_mesh function is read from the pinned, locally fetched A
commit; no network code or model weights are executed/downloaded.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import urllib.request
import zipfile

import numpy as np
from scipy import ndimage
from contact.organ_mesh import load_organ_mesh

A_REV = "6b8148acaf7b735b929079692cf79e3657395faa"
URL = "https://zenodo.org/records/7262581/files/amos22.zip"
ARCHIVE_BYTES = 24_234_336_519


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.downloaded = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_BYTES)[whence]+offset
        return self.position

    def read(self, size=-1):
        start = self.position
        size = min(ARCHIVE_BYTES-start, size if size >= 0 else ARCHIVE_BYTES)
        if size <= 0:
            return b""
        if size > 8*1024**2 or self.downloaded+size > 40*1024**2:
            raise ValueError("Bounded development-label download exceeded 40 MiB")
        end = start+size-1
        request = urllib.request.Request(URL+f"?haptic_range={start}_{end}", headers={"Range": f"bytes={start}-{end}", "User-Agent": "HAPTIC-development-mesh/1"})
        with urllib.request.urlopen(request, timeout=45) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_BYTES}":
                raise OSError("Server did not honor the exact byte range; refusing full archive")
            result = response.read(size+1)
        if len(result) != size:
            raise OSError("Incomplete archive range")
        self.downloaded += size
        self.position += size
        return result


def prepare(folder: Path, label_file: Path | None = None):
    import nibabel as nib

    folder.mkdir(parents=True, exist_ok=True)
    provenance = {"A_commit": A_REV, "seed": 311, "source_doi": "10.5281/zenodo.7262581", "split": "development", "test_accessed": False}
    if label_file is None:
        cached = folder / "source.json"
        if cached.exists():
            provenance.update(json.loads(cached.read_text(encoding="utf-8")))
            label_file = folder / Path(provenance["member"]).name
            if hashlib.sha256(label_file.read_bytes()).hexdigest() != provenance["label_sha256"]:
                raise ValueError("Cached AMOS label hash mismatch")
        else:
            with RemoteZip() as remote, zipfile.ZipFile(remote) as archive:
                names = sorted(n for n in archive.namelist() if re.fullmatch(r"(?:.*/)?labelsTr/amos_0[0-4]\d\d\.nii\.gz", n))
                if len(names) < 18:
                    raise ValueError("AMOS CT training-label member list differs from A")
                random.Random(311).shuffle(names)
                member = names[0]  # A's development case, not the test split
                dataset_path = next(n for n in archive.namelist() if Path(n).name == "dataset.json")
                metadata = json.loads(archive.read(dataset_path))
                value = next(int(k) for k, v in metadata["labels"].items() if v == "liver")
                blob = archive.read(member)  # CRC verified by zipfile
                label_file = folder / Path(member).name
                label_file.write_bytes(blob)
                (folder / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                provenance.update(member=member, liver_value=value, label_sha256=hashlib.sha256(blob).hexdigest(), downloaded_bytes=remote.downloaded, license=metadata.get("licence", metadata.get("license", "See dataset.json")))
    else:
        provenance.update(member=str(label_file), split="user_supplied", test_accessed=None,
                          liver_value=6, label_sha256=hashlib.sha256(label_file.read_bytes()).hexdigest())
    source = subprocess.run(["git", "show", f"{A_REV}:perception/render_organ_rgb.py"], check=True, capture_output=True, encoding="utf-8").stdout
    prior = subprocess.run(["git", "show", f"{A_REV}:perception/organ_priors.yaml"], check=True, capture_output=True, encoding="utf-8").stdout
    (folder / "organ_priors.yaml").write_text(prior, encoding="utf-8")
    provenance["prior_sha256"] = hashlib.sha256(prior.encode()).hexdigest()
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "extract_mesh")
    namespace = {"np": np, "ndimage": ndimage, "load_mesh": load_organ_mesh}
    exec(compile(ast.Module(body=[function], type_ignores=[]), f"A/{A_REV}/extract_mesh", "exec"), namespace)
    image = nib.load(label_file)
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Expected millimetre NIfTI affine, as in A's code")
    labels = np.asanyarray(image.dataobj)
    value = provenance["liver_value"]
    bounds = ndimage.find_objects(labels)[value-1]
    target = folder / (label_file.name.split(".")[0]+"_liver.npz")
    mesh = namespace["extract_mesh"](labels, bounds, value, image.affine, target)
    provenance.update(A_commit=A_REV, extraction_source_sha256=hashlib.sha256(ast.get_source_segment(source, function).encode()).hexdigest(),
                      mesh_path=target.as_posix(), mesh_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), vertices=mesh.n_vertices, faces=len(mesh.faces))
    (folder / "source.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/contact_organ/source"))
    parser.add_argument("--label-file", type=Path)
    args = parser.parse_args()
    prepare(args.out, args.label_file)


if __name__ == "__main__":
    main()
