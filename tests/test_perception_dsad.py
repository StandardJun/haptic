"""DSAD preparation tests use synthetic images, never download clinical data."""

from copy import deepcopy
import hashlib
from io import BytesIO
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
import pytest

from perception.camera import MaskTransform
from perception.dsad_data import (DSADROIDataset, LABELS, SURGERY_SPLITS, audit_records,
                                  decode_target_mask, expand_roi, official_split, safe_path, surgery_id, target_bbox, target_label)
from perception.dsad_source import REVISION, download_file
from perception.prepare_dsad import materialize_row, prepare


def png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def source_row(sid="01", organ="liver", frame="0", value=40):
    image = np.full((20, 30, 3), value, dtype=np.uint8)
    image[0, 0] = [int(sid), len(organ), int(frame)]
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:15, 7:20] = 255
    return {"surgery_id": sid, "frame_id": frame, "organ": organ,
            "image": {"bytes": png(image), "path": None},
            "mask": {"bytes": png(mask), "path": None}, "liver": True}


@pytest.fixture
def records(tmp_path):
    result, written = [], set()
    for split, sid in (("train", "01"), ("validation", "03"), ("test", "02")):
        for i, organ in enumerate(("liver", "spleen", "pancreas", "colon")):
            record, rejection = materialize_row(tmp_path, split, i, source_row(sid, organ, str(i), 40 + i), 0.25, written)
            assert rejection is None
            result.append(record)
    return result


def write_manifests(root, records):
    prepared = root / "prepared"
    prepared.mkdir(exist_ok=True)
    for split in SURGERY_SPLITS:
        (prepared / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records if row["split"] == split), encoding="utf-8")


def test_official_surgery_split_is_complete_and_disjoint():
    groups = [set(group) for group in SURGERY_SPLITS.values()]
    assert [len(group) for group in groups] == [21, 3, 8]
    assert set.union(*groups) == set(range(1, 33))
    assert all(not groups[a] & groups[b] for a in range(3) for b in range(a))
    assert official_split("03") == "validation"
    assert official_split(32) == "test"
    assert surgery_id("4") == "04"


@pytest.mark.parametrize("bad", (0, 33, "bad", "1.0", "../1"))
def test_invalid_surgery_ids_are_not_randomly_assigned(bad):
    with pytest.raises(ValueError):
        surgery_id(bad)


def test_class_mapping_agrees_with_existing_contract():
    from haptic.contracts import ORGANS
    assert LABELS == ORGANS
    assert target_label("liver") == "liver"
    assert target_label("colon") == "other"
    with pytest.raises(ValueError):
        target_label("unreviewed_label")


def test_bbox_margin_preserves_half_open_pixel_indices():
    mask = np.zeros((20, 30), dtype=bool)
    mask[5:15, 7:20] = True
    assert target_bbox(mask) == (7, 5, 20, 15)
    assert expand_roi(target_bbox(mask), 30, 20, 0.25) == (3, 2, 24, 18)
    assert expand_roi((0, 0, 3, 3), 30, 20, 1) == (0, 0, 6, 6)
    assert target_bbox(np.zeros((4, 4))) is None
    with pytest.raises(ValueError):
        expand_roi((1, 1, 0, 3), 30, 20)
    with pytest.raises(ValueError):
        expand_roi((1, 1, 3, 3), 30, 20, -0.1)


def test_materialized_assets_and_roi_provenance_are_preserved(tmp_path, records):
    row = records[0]
    assert row["roi_gt_assisted"] is True
    assert row["roi_origin"] == "ground_truth_target_bbox_with_context"
    assert row["roi_xyxy"] == [3, 2, 24, 18]
    assert row["mask_foreground_pixels"] == 130
    assert (tmp_path / row["image_path"]).read_bytes() == source_row()["image"]["bytes"]
    assert len(list((tmp_path / "raw/masks").rglob("*.png"))) == 1  # content dedup only, not label dedup


def test_empty_target_is_reported_not_given_a_fake_roi(tmp_path):
    row = source_row()
    row["mask"]["bytes"] = png(np.zeros((20, 30), dtype=np.uint8))
    prepared, rejected = materialize_row(tmp_path, "train", 0, row, 0.25, set())
    assert prepared is None
    assert rejected["reason"] == "empty_target_mask"


def test_wrong_shape_and_soft_annotation_are_rejected(tmp_path):
    for mask in (np.zeros((10, 10), dtype=np.uint8), np.full((20, 30), 128, dtype=np.uint8)):
        row = source_row()
        row["mask"]["bytes"] = png(mask)
        with pytest.raises(ValueError):
            materialize_row(tmp_path, "train", 0, row, 0.25, set())


def test_identical_image_and_mask_bytes_still_write_both_asset_kinds(tmp_path):
    raw = np.zeros((20, 30), dtype=np.uint8)
    raw[5:15, 7:20] = 255
    content = png(raw)
    row = source_row()
    row["image"]["bytes"] = row["mask"]["bytes"] = content
    record, _ = materialize_row(tmp_path, "train", 0, row, 0.25, set())
    assert (tmp_path / record["image_path"]).is_file()
    assert (tmp_path / record["mask_path"]).is_file()


def test_palette_antialias_is_binarized_with_fixed_threshold():
    indexed = Image.fromarray(np.array([[0, 1, 2, 3]], dtype=np.uint8), mode="P")
    palette = [0] * 768
    for i, gray in enumerate((0, 51, 128, 255)):
        palette[3*i:3*i+3] = [gray] * 3
    indexed.putpalette(palette)
    indexed.info["transparency"] = bytes([255] * 256)
    mask, info = decode_target_mask(indexed)
    assert_array_equal(mask, [[False, False, True, True]])
    assert info["mask_threshold"] == 128
    assert info["mask_intermediate_pixels"] == 2


def test_binary_01_mask_stays_foreground_and_transparent_pixels_are_background():
    mask, info = decode_target_mask(Image.fromarray(np.array([[0, 1]], dtype=np.uint8)))
    assert_array_equal(mask, [[False, True]])
    assert info["mask_threshold"] == 1
    image = Image.fromarray(np.array([[[255,255,255,0], [255,255,255,255]]], dtype=np.uint8))
    mask, _ = decode_target_mask(image)
    assert_array_equal(mask, [[False, True]])


def test_audit_counts_all_labels_without_cross_split_leakage(records):
    report = audit_records(records)
    assert report["rows"] == 12
    assert report["unique_decoded_images"] == 12
    assert report["cross_split_exact_image_duplicates"] == 0
    assert report["class_counts"]["train"] == dict.fromkeys(LABELS, 1)


def test_audit_rejects_surgery_leakage_and_duplicate_images(records):
    changed = deepcopy(records)
    changed[0]["split"] = "test"
    with pytest.raises(ValueError, match="Surgery split"):
        audit_records(changed)
    changed = deepcopy(records)
    changed[-1]["image_pixel_sha256"] = changed[0]["image_pixel_sha256"]
    with pytest.raises(ValueError, match="Identical decoded image"):
        audit_records(changed)
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        audit_records(records + [records[0]])


def test_missing_class_is_detected_instead_of_hidden(records):
    reduced = [row for row in records if not (row["split"] == "validation" and row["label"] == "spleen")]
    with pytest.raises(ValueError, match="classes are absent"):
        audit_records(reduced)


def test_roi_loader_is_unmasked_and_keeps_projection_coordinates(tmp_path, records):
    write_manifests(tmp_path, records)
    data = DSADROIDataset(tmp_path, "train", image_size=32)
    sample = data[0]
    assert len(data) == 4
    assert sample["image"].shape == (3, 32, 32)
    assert sample["mask"].shape == (1, 32, 32)
    assert sample["image"].dtype == np.float32
    assert set(np.unique(sample["mask"])) == {0, 1}
    assert sample["label"] == 0
    left, top, right, bottom = sample["padding_ltrb"]
    assert sample["image"][:, top + 1, left + 1].sum() > 0
    assert sample["mask"][0, top + 1, left + 1] == 0  # RGB outside the target was NOT erased.
    assert not sample["mask"][0, 0].any()
    tf = MaskTransform(tuple(sample["source_shape"]), tuple(sample["roi_xyxy"]),
                       tuple(sample["resized_shape"]), tuple(sample["padding_ltrb"]))
    uv, inside = tf.source_to_mask([[10., 10.]])
    assert inside[0]
    assert_allclose(tf.mask_to_source(uv), [[10, 10]])
    u, v = np.floor(uv[0] + 0.5).astype(int)
    assert sample["mask"][0, v, u] == 1


def test_loader_rejects_path_escape_and_wrong_split(tmp_path, records):
    with pytest.raises(ValueError, match="escapes"):
        safe_path(tmp_path, "../outside.png")
    changed = deepcopy(records)
    changed[0]["surgery_id"] = "03"
    write_manifests(tmp_path, changed)
    with pytest.raises(ValueError, match="wrong surgery split"):
        DSADROIDataset(tmp_path, "train")


@pytest.fixture
def parquet_source(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    files = []
    for split, sid in (("train", "01"), ("validation", "03"), ("test", "02")):
        rows = [source_row(sid, organ, str(i), 40 + i) for i, organ in enumerate(("liver", "spleen", "pancreas", "colon"))]
        relative = f"single_organ/{split}.parquet"
        path = tmp_path / "source" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
        files.append({"path": relative, "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (tmp_path / "source/source.lock.json").write_text(json.dumps({"revision": REVISION, "files": files}), encoding="utf-8")
    return tmp_path


def test_parquet_to_prepared_manifests_and_dataset(parquet_source):
    summary = prepare(parquet_source, require_official_counts=False, preview=False)
    assert summary["status"] == "ready"
    assert summary["rows"] == 12
    assert summary["excluded_rows"] == 0
    for split in SURGERY_SPLITS:
        data = DSADROIDataset(parquet_source, split, image_size=32)
        assert len(data) == 4
        assert data[3]["label"] == 3
    splits = json.loads((parquet_source / "prepared/splits.json").read_text(encoding="utf-8"))
    assert splits["random_frame_split"] is False
    assert "GT-assisted" in (parquet_source / "prepared/dataset_card.md").read_text(encoding="utf-8")


def test_corrupt_source_is_rejected_before_preparation(parquet_source):
    (parquet_source / "source/single_organ/train.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        prepare(parquet_source, require_official_counts=False, preview=False)


def test_incomplete_source_cannot_claim_official_dataset(parquet_source):
    with pytest.raises(ValueError, match="row count differs"):
        prepare(parquet_source, preview=False)


def test_published_dataset_verifier_reads_assets_and_loader(parquet_source):
    from perception.verify_dsad import verify
    prepare(parquet_source, require_official_counts=False, preview=False)
    report = verify(parquet_source, require_official_counts=False)
    assert report["status"] == "verified"
    assert report["rows"] == 12
    assert report["loader_samples_checked"] == 12
    assert report["asset_hashes_checked"] == report["unique_materialized_assets"]
    assert report["training_started"] is False


def test_published_dataset_verifier_rejects_tampered_asset(parquet_source):
    from perception.verify_dsad import verify
    prepare(parquet_source, require_official_counts=False, preview=False)
    row = json.loads((parquet_source / "prepared/train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (parquet_source / row["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(parquet_source, require_official_counts=False)


def test_prepared_arrays_batch_with_torch_without_training(tmp_path, records):
    torch = pytest.importorskip("torch")
    write_manifests(tmp_path, records)
    loader = torch.utils.data.DataLoader(DSADROIDataset(tmp_path, "train", 32), batch_size=2, num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["mask"].shape == (2, 1, 32, 32)
    assert batch["label"].dtype == torch.int64


class Response(BytesIO):
    def __init__(self, content, status, content_range):
        super().__init__(content)
        self.status = status
        self.headers = {"Content-Range": content_range}


@pytest.mark.parametrize("offset", (0, 5))
def test_downloader_resumes_and_verifies_checksum(tmp_path, monkeypatch, offset):
    payload = b"PAR1-synthetic-file-PAR1"
    entry = {"path": "single_organ/train.parquet", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    target = tmp_path / "source/single_organ/train.parquet"
    target.parent.mkdir(parents=True)
    if offset:
        target.with_suffix(".parquet.partial").write_bytes(payload[:offset])
    requests = []

    def open_response(request, timeout):
        requests.append(request.get_header("Range"))
        return Response(payload[offset:], 206, f"bytes {offset}-{len(payload)-1}/{len(payload)}")

    monkeypatch.setattr("perception.dsad_source.urlopen", open_response)
    assert download_file(entry, tmp_path) == target
    assert target.read_bytes() == payload
    assert requests == [f"bytes={offset}-"]


def test_downloader_does_not_append_ignored_range(tmp_path, monkeypatch):
    payload = b"PAR1-synthetic-file-PAR1"
    entry = {"path": "single_organ/train.parquet", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    partial = tmp_path / "source/single_organ/train.parquet.partial"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(payload[:5])
    monkeypatch.setattr("perception.dsad_source.urlopen", lambda *args, **kwargs: Response(payload, 200, ""))
    with pytest.raises(ValueError, match="resume range"):
        download_file(entry, tmp_path)
    assert partial.read_bytes() == payload[:5]


def test_downloader_never_promotes_bad_checksum(tmp_path, monkeypatch):
    payload = b"PAR1-synthetic-file-PAR1"
    entry = {"path": "single_organ/train.parquet", "bytes": len(payload), "sha256": "0" * 64}
    monkeypatch.setattr("perception.dsad_source.urlopen", lambda *args, **kwargs: Response(payload, 206, f"bytes 0-{len(payload)-1}/{len(payload)}"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_file(entry, tmp_path)
    assert not (tmp_path / "source/single_organ/train.parquet").exists()
