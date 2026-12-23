"""Collect paired full-frame and native-tile ureter proposals on validation RGB only."""

import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from perception.adaptation_data import backgrounds
from perception.collect_proposal_geometry import OUT as GEOMETRY
from perception.dense_locator import DenseLocator, FORMAT, SIZE
from perception.dsad_data import SOURCE_ORGANS, safe_path
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, box_iou, sim_frames
from perception.proposal_geometry import shortlist
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.ureter_tiles import BATCH, OVERLAP, find_ureters, windows
from perception.validate_rgb_surface import ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

OUT = Path("results/perception_ureter_tiles")
SHARDS = ("ureter", "canonical_background", "novel", "offset", "other_real")
GATE = ("Consider native tiles for review only if the ureter-channel pool at IoU>=.50 on the 64 "
        "exceeds the full-frame pool, final top3 on the 64 exceeds baseline and full-frame addition, "
        "top3 on all ureters and real overall do not decrease vs baseline, and each generated panel "
        "preserves baseline top1 and one-to-one top3. Keep automatic first source fixed.")


def key(frame):
    return frame["panel"], frame["frame"], frame["background"]


def cohort(frames):
    supplied = {r["sample"] for r in read_csv(GEOMETRY/"miss_pool.csv")
                if r["organ"] == "ureter" and r["old_cause"] == "disjoint"}
    reproduced = set()
    for f in frames:
        for target in f["targets"]:
            if target["organ"] != "ureter" or not f["primary"]:
                continue
            if all(box_iou(target["box"], p["box"]) == 0 for p in f["primary"]):
                reproduced.add(target["sample"])
                old = shortlist(f["primary"], f["auxiliary"], "midpoint_reserve")
                if any(box_iou(target["box"], b) >= .5 for _, _, b in old):
                    raise ValueError("Target already recovered by the baseline")
    if reproduced != supplied or len(supplied) != 64:
        raise ValueError("Prior 64-case cohort changed")
    return sorted(supplied)


def real_inputs(frames, records):
    for f in frames:
        r = records[f["targets"][0]["sample"]]
        if r["frame_group_id"] != f["frame"] or r["surgery_id"] != f["subject"]:
            raise ValueError("Unexpected DSAD frame")
        with Image.open(safe_path(DSAD, r["image_path"])) as im:
            yield im.convert("RGB"), f


def sim_inputs(stream, frames):
    refs = {key(f): f for f in frames}
    for im, annotations, meta in stream:
        f = refs.pop(key(meta))
        for (ann, _), target in zip(annotations, f["targets"], strict=True):
            if ann["sample"] != target["sample"] or list(ann["box"]) != target["box"]:
                raise ValueError("Changed generated image/annotation pair")
        yield im, f
    if refs:
        raise ValueError("Missing generated images")


def collect():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, dense, _, prior = frozen_validation()
    selection = json.loads((GEOMETRY/"selection.json").read_text("utf-8"))
    real_manifest = DSAD/"prepared/validation.jsonl"
    novel = ROOT.with_name("rendered_novel_views")
    inputs = {shard: sha256(GEOMETRY/(shard+".jsonl")) for shard in selection["input_sha256"]}
    if (selection["method"] != "midpoint_reserve" or inputs != selection["input_sha256"]
            or sha256(real_manifest) != prior["real_manifest_sha256"]
            or sha256(dense["detector"]) != dense["sha256"]
            or any(sha256(p/"manifest.json") != prior["sim_manifests_sha256"][p.name] for p in (ROOT, novel))):
        raise ValueError("Baseline, detector or validation manifest differs from frozen artifacts")
    saved = torch.load(dense["detector"], map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["structures"] != list(SOURCE_ORGANS):
        raise ValueError("Wrong structure detector")
    model = DenseLocator(saved["backbone"])
    model.load_state_dict(saved["model"], strict=True)
    model.eval().to(device)
    real = load_frames(GEOMETRY/"real.jsonl")
    records = {r["sample_id"]: r for r in load_frames(real_manifest)}
    ureter = [f for f in real if any(t["organ"] == "ureter" for t in f["targets"])]
    ureter_keys = {key(f) for f in ureter}
    donors = backgrounds(VisionDataset(DSAD, "validation", 512), 2, SEED)
    if json.loads(json.dumps([d for d, _ in donors])) != prior["backgrounds"]:
        raise ValueError("Changed background donors")
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = dict(seed=SEED, device=device, split="validation", test_accessed=False,
                    model_sha256=dense["sha256"], geometry_sha256=sha256(GEOMETRY/"selection.json"),
                    reference_shards=inputs, cohort=cohort(real), tile_size=list(SIZE), overlap_min=OVERLAP,
                    batch=BATCH, score_threshold=.30, grouping="hybrid", merge_nms=.50,
                    match_iou=.50, final_limit=3, gate=GATE, fixed_policy="review_boxes",
                    impl_sha256=sha256(Path(__file__).with_name("ureter_tiles.py")),
                    control="resize to model size then bilinear restore to native dimensions; same grid on real ureter frames")
    path = OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != protocol:
        raise ValueError("Stored experiment has a different protocol")
    write_json(path, protocol)
    streams = {"ureter": real_inputs(ureter, records),
               "other_real": real_inputs([f for f in real if key(f) not in ureter_keys], records)}
    for part, source in (("canonical_background", sim_frames(ROOT, "sim", donors)),
                         ("novel", sim_frames(novel, "novel")), ("offset", offset_frames(donors=donors))):
        streams[part] = sim_inputs(source, load_frames(GEOMETRY/(part+".jsonl")))
    print("Verified target cohort and frozen validation inputs. Device", device, flush=True)
    for part in SHARDS:
        dest = OUT/(part+".jsonl")
        if dest.exists():
            continue
        partial = dest.with_suffix(".partial")
        with partial.open("w", encoding="utf-8") as out:
            for i, (im, f) in enumerate(streams[part], 1):
                row = {k: f[k] for k in ("panel", "frame", "subject", "background")}
                row.update(size=im.size, tiles=len(windows(im.size)))
                order = ("full", "native") if i % 2 else ("native", "full")
                for method in order:
                    start = perf_counter()
                    row[method] = find_ureters(model, im, device, tiled=method == "native")
                    row[method+"_ms"] = 1000*(perf_counter()-start)
                if part == "ureter":
                    control = im.resize(SIZE, Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
                    row["lowpass"] = find_ureters(model, control, device, tiled=True)
                out.write(json.dumps(row, allow_nan=False)+"\n")
                if i % 150 == 0:
                    print(part, i, flush=True)
                    out.flush()
        partial.replace(dest)
        print("finished", part, i, flush=True)


if __name__ == "__main__":
    collect()
