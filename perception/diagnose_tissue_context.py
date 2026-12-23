"""Frozen-model diagnostics on DSAD/AMOS ROIs and matched DSAD-to-AMOS appearance transfers."""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from perception.diagnose_liver_rgb import measure, paired_summary, write_csv
from perception.dsad_data import DSADROIDataset, LABELS, expand_roi, prepare_roi, target_bbox
from perception.evaluate_organ_rgb import BASE, JOINT, OUT, ROOT, checkpoint
from perception.train_vision import write_json
from perception.vision_cache import sha256
from perception.vision_data import normalize_image

SEED = 311
ORGANS = ("liver", "spleen", "pancreas", "stomach")
LUMA = np.array([.299, .587, .114], dtype=np.float32)
FACTORS = ("color", "texture", "context")
SIGMA = 6  # pixels at the 512 px network input
RIM = 4


def valid_area(pad):
    left, top, right, bottom = pad
    valid = np.zeros((512, 512), bool)
    valid[top:512-bottom, left:512-right] = True
    return valid


def soft_edge(region):
    padded = np.pad(region, 1)
    distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    return np.minimum(distance / RIM, 1).astype(np.float32)[..., None]


def blend(rgb, replacement, alpha):
    return np.clip(np.rint(rgb + alpha * (replacement - rgb)), 0, 255).astype(np.uint8)


def real_frame(ds, index):
    row = ds[index]
    rgb = np.rint(row["image"].transpose(1, 2, 0) * 255).astype(np.uint8)
    return rgb, row["mask"][0].astype(bool), valid_area(row["padding_ltrb"])


def sim_frame(root, row):
    with Image.open(root / row["mask"]) as im:
        mask = np.asarray(im) != 0
    with Image.open(root / row["rgb"]) as im:
        roi = expand_roi(target_bbox(mask), *im.size)
        canvas, fg, transform = prepare_roi(im.convert("RGB"), mask, roi, 512)
    with np.load(root / row["geometry"]) as geo:
        if not np.array_equal(geo["geometry_id"] == 0, mask):
            raise ValueError("Target mask differs from the saved surface")
        backdrop = transform.apply_nearest(geo["geometry_id"] < 0).astype(bool)
    return np.array(canvas), fg.astype(bool), valid_area(transform.padding), backdrop


def ablations(rgb, mask, valid):
    """Suppress one visual cue at a time, keeping padding and the other region intact."""
    yield "original", rgb
    fg = soft_edge(mask)
    y = rgb @ LUMA
    yield "no_color", blend(rgb, y[..., None], fg)
    # Normalize the convolution by mask coverage so context cannot bleed into the organ.
    support = ndimage.gaussian_filter(mask.astype(np.float32), SIGMA)
    low = ndimage.gaussian_filter(y * mask, SIGMA) / np.maximum(support, 1e-6)
    yield "no_fine_texture", blend(rgb, rgb + (low-y)[..., None], fg)
    outside = valid & ~mask
    if outside.any():
        mean = rgb[outside].mean(0, dtype=np.float64).astype(np.float32)
        yield "no_context_detail", blend(rgb, mean, soft_edge(outside))
    else:
        yield "no_context_detail", rgb


def interior_patch(region):
    distance = ndimage.distance_transform_cdt(np.pad(region, 1), metric="chessboard")[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    radius = min(96, int(distance[y, x]) - 1)
    if radius < 24:
        return None
    return (int(x-radius), int(y-radius), int(x+radius+1), int(y+radius+1))


def pick_donors(train, excluded_hashes):
    """Three distinct training surgeries chosen without model scores; same patches for all targets."""
    groups = defaultdict(list)
    for i, r in enumerate(train.records):
        if r["organ"] == "liver" and r["image_pixel_sha256"] not in excluded_hashes:
            groups[r["surgery_id"]].append(i)
    rng = np.random.default_rng(SEED)
    donors = []
    for subject in rng.permutation(sorted(groups)):
        for i in rng.permutation(groups[subject]):
            rgb, mask, valid = real_frame(train, int(i))
            usable = valid & ((rgb @ LUMA) > 15)
            tissue = interior_patch(mask & usable)
            context = interior_patch(~mask & usable)
            if tissue is None or context is None:
                continue
            def crop(box):
                x, y, right, bottom = box
                return rgb[y:bottom, x:right]
            patch = crop(tissue).astype(np.float32)
            chroma = (patch - (patch @ LUMA)[..., None]).mean((0, 1))
            # Preserve detail scale in ROI pixels and avoid discontinuities at patch repeats.
            yp = patch @ LUMA
            residual = yp - ndimage.gaussian_filter(yp, SIGMA)
            detail = np.pad(residual, ((0, 512-len(yp)), (0, 512-yp.shape[1])), mode="reflect")
            surrounding = np.array(Image.fromarray(crop(context)).resize((512, 512), Image.Resampling.BILINEAR))
            record = train.records[i]
            origin = {"subject": str(subject), "sample": record["sample_id"], "image_pixel_sha256": record["image_pixel_sha256"],
                      "tissue_roi_xyxy": tissue, "surrounding_roi_xyxy": context}
            donors.append((origin, chroma, detail, surrounding))
            break
        if len(donors) == 3:
            return donors
    raise ValueError("Insufficient eligible training-surgery donors")


def transfer_variants(rgb, mask, backdrop, donor):
    _, chroma, detail, surrounding = donor
    base = rgb.astype(np.float32)
    tissue = base[mask]
    color_shift = chroma - (tissue - (tissue @ LUMA)[:, None]).mean(0)
    texture_shift = (detail - detail[mask].mean())[..., None]
    alpha, bg_alpha = soft_edge(mask), soft_edge(backdrop)
    for size in (1, 2, 3):
        for factors in itertools.combinations(FACTORS, size):
            # Accumulate in float before rounding so the factors do not depend on application order.
            delta = np.zeros_like(base)
            if "color" in factors:
                delta += alpha * color_shift
            if "texture" in factors:
                delta += alpha * texture_shift
            if "context" in factors:
                delta += bg_alpha * (surrounding - base)
            yield "+".join(factors), np.clip(np.rint(base+delta), 0, 255).astype(np.uint8)


def summarize(rows):
    groups = defaultdict(list)
    baseline = {}
    for r in rows:
        if r["setting"] == "original":
            baseline[r["domain"], r["run"], r["sample"]] = r
        else:
            groups[r["domain"], r["run"], r["setting"]].append(r)
    reports, table = [], []
    for (domain, run, setting), after in groups.items():
        before = [baseline[domain, run, r["sample"]] for r in after]
        result = paired_summary(before, after)
        subgroups = defaultdict(list)
        for a, b in zip(before, after):
            if b["donor"]:
                subgroups[b["donor"]].append((a, b))
        donor_reports = {name: paired_summary(*zip(*pairs)) for name, pairs in subgroups.items()}
        reports.append({"domain": domain, "run": run, "setting": setting, **result, "by_donor": donor_reports})
        l = result["liver"]
        table.append({"domain": domain, "run": run, "setting": setting, "liver_n": l["n"],
                      "correct_before": l["correct_before"], "correct_after": l["correct_after"],
                      "non_liver_n": result["non_liver_n"], "false_liver_before": result["false_liver_before"],
                      "false_liver_after": result["false_liver_after"], "p_liver_before": l["p_liver_before"],
                      "p_liver_after": l["p_liver_after"], "dice_before": l["dice_before"], "dice_after": l["dice_after"]})
    return reports, table


def plot_examples(ds, sim_root, sim, donor, path):
    """Use the first eligible validation liver in each manifest, independently of predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    i = next(i for i, r in enumerate(ds.records) if r["organ"] == "liver")
    real_images = dict(ablations(*real_frame(ds, i)))
    row = next(r for r in sim["rows"] if r["split"] == "validation" and r["organ"] == "liver")
    rgb, mask, _, backdrop = sim_frame(sim_root, row)
    variants = dict(transfer_variants(rgb, mask, backdrop, donor))
    grid = [
        [(real_images[k], title) for k, title in zip(real_images,
          ("DSAD | original", "Remove surface color", "Smooth surface luminance", "Flatten surroundings"))],
        [(rgb, "AMOS | original"), (variants["color"], "Transfer mean surface color"),
         (variants["texture"], "Add tissue luminance detail"), (variants["context"], "Transfer surrounding tissue")],
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6))
    for axs, examples in zip(axes, grid):
        for ax, (im, title) in zip(axs, examples):
            ax.imshow(im)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.10, hspace=.18, wspace=.04)
    fig.text(.015, .02, "512 × 512 px input ROIs. DSAD: Carstens et al., CC BY 4.0. "
             "AMOS shapes: Ji et al., CC BY-SA 4.0. Modified for diagnostic inference.", fontsize=8)
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.inference_mode()
def run(dsad_root, sim_root, reference, out):
    ds = DSADROIDataset(dsad_root, "validation")
    train = DSADROIDataset(dsad_root, "train")
    donors = pick_donors(train, {r["image_pixel_sha256"] for r in ds.records})
    manifest = sim_root / "manifest.json"
    sim = json.loads(manifest.read_text(encoding="utf-8"))
    original = json.loads((reference / "summary.json").read_text())
    if sha256(manifest) != original["manifest_sha256"]:
        raise ValueError("Sim validation manifest differs from the original comparison")
    previous = {(r["run"], r["sample"]): r for r in json.loads((reference / "predictions.json").read_text())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    models, hashes = {}, {}
    for name in JOINT:
        model, _, digest = checkpoint(BASE / name, device)
        if digest != original["runs"][name]["sha256"]:
            raise ValueError("Checkpoint differs from the original comparison")
        models[name], hashes[name] = model, digest
    plan = {"seed": SEED, "donors": [d[0] for d in donors], "real_structures": ORGANS,
            "real_validation_manifest_sha256": sha256(ds.root / "prepared/validation.jsonl"),
            "real_train_manifest_sha256": sha256(ds.root / "prepared/train.jsonl"), "sim_manifest_sha256": sha256(manifest),
            "checkpoints": hashes, "sigma_px": SIGMA, "feather_px": RIM, "transfer_factors": FACTORS,
            "device": str(device), "optimizer_steps": 0, "test_accessed": False, "roi_gt_assisted": True}
    write_json(out / "config.json", plan)
    rows = []

    def evaluate_frame(meta, rgb, mask, valid, backdrop=None):
        if np.any(mask & ~valid) or not mask.any():
            raise ValueError("Invalid target mask or padding")
        batch = {"surgery_id": [meta["subject"]], "label": torch.tensor([LABELS.index(meta["target"])], device=device),
                 "mask": torch.from_numpy(mask)[None, None].to(device),
                 "valid_pixels": torch.from_numpy(valid)[None, None].to(device)}
        def evaluate(setting, changed, donor=""):
            # Neither the source labels nor the intervention masks are network channels.
            img = normalize_image(torch.from_numpy(changed).permute(2, 0, 1).float()/255)[None].to(device)
            for name, model in models.items():
                record = measure(model, img, batch)
                if meta["domain"] == "sim" and setting == "original":
                    old = previous[name, meta["sample"]]
                    if old["predicted"] != record["predicted"] or old["dice"] != record["dice"]:
                        raise ValueError(f"Sim baseline differs: {meta['sample']}")
                rows.append({**meta, "run": name, "setting": setting, "donor": donor, **record})
        for setting, changed in ablations(rgb, mask, valid):
            evaluate(setting, changed)
        if backdrop is not None:
            if np.any(backdrop & (~valid | mask)):
                raise ValueError("Backdrop overlaps target or padding")
            for donor in donors:
                for setting, changed in transfer_variants(rgb, mask, backdrop, donor):
                    evaluate(setting, changed, donor[0]["subject"])

    for i, r in enumerate(ds.records):
        if r["organ"] in ORGANS:
            meta = {"domain": "real", "sample": r["sample_id"], "subject": r["surgery_id"],
                    "organ": r["organ"], "target": r["label"], "view": "", "occluded": ""}
            evaluate_frame(meta, *real_frame(ds, i))
            if i % 100 == 0:
                print("DSAD", r["sample_id"], flush=True)
    for r in sim["rows"]:
        if r["split"] == "validation":
            if r["subject"] not in sim["source"]["splits"]["validation"]:
                raise ValueError("Wrong validation subject")
            meta = {"domain": "sim", **{k: r[k] for k in ("sample", "subject", "organ", "view", "occluded")},
                    "target": r["label"]}
            evaluate_frame(meta, *sim_frame(sim_root, r))
            if r["light"] == "front" and not r["occluded"] and r["view"] == 0:
                print("AMOS", r["sample"], flush=True)
    reports, table = summarize(rows)
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "paired.csv", table)
    write_json(out / "summary.json", {"conditions": reports, "predictions": len(rows)})
    plot_examples(ds, sim_root, sim, donors[0], out / "examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsad-root", type=Path, default=Path("data/dsad"))
    parser.add_argument("--sim-root", type=Path, default=ROOT / "rendered")
    parser.add_argument("--reference", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.parent / "tissue_context_seed311")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new --out to preserve the previous run")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "diagnostic"
        stage.mkdir()
        run(args.dsad_root, args.sim_root, args.reference, stage)
        stage.rename(args.out)
    print(args.out / "paired.csv")
