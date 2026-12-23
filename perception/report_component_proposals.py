"""Compare matched validation targets and contacts before recommending a proposal grouping."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.compare_component_proposals import GROUPS, OUT, RULE
from perception.dense_locator import review_boxes
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS, safe_path
from perception.evaluate_organ_detector import DSAD, box_iou, matched_ranks
from perception.report_organ_detector import read_csv
from perception.report_surface_contacts import contact_scores, surface_scores
from perception.train_vision import write_json
from perception.validate_rgb_surface import OUT as BASE, ROOT, frozen_validation
from perception.vision_cache import sha256


def summarize(group, grouping):
    rows = [g[grouping] for g in group]
    hits = [r["reason"] == "top1_hit" for r in rows]
    baseline = [g["union"]["reason"] == "top1_hit" for g in group]
    partial = [r for r in rows if r["reason"] == "partial_overlap_below_iou"]
    counts = Counter(r["reason"] for r in rows)
    f1, dice = [], []
    for label in LABELS:
        targets = [r for r in rows if r["target"] == label]
        guesses = [r for r in rows if r["label"] == label]
        if targets:
            f1.append(2 * sum(r["target"] == label for r in guesses) / (len(targets) + len(guesses)))
            dice.append(np.mean([float(r["dice"]) for r in targets]))
    return {"grouping": grouping, "targets": len(rows), "hits": sum(hits), "top1": sum(hits)/len(rows),
            "top3_hits": sum(int(r["rank"]) > 0 for r in rows), "name_hits": sum(r["label"] == r["target"] for r in rows),
            "macro_f1": float(np.mean(f1)), "macro_dice": float(np.mean(dice)),
            "recovered": sum(h and not b for h,b in zip(hits, baseline)),
            "lost": sum(b and not h for h,b in zip(hits, baseline)),
            "partial": len(partial), "partial_oversize_2x": sum(float(r["best_area_ratio"]) > 2 for r in partial),
            "rank_2_or_3": counts["target_at_rank_2_or_3"], "disjoint": counts["all_disjoint"], "missing": counts["no_proposal"]}


def geometry_results(root, baseline_cfg, sim, protocol, grouping, inset_px=0):
    projection = json.loads((root / "projection_config.json").read_text())
    if (projection.get("grouping", "union") != grouping or projection.get("contact_inset_px", 0) != inset_px
            or projection["frozen_sha256"] != protocol["frozen_sha256"] or projection["test_accessed"]
            or projection["segmenter_sha256"] != protocol["segmenter_sha256"]
            or projection["detector"]["sha256"] != protocol["detector_sha256"]
            or projection["manifest_sha256"] != protocol["sim_manifests"][ROOT.name]):
        raise ValueError("Unexpected model, projection protocol or validation split")
    cfg = json.loads((root / "contact_config.json").read_text())
    if (sha256(root / "surfaces.csv") != cfg["surfaces_sha256"] or
            {k:v for k,v in cfg.items() if k != "surfaces_sha256"} != baseline_cfg):
        raise ValueError("Contact configuration or scene pairing differs")
    rows = read_csv(root / "surfaces.csv")
    by_sample = {r["sample"]: r for r in rows}
    eps = read_csv(root / "episodes.csv")
    traces = {(e["sample"], e["arm"]): e for e in eps}
    if (set(by_sample) != set(sim) or len(rows) != len(sim) or len(eps) != len(sim)*len(cfg["arms"])
            or len(eps) != len(traces)):
        raise ValueError("Mismatched canonical frames or arm coverage")
    for name, row in by_sample.items():
        rgb = sim[name][grouping]
        if (abs(float(row["native_dice"]) - float(rgb["dice"])) > 1e-6
                or abs(float(row["box_iou"]) - float(rgb["top_iou"])) > 1e-7 or row["predicted_label"] != rgb["label"]):
            raise ValueError("Independent 2D and 3D inference disagree")
        with np.load(root / row["gt_region"]) as ref, np.load(root / row["auto_region"]) as pred:
            gt, auto = ref["allowed_vertices"], pred["allowed_vertices"]
        for arm in cfg["arms"]:
            ep = traces[name, arm]
            vertices = np.array(json.loads(ep["vertex_ids"]), dtype=int)
            allowed = gt if arm == "gt_mask_gt_prior" else auto
            if (int(ep["contacts"]) != len(vertices) or len(vertices) != min(cfg["budget"], int(allowed.sum()))
                    or int(ep["outside_gt"]) != int((~gt[vertices]).sum()) or not allowed[vertices].all()
                    or len(np.unique(vertices)) != len(vertices) or np.any(vertices < 0)):
                raise ValueError("Stored contact trace disagrees with the original vertex IDs")
    oracle = {r["sample"]: r["vertex_ids"] for r in eps if r["arm"] == "gt_mask_gt_prior"}
    return {"surface": surface_scores(rows),
            "occlusion": {v: surface_scores([r for r in rows if r["occluded"] == v]) for v in ("False", "True")},
            "arms": {arm: contact_scores([e for e in eps if e["arm"] == arm]) for arm in cfg["arms"]}}, oracle


def plot_examples(out, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    real = {r["sample_id"]: r for r in map(json.loads, (DSAD / "prepared/validation.jsonl").read_text().splitlines())}
    sim = {r["sample"]: r for r in json.loads((ROOT / "manifest.json").read_text())["rows"] if r["split"] == "validation"}
    chosen = []
    for panel, axis, value, recovered, title in (
        ("real", "quartile", "1", True, "Small DSAD target recovered"),
        ("real", "all", "all", False, "DSAD target lost"),
        ("sim", "all", "all", False, "AMOS target lost")):
        candidates = [g for g in groups[panel, axis, value] if (g["union"]["reason"] != "top1_hit") == recovered
                      and (g["split"]["reason"] == "top1_hit") == recovered]
        if candidates:
            candidates.sort(key=lambda g: (abs(float(g["split"]["top_iou"]) - float(g["union"]["top_iou"])),
                                           g["union"]["sample"]))
            chosen.append((panel, title, candidates[len(candidates)//2]))
    if not chosen:
        return []
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.3*len(chosen), 4.2), squeeze=False)
    colors = ("#f9fcff", "#28cdef", "#ffae29")
    for ax, (panel, title, group) in zip(axes[0], chosen):
        r = group["union"]
        name = r["sample"]
        if panel == "real":
            row = real[name]
            path, box = safe_path(DSAD, row["image_path"]), row["target_bbox_xyxy"]
        else:
            row = sim[name]
            path = ROOT / row["rgb"]
            with Image.open(ROOT / row["mask"]) as image:
                box = image.convert("L").getbbox()
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        for coords, color, style in zip((box, literal_eval(r["top_box"] or "None"),
                                         literal_eval(group["split"]["top_box"] or "None")), colors, ("-", "--", "-.")):
            if coords:
                x,y,x1,y1 = coords
                ax.add_patch(Rectangle((x,y),x1-x,y1-y,fill=False,color=color,linewidth=1.8,linestyle=style))
        ax.set_title(f"{title}\n{r['organ']} | IoU {float(r['top_iou']):.2f} → {float(group['split']['top_iou']):.2f}",
                     fontsize=10)
        ax.set(xlabel="Image x (px)", ylabel="Image y (px)")
    legend = [Line2D([], [], color=c, linestyle=s, label=l) for c,s,l in zip(
        colors, ("-", "--", "-."), ("Annotated target", "Union proposal", "Separate proposal"))]
    fig.legend(handles=legend, loc="lower center", ncol=3, facecolor="#333b45", labelcolor="white",
               framealpha=1, bbox_to_anchor=(.5,.075))
    fig.text(.5,.018,"DSAD: Carstens et al., CC BY 4.0.  AMOS: Ji et al., CC BY-SA 4.0.  Bounding boxes added.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.18,1,1))
    fig.savefig(out / "paired_examples.png", dpi=145)
    plt.close(fig)
    return [group["union"]["sample"] for _, _, group in chosen]


def evaluate_review_boxes(out, paired, smallest, protocol):
    _, _, archive, _ = frozen_validation()
    files = [archive / "paired.csv", archive.parent / "offset/paired.csv"]
    if [sha256(p) for p in files] != protocol["reference_sha256"]:
        raise ValueError("Review reference annotations differ")
    frames = defaultdict(list)
    for path in files:
        for r in read_csv(path):
            frames[r["panel"], r["frame"], r["background"]].append(r)
    rows, groups = [], defaultdict(list)
    for (panel, frame, background), targets in frames.items():
        rankings = []
        for r in targets:
            group = paired[panel, r["sample"], background]
            union = literal_eval(group["union"]["candidate_boxes"])
            hybrid = literal_eval(group["hybrid"]["candidate_boxes"])
            boxes = review_boxes(union, hybrid, protocol["candidate_limit"])
            if boxes[:1] != union[:1]:
                raise ValueError("Review list changed the primary target")
            rankings.append(boxes)
        if any(boxes != rankings[0] for boxes in rankings):
            raise ValueError("Review proposals must be identical for every annotation in a frame")
        boxes = rankings[0]
        matches = matched_ranks(np.array([[box_iou(literal_eval(r["box"]), b) for b in boxes] for r in targets]))
        for r, rank in zip(targets, matches, strict=True):
            row = {"panel": panel, "sample": r["sample"], "frame": frame, "background": background,
                   "union_rank": int(r["matched_rank_at_3"]), "review_rank": int(rank), "review_boxes": boxes}
            rows.append(row)
            groups[panel, "all"].append(row)
            if panel == "real" and r["sample"] in smallest:
                groups[panel, "smallest_quartile"].append(row)
    write_csv(out / "review_boxes.csv", rows)
    return [{"panel": panel, "subset": subset, "targets": len(rs),
             "base_top3_hits": sum(r["union_rank"] > 0 for r in rs),
             "review_top3_hits": sum(r["review_rank"] > 0 for r in rs),
             "recovered": sum(r["review_rank"] > 0 and r["union_rank"] == 0 for r in rs),
             "lost": sum(r["review_rank"] == 0 and r["union_rank"] > 0 for r in rs)}
            for (panel,subset), rs in groups.items()]


def report(out):
    protocol = json.loads((out / "protocol.json").read_text())
    if protocol["selection_rule"] != RULE or protocol["test_accessed"]:
        raise ValueError("Incorrect grouping protocol")
    paired = defaultdict(dict)
    for r in read_csv(out / "paired.csv"):
        group = paired[r["panel"], r["sample"], r["background"]]
        if r["grouping"] in group:
            raise ValueError("Duplicate proposal grouping")
        group[r["grouping"]] = r
    groups = defaultdict(list)
    real = []
    sim = {}
    for (panel, name, _), group in paired.items():
        if set(group) != set(GROUPS):
            raise ValueError("Incomplete proposal pairing")
        r = group["union"]
        groups[panel, "all", "all"].append(group)
        if panel == "sim":
            sim[name] = group
        if panel == "real":
            real.append(group)
            for key in ("subject", "organ"):
                groups[panel, key, r[key]].append(group)
    real.sort(key=lambda g: (int(g["union"]["gt_area"]), g["union"]["sample"]))
    for quartile, idxs in enumerate(np.array_split(np.arange(len(real)), 4), 1):
        groups["real", "quartile", str(quartile)] = [real[i] for i in idxs]
    table = [{"panel": p, "axis": k, "value": v, **summarize(rows, mode)}
             for (p,k,v), rows in groups.items() for mode in GROUPS]
    write_csv(out / "groups.csv", table)
    by_panel = {mode: {r["panel"]: r for r in table if r["axis"] == "all" and r["grouping"] == mode} for mode in GROUPS}
    q1 = {r["grouping"]: r for r in table if r["axis"] == "quartile" and r["value"] == "1"}
    cfg = json.loads((BASE / "contact_config.json").read_text())
    del cfg["surfaces_sha256"]
    geometry, oracles = {}, {}
    for mode in GROUPS:
        geometry[mode], oracles[mode] = geometry_results(BASE if mode == "union" else out / mode, cfg, sim, protocol, mode)
    inset_path = out / "union_inset1"
    inset, inset_oracle = geometry_results(inset_path, cfg, sim, protocol, "union", inset_px=1)
    if inset_oracle != oracles["union"] or any(oracle != oracles["union"] for oracle in oracles.values()):
        raise ValueError("GT contact trajectories changed between groupings")
    for row in read_csv(inset_path / "surfaces.csv"):
        name = row["sample"] + ".png"
        if sha256(inset_path / "masks" / name) != sha256(BASE / "masks" / name):
            raise ValueError("Contact erosion changed a raw model mask")
        with np.load(inset_path / row["auto_region"]) as eroded, np.load(BASE / row["auto_region"]) as raw:
            if (eroded["allowed_vertices"] & ~raw["allowed_vertices"]).any():
                raise ValueError("Inset unexpectedly added contact vertices")
    def outside_rate(mode):
        auto = geometry[mode]["arms"]["auto_mask_rgb_prior"]
        return auto["outside_gt"] / auto["contacts"]
    eligible = ["union"]
    for mode in ("split", "hybrid"):
        if (by_panel[mode]["real"]["hits"] > by_panel["union"]["real"]["hits"] and q1[mode]["hits"] > q1["union"]["hits"]
                and all(by_panel[mode][p]["hits"] >= by_panel["union"][p]["hits"] for p in by_panel[mode] if p != "real")
                and geometry[mode]["surface"]["area_iou"] >= geometry["union"]["surface"]["area_iou"]
                and outside_rate(mode) <= outside_rate("union")):
            eligible.append(mode)
    selected = max(eligible, key=lambda mode: (by_panel[mode]["real"]["hits"], q1[mode]["hits"]))
    examples = plot_examples(out, groups)
    review = evaluate_review_boxes(out, paired, {g["union"]["sample"] for g in groups["real", "quartile", "1"]}, protocol)
    write_json(out / "conclusion.json", {"selected": selected, "eligible": eligible, "selection_rule": RULE,
               "panels": by_panel, "smallest_quartile": q1, "geometry": geometry,
               "contact_only_inset_1px": inset, "oracle_traces_identical": True,
               "example_samples_median_absolute_iou_change_within_transition": examples,
               "exploratory_primary_preserving_review": review,
               "protocol_sha256": sha256(out / "protocol.json")})
    print(f"Selected {selected}. See {out / 'conclusion.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    report(parser.parse_args().out)
