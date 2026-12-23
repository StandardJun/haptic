"""Show one reproducibly selected case of each observed whole-frame/tile outcome."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from perception.collect_proposal_geometry import OUT as GEOMETRY
from perception.collect_ureter_tiles import OUT, key
from perception.dsad_data import safe_path
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_organ_detector import DSAD, box_iou
from perception.proposal_geometry import shortlist
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.ureter_tiles import review_boxes


def plot():
    groups = defaultdict(list)
    for row in read_csv(OUT/"cohort_comparison.csv"):
        if row["native_matched"] == "True":
            groups["Tile hit retained"].append(row)
        if int(row["native_pool_rank"]) and row["native_matched"] == "False":
            groups["Tile hit dropped"].append(row)
        if int(row["full_pool_rank"]) and not int(row["native_pool_rank"]):
            groups["Whole-frame hit only"].append(row)
    chosen = [sorted(group, key=lambda r:r["sample"])[(len(group)-1)//2] for group in groups.values()]
    if not chosen:
        return
    records = {r["sample_id"]:r for r in load_frames(DSAD/"prepared/validation.jsonl")}
    references = {key(r):r for r in load_frames(GEOMETRY/"real.jsonl")}
    predictions = {key(r):r for r in load_frames(OUT/"ureter.jsonl")}
    fig, axes = plt.subplots(1, len(chosen), figsize=(5.1*len(chosen), 5.4), squeeze=False)
    colors = ("white","#00cbe8","#ffb845")
    styles = ("-","--","-.")
    for ax, title, selected in zip(axes[0], groups, chosen, strict=True):
        rec = records[selected["sample"]]
        k = ("real", rec["frame_group_id"], "")
        f, p = references[k], predictions[k]
        gt = rec["target_bbox_xyxy"]
        method = "full" if title == "Whole-frame hit only" else "native"
        pool = p[method]
        best = max(pool, key=lambda proposal:box_iou(gt, proposal["box"]))
        original = [b for _, _, b in shortlist(f["primary"], f["auxiliary"], "midpoint_reserve")]
        _, emitted = review_boxes(original, pool)
        with Image.open(safe_path(DSAD, rec["image_path"])) as image:
            ax.imshow(image.convert("RGB"))
        for box, color, style in zip((gt, best["box"], emitted["box"] if emitted else None), colors, styles, strict=True):
            if box:
                x,y,r,b = box
                ax.add_patch(Rectangle((x,y), r-x, b-y, fill=False, edgecolor=color, lw=2., ls=style))
        rank = selected[method+"_pool_rank"]
        ax.set(title=f"{title}\n{rec['sample_id']}  |  pool rank {rank}, IoU {box_iou(gt, best['box']):.2f}",
               xlabel="Image x (px)", ylabel="Image y (px)")
    handles = [Line2D([0],[0], color=c, ls=s, lw=2., label=l) for c,s,l in zip(colors, styles,
               ("Annotated ureter","Best candidate by GT IoU","Candidate inserted for review"), strict=True)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.08), ncol=3,
               facecolor="#28313a", labelcolor="white")
    fig.text(.5,.043,"DSAD: Carstens et al., CC BY 4.0. HAPTIC overlays. Median sample ID per displayed outcome.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.25, wspace=.24)
    fig.savefig(OUT/"examples.png", dpi=130, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    write_json(OUT/"examples.json", {title:row["sample"] for title,row in zip(groups, chosen, strict=True)})


if __name__ == "__main__":
    plot()
