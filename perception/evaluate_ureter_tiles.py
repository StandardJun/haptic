"""Account separately for ureter proposals, ranking, and generated-panel regressions."""

from collections import Counter, defaultdict
from ast import literal_eval
import json
from pathlib import Path

import numpy as np

from perception.collect_proposal_geometry import OUT as GEOMETRY
from perception.collect_ureter_tiles import GATE, OUT, SHARDS, key
from perception.diagnose_liver_rgb import write_csv
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_organ_detector import MATCH_IOU, box_iou, matched_ranks
from perception.evaluate_proposal_geometry import PANELS, SHARDS as BASE_SHARDS, area
from perception.proposal_geometry import shortlist
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.ureter_tiles import review_boxes, windows
from perception.vision_cache import sha256


def tile_ceiling(target, grid):
    """Highest IoU geometrically attainable by any single box contained in one tile."""
    left, top, right, bottom = target
    area = (right-left)*(bottom-top)
    return max(max(0, min(right, r)-max(left, l))*max(0, min(bottom, b)-max(top, t))/area
               for l, t, r, b in grid)


def score_frame(f, predictions, cohort):
    base = [list(b) for _, _, b in shortlist(f["primary"], f["auxiliary"], "midpoint_reserve")]
    grid = windows(predictions["size"])
    rows = []
    for method in ("baseline", "full", "lowpass", "native"):
        if method != "baseline" and method not in predictions:
            continue
        proposals = predictions.get(method, [])
        review, added = review_boxes(base, proposals)
        overlaps = np.array([[box_iou(t["box"], b) for b in review] for t in f["targets"]])
        ranks = matched_ranks(overlaps)
        if len(review) > 3 or base[:1] != review[:1]:
            raise ValueError("Review policy changed primary input or exceeded budget")
        for target, scores, rank in zip(f["targets"], overlaps, ranks, strict=True):
            areas = [box_iou(target["box"], p["box"]) for p in proposals]
            best = max(areas, default=0.)
            pool_rank = next((i for i, overlap in enumerate(areas, 1) if overlap >= MATCH_IOU), 0)
            rows.append(dict(panel=f["panel"], sample=target["sample"], frame=f["frame"],
                             subject=f["subject"], background=f["background"], organ=target["organ"],
                             cohort64=target["sample"] in cohort and f["panel"] == "real", method=method,
                             tiles=predictions["tiles"], pool_count=len(proposals), pool_best_iou=best,
                             pool_hit=bool(pool_rank), pool_rank=pool_rank, pool_overlap=best>0,
                             pool_at_030=best>=.3, pool_at_075=best>=.75,
                             pool_best_box=proposals[int(np.argmax(areas))]["box"] if areas else None,
                             tile_ceiling=tile_ceiling(target["box"], grid), added=added is not None,
                             added_iou=box_iou(target["box"], added["box"]) if added else 0.,
                             first=bool(len(scores) and scores[0]>=MATCH_IOU), matched=bool(rank),
                             rank=int(rank), review_best_iou=max(scores, default=0.), boxes=review))
    return rows


def summarize(rows):
    n = len(rows)
    return dict(n=n, proposals_any=sum(r["pool_count"]>0 for r in rows),
                mean_count=float(np.mean([r["pool_count"] for r in rows])),
                positive_overlap=sum(r["pool_overlap"] for r in rows),
                pool_at_030=sum(r["pool_at_030"] for r in rows),
                pool_hits=sum(r["pool_hit"] for r in rows),
                pool_top3=sum(0<r["pool_rank"]<=3 for r in rows),
                pool_top1=sum(r["pool_rank"]==1 for r in rows),
                pool_at_075=sum(r["pool_at_075"] for r in rows),
                ceiling_below_050=sum(r["tile_ceiling"]<.5 for r in rows),
                inserts=sum(r["added"] for r in rows),
                inserted_hits=sum(r["added_iou"]>=MATCH_IOU for r in rows),
                first=sum(r["first"] for r in rows), matched=sum(r["matched"] for r in rows),
                gained=sum(r["matched"] and not r["baseline_hit"] for r in rows),
                lost=sum(not r["matched"] and r["baseline_hit"] for r in rows))


def evaluate():
    protocol = json.loads((OUT/"protocol.json").read_text("utf-8"))
    if (protocol["gate"] != GATE or protocol["test_accessed"]
            or protocol["impl_sha256"] != sha256(Path(__file__).with_name("ureter_tiles.py"))
            or protocol["geometry_sha256"] != sha256(GEOMETRY/"selection.json")):
        raise ValueError("Validation protocol changed")
    cohort = set(protocol["cohort"])
    protocol_shards = protocol["reference_shards"]
    if any(sha256(GEOMETRY/(s+".jsonl")) != protocol_shards[s] for s in BASE_SHARDS):
        raise ValueError("Changed baseline predictions")
    refs = {key(f): f for s in BASE_SHARDS for f in load_frames(GEOMETRY/(s+".jsonl"))}
    ureter_sizes = sorted((area(t["box"]), t["sample"]) for f in refs.values() if f["panel"]=="real"
                         for t in f["targets"] if t["organ"]=="ureter")
    quartile = {sample:1+4*i//len(ureter_sizes) for i, (_,sample) in enumerate(ureter_sizes)}
    reference = {(r["panel"], r["sample"], r["background"]): r for r in read_csv(GEOMETRY/"paired.csv")
                 if r["method"] == "midpoint_reserve"}
    bins = defaultdict(list)
    cohort_rows = []
    paired = []
    timings = defaultdict(list)
    sizes = Counter()
    grid_counts = Counter()
    for shard in SHARDS:
        for i, predictions in enumerate(load_frames(OUT/(shard+".jsonl"))):
            f = refs.pop(key(predictions))
            sizes[(f["panel"], tuple(predictions["size"]))] += 1
            grid_counts[(f["panel"], predictions["tiles"])] += 1
            if i >= 8:
                for m in ("full", "native"):
                    timings[(f["panel"], m)].append(predictions[m+"_ms"])
            rows = score_frame(f, predictions, cohort)
            base = {}
            for r in rows:
                sample = r["sample"]
                if r["method"] == "baseline":
                    ref = reference.pop((r["panel"], sample, r["background"]))
                    if (r["matched"] != (ref["matched"]=="True") or r["first"] != (ref["first"]=="True")
                            or r["boxes"] != [list(b) for b in literal_eval(ref["returned_boxes"])]):
                        raise ValueError("Original review boxes, order or localization changed")
                    base[sample] = r["matched"]
                r["baseline_hit"] = base[sample]
                paired.append(r)
                m, p = r["method"], r["panel"]
                bins[m, p, "all"].append(r)
                bins[m, p, "organ/"+r["organ"]].append(r)
                if p == "real" and r["organ"] == "ureter":
                    bins[m, p, "ureter/"+r["subject"]].append(r)
                if r["cohort64"]:
                    bins[m, p, "cohort64"].append(r)
                    bins[m, p, "cohort64/"+r["subject"]].append(r)
                    bins[m, p, "cohort64/size_q"+str(quartile[sample])].append(r)
                    cohort_rows.append(r)
    if refs or reference:
        raise ValueError("Validation frame or annotation missing")
    stats = {k: summarize(v) for k, v in bins.items()}
    def get(m, p="real", group="all"):
        return stats[(m, p, group)]
    if any(get(m, group="cohort64")["n"] != 64 for m in ("baseline", "full", "lowpass", "native")):
        raise ValueError("Incomplete 64-case comparison")
    def count(m, group, metric):
        return get(m, group=group)[metric]
    checks = dict(cohort_pool=count("native", "cohort64", "pool_hits")>count("full", "cohort64", "pool_hits"),
                  cohort_review=count("native", "cohort64", "matched")>
                  max(count(m, "cohort64", "matched") for m in ("full", "baseline")),
                  real=get("native")["matched"]>=get("baseline")["matched"],
                  ureter=count("native", "organ/ureter", "matched")>=count("baseline", "organ/ureter", "matched"),
                  generated=all(get("native", p)[s]>=get("baseline", p)[s] for p in PANELS for s in ("first","matched")))
    write_csv(OUT/"groups.csv", [dict(method=m, panel=p, group=g, **s) for (m,p,g),s in stats.items()])
    write_csv(OUT/"cohort64.csv", cohort_rows)
    comparisons = {}
    for r in cohort_rows:
        entry = comparisons.setdefault(r["sample"], dict(sample=r["sample"], subject=r["subject"]))
        m = r["method"]
        if m != "baseline":
            entry.update({m+"_"+field:r[field] for field in
                          ("pool_count","pool_best_iou","pool_rank","added_iou","matched")})
    write_csv(OUT/"cohort_comparison.csv", list(comparisons.values()))
    write_csv(OUT/"paired.csv", paired)
    write_json(OUT/"result.json", dict(gate=GATE, checks=checks, eligible=all(checks.values()),
               seed=protocol["seed"], validation_only=True, protocol_sha256=sha256(OUT/"protocol.json"),
               shards={s:sha256(OUT/(s+".jsonl")) for s in SHARDS},
               input_sizes={str(k):v for k,v in sizes.items()}, grid_counts={str(k):v for k,v in grid_counts.items()},
               timing_extra_branch={str(k):{"n":len(v), "p50_ms":float(np.median(v)),
                                            "p90_ms":float(np.percentile(v,90))} for k,v in timings.items()}))
    for m in ("baseline", "full", "lowpass", "native"):
        print(m, "cohort64", get(m, group="cohort64"))
    print("Gates", checks)


if __name__ == "__main__":
    evaluate()
