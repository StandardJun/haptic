"""Diagnose frozen top-three misses and compare equal-budget proposal generation on validation."""

from collections import defaultdict
from ast import literal_eval
import json
from pathlib import Path

import numpy as np

from perception.collect_candidate_ranking import OUT as RANK
from perception.collect_proposal_geometry import GATE, OUT
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_organ_detector import MATCH_IOU, box_iou, matched_ranks
from perception.proposal_geometry import METHODS, shortlist
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.vision_cache import sha256

SHARDS = ("real","canonical_background","novel","offset")
PANELS = ("sim","novel","full_background","offset")


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def failure_type(boxes, ious, target):
    if not boxes:
        return "no_candidate"
    best = int(np.argmax(ious))
    if ious[best] >= MATCH_IOU:
        return "already_hit"
    if ious[best] == 0:
        return "disjoint"
    ratio = area(boxes[best])/area(target)
    if ratio>2:
        return "over_2x_area"
    if ratio<.5:
        return "under_half_area"
    return "overlap_similar_area"


def score(frame, method):
    candidates = shortlist(frame["primary"],frame["auxiliary"],method)
    boxes = [b for _,_,b in candidates]
    targets = frame["targets"]
    ious = np.array([[box_iou(t["box"],b) for b in boxes] for t in targets])
    assigned = matched_ranks(ious)
    labels = [frame[source][index]["label"] for source,index,_ in candidates]
    same_class = np.asarray([[label==t["target"] for label in labels] for t in targets],dtype=bool)
    joint_assigned = matched_ranks(np.where(same_class,ious,0.))
    primary = candidates[0] if candidates else None
    result = []
    for t, overlaps, rank, joint in zip(targets,ious,assigned,joint_assigned,strict=True):
        name = frame[primary[0]][primary[1]]["label"] if primary else "missing"
        dice = t["dices"][primary[0]][primary[1]] if primary else 0.
        matched_dice = 0.
        if rank:
            source,index,_ = candidates[rank-1]
            matched_dice = t["dices"][source][index]
        result.append(dict(panel=frame["panel"], subject=frame["subject"], background=frame["background"],
                           sample=t["sample"],frame=frame["frame"],organ=t["organ"],target=t["target"],
                           area=area(t["box"]), method=method, candidates=len(boxes),
                           first=bool(len(boxes) and overlaps[0]>=MATCH_IOU), matched=bool(rank),
                           joint_matched=bool(joint), matched_dice=matched_dice,
                           any_hit=bool(len(boxes) and max(overlaps)>=MATCH_IOU),dice=dice,label=name,
                           best_iou=float(max(overlaps,default=0.)), first_iou=float(overlaps[0]) if len(boxes) else 0.,
                           chosen_source=primary[0] if primary else "missing", chosen_index=primary[1] if primary else -1,
                           returned_boxes=boxes))
    return result


def summarize(rows):
    macro = [np.mean([r["dice"] for r in rows if r["target"]==label]) for label in LABELS
             if any(r["target"]==label for r in rows)]
    return dict(n=len(rows),first=sum(r["first"] for r in rows),matched=sum(r["matched"] for r in rows),
                all_miss=sum(not r["any_hit"] for r in rows), only_lower=sum(r["any_hit"] and not r["first"] for r in rows),
                mean_candidates=float(np.mean([r["candidates"] for r in rows])),
                joint_matched=sum(r["joint_matched"] for r in rows),
                matched_dice_zero=float(np.mean([r["matched_dice"] for r in rows])),
                any_at_030=sum(r["best_iou"]>=.30 for r in rows),any_at_075=sum(r["best_iou"]>=.75 for r in rows),
                recovered=sum(r["any_hit"] and not r["old_any"] for r in rows),
                lost=sum(r["old_any"] and not r["any_hit"] for r in rows),
                first_gained=sum(r["first"] and not r["old_first"] for r in rows),
                first_lost=sum(r["old_first"] and not r["first"] for r in rows),
                macro_dice=float(np.mean(macro)),joint_first=sum(r["first"] and r["label"]==r["target"] for r in rows),
                changed_primary_source=sum(r["changed_primary_source"] for r in rows))


def evaluate():
    plan=json.loads((OUT/"protocol.json").read_text("utf-8"))
    if (plan["gate"]!=GATE or plan["policies"]!=json.loads(json.dumps(METHODS)) or plan["test_accessed"]
            or plan["ranking_sha256"]!=sha256(RANK/"selection.json")
            or plan["implementation_sha256"]!=sha256(Path(__file__).with_name("proposal_geometry.py"))):
        raise ValueError("Mismatch with candidate geometry protocol")
    frames=[f for shard in SHARDS for f in load_frames(OUT/(shard+".jsonl"))]
    rank=json.loads((RANK/"selection.json").read_text("utf-8"))["rule"]
    references={(r["panel"],r["sample"],r["background"]):r for r in read_csv(RANK/"paired.csv") if r["rule"]==rank}
    old_frames={(f["panel"],f["frame"],f["background"]):f["boxes"] for shard in SHARDS
                for f in load_frames(RANK/(shard+".jsonl"))}
    real=sorted((area(t["box"]),t["sample"]) for f in frames if f["panel"]=="real" for t in f["targets"])
    small={name for _,name in real[:(len(real)+3)//4]}
    rows=[]
    pool_audit=[]
    for f in frames:
        baseline=score(f,"ranked")
        raw_boxes=[p["box"] for p in f["primary"]]
        prior_boxes=old_frames.pop((f["panel"],f["frame"],f["background"]))
        causes=[]
        for old,t in zip(baseline,f["targets"],strict=True):
            ref=references.pop((old["panel"],old["sample"],old["background"]))
            if raw_boxes != [prior_boxes[i-1] for i in literal_eval(ref["order"])]:
                raise ValueError("Ranked box coordinates or ordering changed")
            causes.append(failure_type(raw_boxes,[box_iou(t["box"],b) for b in raw_boxes],t["box"]))
            if (old["first"]!=(ref["top_hit"]=="True") or old["matched"]!=(int(ref["assigned_rank"])>0)
                    or old["any_hit"]==(ref["all_miss"]=="True") or old["label"]!=ref["name"]
                    or abs(old["dice"]-float(ref["mask_dice"]))>1e-6):
                raise ValueError(f"Previous selected ranking differs on {old['sample']}")
            if f["panel"]=="real" and not old["any_hit"]:
                # Diagnostic only: the union of all alternatives may exceed the output budget.
                mask_variants=[b for method in ("midpoint","mask_box")
                               for _,_,b in shortlist(f["primary"],[],method)]
                def pool_hit(boxes):
                    return any(box_iou(t["box"],b)>=MATCH_IOU for b in boxes)
                pool_audit.append(dict(sample=t["sample"],subject=f["subject"],organ=t["organ"],
                                       small=t["sample"] in small,old_cause=causes[-1],
                                       mask_variant_hit=pool_hit(mask_variants),
                                       auxiliary_hit=pool_hit([p["box"] for p in f["auxiliary"]])))
        for method in METHODS:
            evaluated=baseline if method=="ranked" else score(f,method)
            for r,old,cause in zip(evaluated,baseline,causes,strict=True):
                changed=(r["chosen_source"],r["chosen_index"])!=(old["chosen_source"],old["chosen_index"])
                rows.append(dict(r,old_any=old["any_hit"],old_first=old["first"],old_cause=cause,
                                 old_count=old["candidates"],changed_primary_source=changed))
    if references or old_frames:
        raise ValueError("Missing validation annotations")
    write_csv(OUT/"miss_pool.csv",pool_audit)
    bins=defaultdict(list)
    for r in rows:
        method,panel=r["method"],r["panel"]
        bins[method,panel,"all","all"].append(r)
        if panel=="real":
            for key in ["organ","target","subject","old_cause"]:
                bins[method,panel,key,r[key]].append(r)
            bins[method,panel,"old_budget","full" if r["old_count"]==3 else "spare"].append(r)
            if r["sample"] in small:
                bins[method,panel,"size","small"].append(r)
            if r["organ"]=="ureter" or r["sample"] in small:
                for group,active in [("ureter",r["organ"]=="ureter"),("small",r["sample"] in small)]:
                    if active:
                        bins[method,panel,group+"_cause",r["old_cause"]].append(r)
    stats={k:summarize(v) for k,v in bins.items()}
    write_csv(OUT/"groups.csv",[dict(method=m,panel=p,axis=a,group=g,**s) for (m,p,a,g),s in stats.items()])
    write_csv(OUT/"paired.csv",rows)
    def s(m,p="real",axis="all",group="all"):
        return stats[m,p,axis,group]
    checks={}
    for m in METHODS:
        if m=="ranked":
            continue
        checks[m]=dict(real_top3=s(m)["matched"]>s("ranked")["matched"],
                       surgery=sum(x["matched"]>s("ranked",p,a,g)["matched"] for (model,p,a,g),x in stats.items()
                                   if model==m and a=="subject")>=2,
                       small=s(m,"real","size","small")["matched"]>s("ranked","real","size","small")["matched"],
                       ureter=s(m,"real","organ","ureter")["matched"]>=s("ranked","real","organ","ureter")["matched"],
                       real_primary=s(m)["first"]>=s("ranked")["first"] and s(m)["macro_dice"]>=s("ranked")["macro_dice"],
                       generated=all(s(m,p)["first"]>=s("ranked",p)["first"] and s(m,p)["matched"]>=s("ranked",p)["matched"] for p in PANELS),
                       canonical=s(m,"sim")["changed_primary_source"]==0)
    eligible=[m for m,criteria in checks.items() if all(criteria.values())]
    selected=max(eligible,key=lambda m:(s(m)["matched"],s(m)["first"],METHODS[m][1]=="off")) if eligible else "ranked"
    write_json(OUT/"selection.json",dict(method=selected,checks=checks,ranking_sha256=plan["ranking_sha256"],
               auxiliary_sha256=plan["auxiliary"],protocol_sha256=sha256(OUT/"protocol.json"),validation_only=True,
               proposal_code_sha256=plan["implementation_sha256"],
               input_sha256={p:sha256(OUT/(p+".jsonl")) for p in SHARDS}))
    for m in METHODS:
        print(m,s(m)["first"],s(m)["matched"],s(m,"real","organ","ureter")["matched"],
              s(m,"real","size","small")["matched"],[k for k,b in checks.get(m,{}).items() if not b])
    print("Selected",selected)


if __name__=="__main__":
    evaluate()
