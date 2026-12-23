"""Refine ranked boxes from existing masks and optionally reserve a slot for a second locator."""

from perception.dsad_data import target_bbox
from perception.evaluate_organ_detector import box_iou
from perception.organ_detector import MAX_BOXES

# (portion of the way to the native mask box, use of the second detector, keep the first box raw)
METHODS = {
    "ranked": (0., "off", False),
    "midpoint": (.5, "off", False),
    "mask_box": (1., "off", False),
    "fill": (0., "fill", False),
    "reserve": (0., "reserve", False),
    "midpoint_fill": (.5, "fill", False),
    "midpoint_reserve": (.5, "reserve", False),
    "mask_reserve": (1., "reserve", False),
    "anchor_midpoint_reserve": (.5, "reserve", True),
    "anchor_mask_reserve": (1., "reserve", True),
}


def describe(predictions):
    return [{"box": p["box"], "mask_box": target_bbox(p["mask"]), "label": p["label"]}
            for p in predictions]


def refine(box, mask_box, weight):
    if mask_box is None or weight == 0:
        return tuple(box)
    # Floor left/top and ceil right/bottom so a half-pixel interval never collapses.
    from math import ceil, floor
    projected = [(1-weight)*x + weight*y for x,y in zip(box,mask_box,strict=True)]
    return (floor(projected[0]),floor(projected[1]),ceil(projected[2]),ceil(projected[3]))


def shortlist(primary, auxiliary, method):
    """Return (source, index, output box); the original native mask stays with its prediction."""
    weight, policy, anchor = METHODS[method]
    old = [("primary", i, refine(p["box"],p["mask_box"],0. if i==0 and anchor else weight))
           for i,p in enumerate(primary[:MAX_BOXES])]
    if policy == "off":
        return old
    kept = old[:MAX_BOXES-1] if policy == "reserve" else old[:]
    for i,p in enumerate(auxiliary):
        box = tuple(p["box"])
        if len(kept) == MAX_BOXES:
            break
        if all(box_iou(box,b)<=.5 for _,_,b in kept):
            kept.append(("auxiliary",i,box))
    return (kept + old[len(kept):])[:MAX_BOXES]


def predict_proposals(image, primary, selection, auxiliary, method):
    first = primary.predict_ranked(image,selection)
    extra = auxiliary.predict(image) if METHODS[method][1] != "off" and (
        METHODS[method][1]=="reserve" or len(first)<MAX_BOXES) else []
    families = {"primary":first, "auxiliary":extra}
    chosen = shortlist(describe(first),describe(extra),method)
    return [dict(families[k][i], source_box=families[k][i]["box"], box=box,
                 proposal_source=k, proposal_method=method) for k,i,box in chosen]
