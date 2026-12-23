"""Regression coverage for native coordinates, the three-slot budget and miss attribution."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from perception.evaluate_proposal_geometry import failure_type, score
from perception.proposal_geometry import METHODS, refine, shortlist


def candidate(box, mask=None):
    return {"box":box,"mask_box":mask,"label":"ureter"}


def test_native_box_refinement_and_empty_mask():
    box=(0,2,9,15)
    assert refine(box,(3,1,10,16),.5)==(1,1,10,16)
    assert refine(box,None,1.)==box
    assert refine((0,0,1,1),(1,1,2,2),.5)==(0,0,2,2)


def test_auxiliary_reservation_and_fallback():
    a,b,c,d=[(n,0,n+5,5) for n in (0,10,20,30)]
    old=[candidate(x) for x in [a,b,c]]
    assert shortlist(old,[candidate(a),candidate(d)],"reserve")==[
        ("primary",0,a),("primary",1,b),("auxiliary",1,d)]
    assert shortlist(old,[candidate(a)],"reserve")==shortlist(old,[],"ranked")
    assert shortlist(old,[candidate(d)],"fill")==shortlist(old,[],"ranked")
    assert shortlist([],[candidate(d)],"fill")==[("auxiliary",0,d)]
    assert all(len(shortlist(old,[candidate(a),candidate(d)],m))<=3 for m in METHODS)


def test_shifted_or_disjoint_cases_and_exclusive_categories():
    gt=(0,0,10,10)
    assert failure_type([],[],gt)=="no_candidate"
    assert failure_type([(10,1,14,4)],[0.],gt)=="disjoint"
    assert failure_type([(0,0,20,20)],[.25],gt)=="over_2x_area"
    assert failure_type([(2,2,4,4)],[.04],gt)=="under_half_area"
    assert failure_type([(7,0,17,10)],[3/17],gt)=="overlap_similar_area"
    assert failure_type([gt],[1.],gt)=="already_hit"


def test_box_gain_is_separate_from_mask_and_one_to_one_hits():
    gt=(0,0,10,10)
    old=candidate((0,0,30,30),gt)
    ann={"box":gt,"organ":"ureter","target":"other","dices":{"primary":[.6],"auxiliary":[]}}
    frame={"panel":"real","frame":"test","background":"","subject":"test","primary":[old],"auxiliary":[],
           "targets":[dict(ann,sample=str(i)) for i in range(2)]}
    baseline=score(frame,"ranked")
    refined=score(frame,"mask_box")
    assert not any(r["first"] for r in baseline)
    assert all(r["any_hit"] and r["first"] and r["dice"]==.6 for r in refined)
    assert sum(r["matched"] for r in refined)==1
