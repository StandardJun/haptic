import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from perception.candidate_pairwise import MIN_MARGIN, candidate_order, fit_preferences
from perception.candidate_ranking import FEATURES
from perception.evaluate_candidate_ranking import fit_ranker, paired_outcomes, summarize


def example(quality, score, *, primary=False):
    row = [0.] * len(FEATURES)
    row[:3] = [score, 1., quality]
    row[FEATURES.index("primary")] = float(primary)
    return row


def test_ranking_only_reorders_and_protects_an_already_consistent_primary():
    model = {"features": list(FEATURES), "mean": [0.]*len(FEATURES), "scale": [1.]*len(FEATURES),
             "coef": [5.] + [0.]*(len(FEATURES)-1)}
    rows = [example(.49,.3,primary=True),example(.9,.9),example(.9,.9)]
    assert candidate_order(rows,"conservative_pairwise",model) == [1,2,0]
    rows[0][2] = .5
    assert candidate_order(rows,"conservative_pairwise",model) == [0,1,2]
    assert candidate_order(rows,"pairwise",model) == [1,2,0]
    rows[0][2] = .49
    rows[1][0] = rows[2][0] = .3 + MIN_MARGIN/10
    assert candidate_order(rows,"conservative_pairwise",model) == [0,1,2]
    assert candidate_order([],"baseline",None) == []


def test_three_exclusive_outcomes_and_one_to_one_matching_are_distinct():
    frame = {"features":[example(.9,.4,primary=True),example(.8,.8)], "labels":["liver","spleen"],
             "panel":"real", "frame":"one","background":"","subject":"sample","occluded":"",
             "targets":[{"ious":overlap,"dice":[.1,.7],"box":[0,0,2,2],"target":"spleen",
                         "organ":"spleen","sample":str(i)} for i,overlap in enumerate([[.25,.6],[.52,.9],[0.,0.]])]}
    empty = dict(frame,frame="empty",features=[],labels=[],targets=[dict(frame["targets"][0],ious=[],dice=[])])
    rows = paired_outcomes([frame,empty],{"baseline":None,"agreement":None})
    old=summarize([r for r in rows if r["rule"]=="baseline"])
    new=summarize([r for r in rows if r["rule"]=="agreement"])
    assert (old["first"],old["alternative_only"],old["all_miss"]) == (1,1,2)
    assert (new["first"],new["alternative_only"],new["all_miss"]) == (2,0,2)
    assert old["matched_at_3"] == new["matched_at_3"] == 2


def test_learned_ranker_uses_within_frame_discordant_pairs():
    rows = [example(.2,.4,primary=True),example(.9,.8)]
    frames = [{"features":rows,"targets":[{"ious":[.1,.8]}]},
              {"features":rows,"targets":[{"ious":[.1,.2]}]}]
    scaling=fit_ranker(frames)
    model=fit_preferences(frames,scaling)
    assert model["train_pairs"]==1
    assert candidate_order(rows,"pairwise",model)==[1,0]
