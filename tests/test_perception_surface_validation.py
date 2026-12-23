import numpy as np

from perception.diagnose_dsad_proposals import reason
from perception.validate_rgb_surface import region_metrics


def test_original_vertex_metrics_weight_the_union_by_surface_area():
    truth = np.array([True, True, False, False])
    auto = np.array([False, True, True, False])
    weights = np.array([1., 2., 4., 8.])
    scores = region_metrics(auto, truth, weights)
    assert scores["precision"] == scores["coverage"] == .5
    assert scores["area_iou"] == 2 / 7
    empty = region_metrics(np.zeros_like(auto), truth, weights)
    assert empty["precision"] is None
    assert empty["coverage"] == empty["area_iou"] == 0.


def test_ranked_diagnosis_keeps_missing_and_subthreshold_proposals_separate():
    assert reason([], .5) == "no_proposal"
    assert reason([0., 0.], .5) == "all_disjoint"
    assert reason([.3, .499], .5) == "partial_overlap_below_iou"
    assert reason([0., .5], .5) == "target_at_rank_2_or_3"
    assert reason([.5, .9], .5) == "top1_hit"
