import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from perception.dsad_data import LABELS, SOURCE_ORGANS, prepare_rgb_roi
from perception.dense_locator import DenseLocator, mask_proposals, review_boxes
from perception.evaluate_organ_detector import box_iou, matched_ranks, metrics, transition
from perception.organ_detector import FullFrameOrgans, restore_mask


def test_deeplab_structure_head_preserves_torchvision_decoder_grid_and_gradients():
    model = DenseLocator("deeplabv3_resnet50").train()
    classes, masks = model(torch.rand(2,3,64,96))
    assert classes.shape == (2,len(SOURCE_ORGANS))
    assert masks.shape == (2,len(SOURCE_ORGANS),4,6)
    (masks.square().mean()+classes.square().mean()).backward()
    assert torch.isfinite(model.decoder[-1].weight.grad).all()


def test_final_recall_difference_resamples_patients_with_their_repeated_frames():
    from perception.final_organ_benchmark import PANELS, paired_recall

    reference, candidate = [], []
    for p in PANELS:
        for patient, repetitions in (("one", 3), ("two", 1)):
            for i in range(repetitions):
                row = {"panel": p, "subject": patient, "sample": f"{patient}/{i}", "background": ""}
                reference.append(dict(row, located=patient=="two"))
                candidate.append(dict(row, located=patient=="one"))
    result = paired_recall({"faster_rcnn": reference, "selected": candidate}, "selected")
    assert len(result)==len(PANELS)
    for row in result:
        assert row["subjects"]==2 and row["targets"]==4 and row["delta"]==.5
        assert (row["cluster_bootstrap_low"],row["cluster_bootstrap_high"])==(-1,1)


def test_native_mask_skips_letterbox_and_keeps_original_coordinates():
    image = Image.new("RGB", (80, 60))
    _, transform = prepare_rgb_roi(image, (10, 5, 50, 25), 64)
    mask = restore_mask(np.ones((64, 64), bool), transform)
    expected = np.zeros((60, 80), bool)
    expected[5:25, 10:50] = True
    np.testing.assert_array_equal(mask, expected)
    assert box_iou((10, 5, 50, 25), (30, 5, 70, 25)) == pytest.approx(1/3)


def test_threshold_matching_does_not_use_one_proposal_twice():
    assert matched_ranks(np.array([[.75,.50],[.51,.49]])).tolist() == [2,1]
    assert matched_ranks(np.array([[.80],[.70]])).tolist() == [1,0]
    assert matched_ranks(np.empty((2,0))).tolist() == [0,0]


def test_no_detection_does_not_trigger_an_oracle_or_full_frame_fallback():
    class Empty:
        def __call__(self, images):
            return [dict(boxes=torch.empty((0,4)), scores=torch.empty(0))]
    pipeline = FullFrameOrgans.__new__(FullFrameOrgans)
    pipeline.detector, pipeline.segmenter, pipeline.device, pipeline.structure_aware = Empty(), None, "cpu", False
    assert pipeline.predict(Image.new("RGB", (200,150))) == []


def test_structure_detections_at_same_location_merge_and_segformer_assigns_final_label():
    class Detections:
        def __call__(self, images):
            return [dict(boxes=torch.tensor([[20.,30.,70.,90.],[21.,31.,71.,91.],[140.,90.,170.,110.]]),
                         scores=torch.tensor([.95,.9,.65]), labels=torch.tensor([3,7,9]))]
    class Segmenter:
        def __call__(self, images):
            n = len(images)
            return {"class_logits": torch.tensor([[0.,0.,5.,0.]]).repeat(n,1),
                    "mask_logits": torch.ones(n,1,512,512)}
    pipeline = FullFrameOrgans.__new__(FullFrameOrgans)
    pipeline.detector, pipeline.segmenter = Detections(), Segmenter()
    pipeline.device, pipeline.structure_aware = "cpu", True
    result = pipeline.predict(Image.new("RGB", (800,640)))
    assert [r["label"] for r in result] == ["pancreas","pancreas"]
    assert result[0]["box"] == (40,60,140,180) and result[0]["mask"].shape == (640,800)


def test_wrong_location_and_missing_box_are_included_in_end_to_end_metrics():
    rows = [dict(target=k, frame=k, background="", candidates=1, located=True, matched_rank_at_3=1,
                 oracle_label=k, auto_label=k, matched_label_at_3=k, oracle_dice=1., auto_dice=1.) for k in LABELS]
    rows[0].update(candidates=0, located=False, matched_rank_at_3=0, matched_label_at_3="missing", auto_label="missing", auto_dice=0.)
    rows[1].update(located=False, matched_rank_at_3=2, auto_dice=0.)
    m = metrics(rows)
    assert m["auto_f1"] == .75 and m["joint_f1"] == .5 and m["oracle_f1"] == 1
    assert m["top1_recall"] == .5 and m["top3_recall"] == .75
    assert m["no_box_targets"] == 1 and m["auto_dice"] == .5
    assert transition(True, False) == "new_failure"


def test_dense_proposals_rescale_retained_fragments_and_suppress_duplicate_structure():
    masks = np.zeros((3, 40, 50), np.float32)
    masks[0, 10:20, 10:25] = .95
    masks[0, 23:26, 20:23] = .9
    masks[0, 1, 49] = 1.
    masks[1] = masks[0]
    masks[2, 30:35, 39:49] = .94
    boxes, scores = mask_proposals(masks, [.55,.20,.25], (200,80), .3, 3)
    assert boxes == [(40,20,100,52),(156,60,196,70)]
    assert scores[0] > scores[1] > .3
    assert mask_proposals(masks*0, [.55,.20,.25], (200,80), .3, 3) == ([],[])


def test_local_class_evidence_aligns_with_nms_order_and_groups_other_structures():
    n = len(SOURCE_ORGANS)
    masks = np.zeros((n,20,30),np.float32)
    prior = np.zeros(n,np.float32)
    for name,p in (("pancreas",.55),("stomach",.25),("colon",.20)):
        k = SOURCE_ORGANS.index(name)
        prior[k] = p
        if name=="pancreas":
            masks[k,2:12,1:8] = .9
        else:
            masks[k,2:12,19:26] = .9
    base = mask_proposals(masks,prior,(60,40),.3,3)
    boxes,scores,evidence = mask_proposals(masks,prior,(60,40),.3,3,with_evidence=True)
    assert (boxes,scores)==base
    assert [LABELS[int(np.argmax(p))] for p in evidence]==["pancreas","other"]
    np.testing.assert_allclose(np.sum(evidence,axis=1),[1,1])


def test_separate_and_pooled_fragments_keep_the_same_global_candidate_budget():
    masks = np.zeros((len(SOURCE_ORGANS), 20, 30), np.float32)
    k = SOURCE_ORGANS.index("pancreas")
    prior = np.zeros(len(masks), np.float32)
    prior[k] = 1.
    masks[k, 2:6, 1:5] = .9
    masks[k, 2:6, 21:25] = .8
    masks[k, 16, 29] = 1.  # Too small to become a proposal under any grouping.
    combined = (1, 2, 25, 6)
    left, right = (1, 2, 5, 6), (21, 2, 25, 6)
    for mode, expected in (("union", [combined]), ("split", [left, right]), ("hybrid", [left, combined])):
        boxes, scores, evidence = mask_proposals(masks, prior, (30, 20), .3, 2, with_evidence=True, grouping=mode)
        assert boxes == expected and scores == sorted(scores, reverse=True)
        assert all(LABELS[np.argmax(p)] == "pancreas" for p in evidence)
    masks[k, 2:6, 21:25] = 0.
    for mode in ("union", "split", "hybrid"):
        assert mask_proposals(masks, prior, (30, 20), .3, 3, grouping=mode)[0] == [left]


def test_review_boxes_keep_the_auto_target_and_suppress_duplicates_before_using_fallback():
    primary, backup = (0,0,90,90), (130,10,150,30)
    similar, fragment = (0,0,86,86), (15,10,25,20)
    assert review_boxes([primary,backup], [similar,fragment], 3) == [primary,fragment,backup]
    assert review_boxes([], [fragment], 3) == []
