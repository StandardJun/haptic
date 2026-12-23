"""Small independent checks for CT scale/winding and saved RGB-D correspondence."""

import numpy as np
import pytest


def test_anisotropic_flipped_affine_keeps_si_scale_and_outward_normals(tmp_path):
    pytest.importorskip("nibabel")
    pytest.importorskip("skimage")
    from perception.render_organ_rgb import extract_mesh

    labels = np.ones((40, 30, 20), dtype=np.uint8)
    affine = np.diag([-1., 2., 3., 1.])
    affine[:3, 3] = [100., 200., 300.]
    path = tmp_path / "box.npz"
    mesh = extract_mesh(labels, tuple(slice(0, s) for s in labels.shape), 1, affine, path)
    np.testing.assert_allclose(np.ptp(mesh.vertices, axis=0), [.040, .060, .060], atol=.005)
    assert np.all(np.einsum("ij,ij->i", mesh.vertices, mesh.normals) > 0)
    with np.load(path) as saved:
        np.testing.assert_allclose(saved["centre_ras_m"], [.0805, .229, .3285], atol=.003)


def test_corrupt_saved_face_mapping_is_detected():
    pytest.importorskip("torchvision")
    from perception.camera import PinholeCamera
    from perception.evaluate_organ_rgb import check_geometry
    from perception.mock import make_grid_mesh
    from perception.raycast import render_scene

    mesh = make_grid_mesh(n=4)
    camera = PinholeCamera.look_at([.01, -.01, .07], [0, 0, 0], width=80, height=60, focal_px=70)
    ray = render_scene([mesh], camera)
    mask = ray.geometry_id == 0
    data = vars(ray).copy()
    assert check_geometry(mesh, camera, data, mask) < 1e-9
    data["face_id"] = np.zeros_like(ray.face_id)
    with pytest.raises(ValueError, match="indexed triangle"):
        check_geometry(mesh, camera, data, mask)


def test_appearance_pairs_keep_anatomy_and_count_new_false_livers():
    pytest.importorskip("torchvision")
    from perception.diagnose_liver_rgb import paired_summary

    base = {"subject": "a", "organ": "liver", "view": 0, "occluded": False, "run": "joint",
            "target": "liver", "predicted": "other", "p_liver": .1, "dice": .9}
    before = [base, dict(base, subject="b"), dict(base, organ="stomach", target="other")]
    after = [dict(before[0], predicted="liver", p_liver=.7), before[1],
             dict(before[2], predicted="liver", p_liver=.6)]
    result = paired_summary(before, after)
    assert result["liver"]["n"] == 2
    assert result["liver"]["correct_after"] == 1
    assert result["liver"]["delta_p_liver"] == pytest.approx(.3)
    assert result["by_subject"]["b"]["delta_p_liver"] == 0
    assert (result["false_liver_before"], result["false_liver_after"]) == (0, 1)
    with pytest.raises(ValueError, match="Mismatched anatomical scene"):
        paired_summary(before, [after[1], after[0], after[2]])


def test_tissue_interventions_preserve_other_regions_and_do_not_blur_context_into_target():
    pytest.importorskip("torchvision")
    from perception.diagnose_tissue_context import LUMA, ablations, interior_patch, transfer_variants

    rng = np.random.default_rng(311)
    rgb = rng.integers(20, 220, size=(96, 96, 3), dtype=np.uint8)
    valid = np.zeros((96, 96), bool)
    valid[3:-3] = True
    mask = np.zeros_like(valid)
    mask[12:80, 15:74] = True
    rgb[~valid] = 0
    x0, y0, x1, y1 = interior_patch(mask)
    assert mask[y0:y1, x0:x1].all() and x1-x0 == y1-y0 >= 49
    changed = dict(ablations(rgb, mask, valid))
    np.testing.assert_array_equal(changed["no_context_detail"][mask], rgb[mask])
    np.testing.assert_array_equal(changed["no_color"][~mask], rgb[~mask])
    np.testing.assert_allclose((changed["no_color"] @ LUMA)[mask], (rgb @ LUMA)[mask], atol=.51)
    replacement = rgb.copy()
    replacement[~mask] = 255
    np.testing.assert_array_equal(changed["no_fine_texture"][mask],
                                  dict(ablations(replacement, mask, valid))["no_fine_texture"][mask])

    backdrop = valid & ~mask
    backdrop[:, 70:] = False  # preserve a simulated occluder as well as black padding
    donor = ({}, np.array([22., -10., -5.]), rng.normal(size=valid.shape), np.full_like(rgb, 65))
    variants = dict(transfer_variants(rgb, mask, backdrop, donor))
    assert len(variants) == 7
    for setting, im in variants.items():
        np.testing.assert_array_equal(im[~(mask | backdrop)], rgb[~(mask | backdrop)])
        if setting == "context":
            np.testing.assert_array_equal(im[mask], rgb[mask])
        if "context" not in setting:
            np.testing.assert_array_equal(im[~mask], rgb[~mask])


def test_adaptation_rejects_split_leakage_missing_views_and_label_swaps():
    pytest.importorskip("torchvision")
    from itertools import product
    from copy import deepcopy
    from perception.adaptation_data import verify_sim_splits
    from perception.dsad_data import target_label
    from perception.render_organ_rgb import ORGANS

    plan = {"train": ["p1"], "validation": ["p2"], "test": ["p3"]}
    def manifest(split):
        subject, = plan[split]
        rows = [dict(sample=f"{subject}-{o}-{v}-{light}-{blocked}", subject=subject, organ=o, view=v,
                     light=light, occluded=blocked, split=split, label=target_label(o))
                for o, v, light, blocked in product(ORGANS, (0, 1), ("front", "side"), (True, False))]
        return {"source": {"splits": deepcopy(plan)}, "rows": rows}
    train, val = manifest("train"), manifest("validation")
    verify_sim_splits(train, val)
    val["source"]["splits"]["test"] = ["p1"]
    with pytest.raises(ValueError, match="partition"):
        verify_sim_splits(train, val)
    val = manifest("validation")
    train["rows"][0]["label"] = "other"
    with pytest.raises(ValueError, match="mislabeled"):
        verify_sim_splits(train, val)
    train["rows"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_sim_splits(train, val)


def test_adaptation_gate_requires_real_retention_and_both_simulation_panels():
    pytest.importorskip("torchvision")
    from copy import deepcopy
    from perception.adapt_organ_rgb import meets_gate

    before = {panel: {"macro_f1": .62, "dice_macro_class": .80} for panel in ("real", "sim", "cross")}
    after = deepcopy(before)
    after["sim"]["macro_f1"] += .15
    assert not meets_gate(before, after)
    after["cross"]["macro_f1"] += .15
    assert meets_gate(before, after)
    after["real"]["dice_macro_class"] -= .03
    assert not meets_gate(before, after)


def test_mask_class_residual_starts_at_rgb_logits_and_uses_predicted_silhouettes():
    torch = pytest.importorskip("torch")
    from perception.vision_models import MaskClassResidual

    head = MaskClassResidual()
    logits = torch.zeros(2, 4)
    masks = torch.stack((torch.full((1, 40, 32), -4.), torch.full((1, 40, 32), 4.)))
    feature = head.silhouette(masks)
    assert feature.shape == (2, 1, 16, 16)
    torch.testing.assert_close(head(logits, feature), logits)
    with torch.no_grad():
        for layer in (head.layers[0], head.layers[-1]):
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[0, 0] = 1.
    corrected = head(logits, feature)
    assert corrected[1, 0] > corrected[0, 0]
    torch.testing.assert_close(corrected[:, 1:], logits[:, 1:])
