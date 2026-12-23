"""온도 스케일링 확률 보정, confusion.json 무결성 및 segformer_prior 통합 테스트."""

import json
from pathlib import Path

import numpy as np
import pytest

from haptic import registry
from haptic.contracts import ORGANS, PressCommand, Scene
from perception.calibrated_prior import DEFAULT_SEGFORMER_CONFUSION, SegFormerPrior
from perception.calibration import classification_summary, compute_ece, compute_nll, fit_temperature, softmax_np


def test_temperature_scaling_reduces_nll_and_preserves_argmax():
    rng = np.random.default_rng(42)
    n = 600
    labels = rng.integers(0, len(ORGANS), size=n)
    # 의도적으로 과신된 logits 생성(정답에 큰 양수, 일부 오답 포함)
    logits = rng.normal(0.0, 1.5, size=(n, len(ORGANS)))
    for i, y in enumerate(labels):
        if rng.random() < 0.8:
            logits[i, y] += 6.0
        else:
            wrong = (y + 1) % len(ORGANS)
            logits[i, wrong] += 6.0
    logits *= 2.5

    t_star = fit_temperature(logits, labels)
    assert t_star > 1.2

    before = classification_summary(logits, labels, temperature=1.0)
    after = classification_summary(logits, labels, temperature=t_star)
    assert after["nll"] < before["nll"]
    assert after["ece"] < before["ece"]
    assert after["accuracy"] == pytest.approx(before["accuracy"])
    assert after["rows_true_cols_pred"] == before["rows_true_cols_pred"]
    assert np.array_equal(
        np.argmax(softmax_np(logits, 1.0), axis=1),
        np.argmax(softmax_np(logits, t_star), axis=1),
    )


def test_confusion_json_artifact_integrity():
    assert DEFAULT_SEGFORMER_CONFUSION.is_file()
    data = json.loads(DEFAULT_SEGFORMER_CONFUSION.read_text(encoding="utf-8"))
    assert data["labels"] == list(ORGANS)
    assert float(data["temperature_T"]) > 0.0
    src = str(data["source"]).lower()
    assert "placeholder" not in src and "unverified" not in src
    for key in ("rows_true_cols_pred", "sim_test_rows_true_cols_pred"):
        cm = np.asarray(data[key], dtype=int)
        assert cm.shape == (4, 4)
        assert np.all(cm >= 0)
        assert np.all(cm.sum(axis=1) > 0)


@pytest.mark.parametrize("domain", ["real", "sim"])
@pytest.mark.parametrize("mode", ["classifier", "oracle", "flat"])
def test_segformer_prior_registry_and_contracts(domain, mode):
    mesh = registry.build("mesh", "dome", n=11)
    scene = Scene(0, "liver", 3.75, [], np.zeros(mesh.n_vertices, dtype=bool), np.full(mesh.n_vertices, 3.75), 0, mesh.mesh_id)
    prior_provider = registry.build("prior", {"name": "segformer_prior", "params": {"mode": mode, "domain": domain}}, seed=0)
    assert isinstance(prior_provider, SegFormerPrior)
    table = prior_provider.table()
    table.validate()
    prior = prior_provider.for_scene(scene)
    prior.validate()
    assert "placeholder" not in prior.source.lower()
    assert "unverified" not in prior.source.lower()


def test_segformer_prior_runs_mini_episode():
    mesh = registry.build("mesh", "dome", n=11)
    prior_provider = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "real"}}, seed=0)
    scene = registry.build("scenes", "mock_scenes").generate(mesh, prior_provider.table(), 2, seed=1)[0]
    prior = prior_provider.for_scene(scene)
    tissue = registry.build("tissue", "surrogate", seed=0)
    est = registry.build("estimator", "hertz_ls")
    mapper = registry.build("mapper", "graph_gp", n_modes=40)
    policy = registry.build("policy", "gp_straddle", seed=0)

    tissue.reset(scene, mesh)
    smap = mapper.reset(mesh, prior)
    policy.reset(mesh, prior)
    for left in range(5, 0, -1):
        v = policy.select(smap, mesh, prior, left)
        res = tissue.press(PressCommand(scene.scene_id, v, 0.004, 1.0))
        res.validate()
        obs = est(res)
        obs.validate()
        smap = mapper.update(obs)
        smap.validate(mesh.n_vertices)
    assert smap.n_obs == 5


def test_benchmark_prior_models_pure_python_helpers(tmp_path: Path):
    from perception.benchmark_prior_models import summarize_haptic_curve, write_confusion_artifact

    cpath = tmp_path / "cm.json"
    cm = [[8, 1, 0, 1], [0, 8, 1, 1], [0, 1, 7, 2], [1, 1, 1, 7]]
    write_confusion_artifact(cpath, "dummy", 1.5, cm, cm)
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"confusion_path": str(cpath)}}, seed=0)
    prior.table().validate()

    curve = tmp_path / "curve.csv"
    curve.write_text(
        "method,prior,seed,step,felt_rmse,detect_rate,dice_abn,dice_felt,auroc,sd_coverage,clean_fp\n"
        "gp_straddle,no_prior,0,5,0.08,0.24,0.04,0.04,0.9,1.0,0.0\n"
        "gp_straddle,no_prior,1,5,0.08,0.26,0.05,0.05,0.9,1.0,0.0\n",
        encoding="utf-8",
    )
    agg = summarize_haptic_curve(curve, budgets=(5,))
    assert agg["no_prior"][5]["dice_mean"] == pytest.approx(0.045)
    assert agg["no_prior"][5]["detect_mean"] == pytest.approx(0.25)
    assert agg["no_prior"][5]["clean_fp_mean"] == pytest.approx(0.0)


def test_medsam_preprocessing_and_metrics():
    from PIL import Image
    from perception.benchmark_medsam import binary_dice_iou, prepare_medsam_image, scale_boxes_to_1024

    arr_img = np.zeros((240, 320, 3), dtype=np.uint8)
    arr_img[20:100, 40:160, 0] = 200
    arr_img[20:100, 40:160, 1] = 100
    tens = prepare_medsam_image(Image.fromarray(arr_img))
    assert tens.shape == (3, 1024, 1024)
    assert tens.dtype == np.float32
    assert tens.min() == pytest.approx(0.0, abs=1e-6)
    assert tens.max() == pytest.approx(1.0, abs=1e-6)

    scaled = scale_boxes_to_1024([[40, 20, 160, 100]], width=320, height=240)
    assert scaled.shape == (1, 4)
    assert np.allclose(scaled[0], [128.0, 1024.0 * 20 / 240, 512.0, 1024.0 * 100 / 240])

    gt = np.zeros((10, 10), dtype=bool)
    gt[:4, :4] = True
    pred = np.zeros((10, 10), dtype=bool)
    pred[:4, :2] = True
    dice, iou = binary_dice_iou(pred, gt)
    assert dice == pytest.approx(2 * 8 / (8 + 16))
    assert iou == pytest.approx(8 / 16)
    assert binary_dice_iou(np.zeros((4, 4), dtype=bool), np.zeros((4, 4), dtype=bool)) == (1.0, 1.0)
