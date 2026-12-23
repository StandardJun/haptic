"""D 최종 방법(상태 기반 정책 선택기 + 학습된 판정 단계)을 루트로 옮긴 것의 검사.

보존본(experiments/surrogate_router)의 기록과 같은 숫자가 나오는지, 접촉 영역 제한과 함께 동작하는지,
판정 단계가 정책이 보는 지도를 바꾸지 않는지 확인한다.
"""

import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

from explore.regions import ContactRegion
from explore.run_episode import Episode, run_rows
from haptic import registry

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "surrogate_router" / "code"
HEAD = str(ROOT / "explore" / "anomaly_head_spatial_l2_0p01_w0p25.json")
COMPARED = ("dice", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "n_pred_abnormal", "n_gt_abnormal")


def archive_config(method, n_scenes, budget=40):
    cfg = yaml.safe_load((ARCHIVE / "configs" / "d_learned_anomaly_head.yaml").read_text(encoding="utf-8"))
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(cfg["priors"][0]["override"]))
    m = next(m for m in cfg["methods"] if m["name"] == method)
    c.update(n_scenes=n_scenes, policy=m["policy"], seed=0, scene_seed=cfg["scene_seed"], budget=budget, name="t")
    # 보존본은 임시 강성 표에서 만든 기록이다. 같은 표를 지정해야 같은 장면이 나온다.
    c["prior"]["params"]["table_path"] = str(ARCHIVE / "perception" / "organ_priors.yaml")
    if m.get("prediction_head"):
        c["prediction_head"] = HEAD
    return c


def test_root_port_reproduces_archived_rows():
    n = 4
    rows = run_rows(archive_config("head_model", n))
    with open(ARCHIVE / "fixtures" / "smoke_expected.csv", encoding="utf-8") as f:
        expected = {(int(r["scene_id"]), int(r["step"])): r for r in csv.DictReader(f)
                    if r["method"] == "head_model" and r["prior"] == "prior" and r["seed"] == "0" and int(r["scene_id"]) < n}
    assert len(rows) == len(expected) == n * 41
    head_changed_something = False
    for row in rows:
        old = expected[(row["scene_id"], row["step"])]
        for key in COMPARED:
            np.testing.assert_allclose(float(row[key]), float(old[key]), rtol=0, atol=1e-12, equal_nan=True)
    raw = run_rows({k: v for k, v in archive_config("head_model", n).items() if k != "prediction_head"})
    for a, b in zip(rows, raw):
        assert a["vertex_id"] == b["vertex_id"]  # 판정 단계는 누르는 위치를 바꾸지 않는다
        assert a["logE_rmse"] == b["logE_rmse"]  # 강성 지도도 그대로
        if a["step"] <= 10:
            assert a["n_pred_abnormal"] == b["n_pred_abnormal"]  # 첫 10회는 원래 지도 그대로
        head_changed_something |= a["n_pred_abnormal"] != b["n_pred_abnormal"]
    assert head_changed_something


def test_head_file_matches_archive():
    archived = ARCHIVE / "results" / "d_anomaly_head_training" / "models" / "spatial_l2_0p01_w0p25.json"
    assert Path(HEAD).read_bytes() == archived.read_bytes()


def test_report_map_leaves_policy_map_untouched():
    episode = Episode(archive_config("head_model", 3, budget=20))
    episode.reset(episode.scenes[2])
    for step in range(1, 21):
        episode.next_contact(21 - step)
        before = copy.deepcopy(episode.smap)
        reported = episode.report_map()
        np.testing.assert_array_equal(episode.smap.p_abnormal, before.p_abnormal)
        np.testing.assert_array_equal(reported.mean_logE, before.mean_logE)
        np.testing.assert_array_equal(reported.sd_logE, before.sd_logE)


@pytest.mark.parametrize("name", ["gp_uncertainty_unobserved", "state_selector", "state_selector_early_boundary"])
def test_router_stays_inside_contact_region(name):
    c = archive_config("early_router", 1, budget=12)
    c["policy"] = name
    episode = Episode(c)
    mask = np.zeros(episode.mesh.n_vertices, dtype=bool)
    allowed = np.arange(100, 400, 13)
    mask[allowed] = True
    episode.reset(episode.scenes[0])
    episode.region = ContactRegion(episode.mesh.mesh_id, mask)
    episode.policy.set_contact_region(episode.region)
    episode.policy.reset(episode.mesh, episode.prior)
    picked = [episode.next_contact(12 - i)[0].command.vertex_id for i in range(12)]
    assert set(picked) <= set(allowed.tolist())
    assert len(set(picked)) == 12


def test_router_is_registered_with_same_names_as_archive():
    policy = registry.build("policy", "state_selector_early_boundary", seed=0)
    assert set(policy.experts) == {"coverage", "uncertainty", "boundary"}
