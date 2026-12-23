"""Real networks on synthetic data; never download weights or clinical data."""

from dataclasses import asdict, replace
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from perception.prepare_dsad import materialize_row
from perception.train_vision import TrainConfig, load_config, optimizer_step, run_epoch, run_training, smoke_config
from perception.vision_data import VisionDataset, balanced_indices, class_weights
from perception.vision_metrics import VisionMetrics, vision_loss
from perception.vision_models import build_model, resolve_task
from perception.compare_vision import collect_runs, training_source
from perception.vision_cache import prepare_cache
from perception.run_vision_experiments import make_plan
from tests.test_perception_dsad import source_row, write_manifests


@pytest.fixture
def vision_root(tmp_path):
    records, written = [], set()
    for split, sid in (("train", "01"), ("validation", "03")):
        for i, organ in enumerate(("liver", "spleen", "pancreas", "colon")):
            row, _ = materialize_row(tmp_path, split, i, source_row(sid, organ, str(i), 40 + i * 30), 0.25, written)
            records.append(row)
    write_manifests(tmp_path, records)
    # Any accidental test access should fail, even though train/validation are usable.
    (tmp_path / "prepared/test.jsonl").write_text("DO NOT READ TEST DATA", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("name,task,channels", [
    ("resnet18", "classification", 512), ("segformer_b0", "joint", 256),
    ("segformer_b0", "classification", 256), ("mobilenetv4_unet", "joint", 960),
    ("mobilenetv4_unet", "classification", 960), ("deeplabv3_resnet50", "joint", 2048),
])
def test_real_candidates_backward_at_rectangular_resolution(name, task, channels):
    if name.startswith("segformer"):
        pytest.importorskip("transformers")
    if name.startswith("mobilenet"):
        pytest.importorskip("timm")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = build_model(name, task=task, pretrained=False)
    image = torch.randn(2, 3, 64, 96)
    output = model(image)
    assert output["class_logits"].shape == (2, 4)
    assert model.classifier[-1].in_features == channels
    if task == "joint":
        assert output["mask_logits"].shape == (2, 1, 64, 96)
    else:
        assert output["mask_logits"] is None
        assert model.decoder is None
    batch = {"label": torch.tensor([0, 2]), "mask": torch.ones(2, 1, 64, 96),
             "valid_pixels": torch.ones(2, 1, 64, 96)}
    loss, _ = vision_loss(output, batch, torch.ones(4))
    loss.backward()
    for module in (model.encoder, model.classifier, model.decoder):
        if module is not None:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert any(torch.any(g != 0) for g in grads)


def test_resnet_joint_and_unknown_candidates_fail_clearly():
    with pytest.raises(ValueError):
        resolve_task("resnet18", "joint")
    with pytest.raises(ValueError):
        resolve_task("wrong")


def test_losses_and_hard_mask_scores_ignore_letterbox_padding():
    logits = torch.zeros(2, 1, 6, 8, requires_grad=True)
    valid = torch.zeros_like(logits)
    valid[:, :, 1:5, 2:6] = 1
    batch = {"label": torch.tensor([0, 1]), "mask": valid.clone(), "valid_pixels": valid,
             "surgery_id": ["01", "03"]}
    outputs = {"class_logits": torch.tensor([[8., 0, 0, 0], [0, 8., 0, 0]]), "mask_logits": logits}
    loss, parts = vision_loss(outputs, batch, torch.ones(4))
    loss.backward()
    assert torch.all(logits.grad[valid == 0] == 0)
    modified = logits.detach().clone()
    modified[valid == 0] = 1000
    assert vision_loss(dict(outputs, mask_logits=modified), batch, torch.ones(4))[0] == loss.detach()
    metrics = VisionMetrics()
    metrics.update(dict(outputs, mask_logits=modified + valid), batch, parts)
    report = metrics.compute()
    assert report["dice"] == report["iou"] == report["dice_macro_class"] == 1
    assert report["segmentation_per_surgery"]["01"]["dice"] == 1


def test_confusion_and_macro_f1_use_all_four_classes():
    metrics = VisionMetrics()
    logits = torch.full((4, 4), -10.)
    logits[range(4), [0, 0, 2, 0]] = 10
    metrics.update({"class_logits": logits, "mask_logits": None},
                   {"label": torch.arange(4)}, {"loss": 2.0})
    report = metrics.compute()
    assert report["accuracy"] == report["balanced_accuracy"] == 0.5
    assert report["macro_f1"] == 0.375
    assert report["per_class"]["spleen"]["recall"] == 0
    assert report["loss"] == 2.0
    assert "dice" not in report


def test_training_adapter_retains_targets_and_pixel_validity(vision_root):
    dataset = VisionDataset(vision_root, "validation", 64)
    sample = dataset[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["mask"].shape == sample["valid_pixels"].shape == (1, 64, 64)
    assert torch.all(sample["mask"] <= sample["valid_pixels"])
    assert sample["valid_pixels"].sum() < 64 * 64
    assert dataset.class_counts() == [1, 1, 1, 1]
    with pytest.raises(ValueError):
        VisionDataset(vision_root, "validation", 64, augment=True)


def test_train_augmentation_is_seeded_and_aligned(vision_root):
    dataset = VisionDataset(vision_root, "train", 64, augment=True)
    torch.manual_seed(1)
    first = dataset[0]
    torch.manual_seed(1)
    second = dataset[0]
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])
    assert torch.all(first["mask"] <= first["valid_pixels"])


def test_cache_matches_uncached_tensors_and_worker_pickling(vision_root):
    import pickle
    cache = vision_root / "cache"
    prepare_cache(vision_root, cache, image_size=64, workers=2)
    for split in ("train", "validation"):
        plain = VisionDataset(vision_root, split, 64, augment=split == "train")
        cached = VisionDataset(vision_root, split, 64, augment=split == "train", data_cache=cache)
        cached = pickle.loads(pickle.dumps(cached))
        for index in range(len(plain)):
            torch.manual_seed(index)
            expected = plain[index]
            torch.manual_seed(index)
            actual = cached[index]
            assert expected.keys() == actual.keys()
            for key in expected:
                if isinstance(expected[key], torch.Tensor):
                    assert torch.equal(expected[key], actual[key])
                else:
                    assert expected[key] == actual[key]
    with pytest.raises(ValueError, match="differs"):
        VisionDataset(vision_root, "train", 32, data_cache=cache)
    path = vision_root / "prepared/train.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="differs"):
        VisionDataset(vision_root, "train", 64, data_cache=cache)


def test_class_weights_and_diagnostic_subsets():
    weights = class_weights([10, 20, 10, 100])
    assert weights.mean() == pytest.approx(1)
    assert weights[0] / weights[3] == pytest.approx(10)
    records = [{"label_id": i % 4} for i in range(40)]
    indices = balanced_indices(records, 8, 2)
    assert indices == balanced_indices(records, 8, 2)
    assert len(indices) == len(set(indices)) == 8
    assert np.bincount([records[i]["label_id"] for i in indices]).tolist() == [2, 2, 2, 2]
    with pytest.raises(ValueError):
        class_weights([0, 1, 1, 1])


@pytest.mark.parametrize("changes", [
    {"train_limit": 8}, {"image_size": 33}, {"learning_rate": float("nan")},
    {"dropout": 1}, {"amp": "yes"}, {"batch_size": 1},
    {"model": "segformer_b0", "lambda_seg": 0},
])
def test_invalid_training_config_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(TrainConfig(), **changes).validate()


def test_unknown_yaml_key_does_not_silently_change_recipe(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("epochs: 4\nlearing_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)


def test_comparison_rejects_diagnostics_and_different_recipes(tmp_path):
    import yaml
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "summary.json").write_text(json.dumps({"eligible_for_comparison": False, "run_kind": "smoke"}))
    with pytest.raises(ValueError, match="not eligible"):
        collect_runs([a])
    for folder, model in ((a, "resnet18"), (b, "segformer_b0")):
        summary = {"eligible_for_comparison": True, "run_kind": "training", "model": model,
                   "task": resolve_task(model), "seed": 0, "best_epoch": 1,
                   "best_validation": {"macro_f1": 0.3, "balanced_accuracy": 0.4, "accuracy": 0.5},
                   "parameter_count": 10, "forward_benchmark": {"median_ms": 2}}
        (folder / "summary.json").write_text(json.dumps(summary))
        (folder / "config.yaml").write_text(yaml.safe_dump(asdict(TrainConfig(model=model))))
        (folder / "metadata.json").write_text(json.dumps({"manifest_sha256": {"train": "a", "validation": "b"}}))
    rows, protocol = collect_runs([a, b])
    assert len(rows) == 2
    assert protocol["recipe"]["image_size"] == 512
    with pytest.raises(ValueError, match="Duplicate"):
        collect_runs([a, a])
    config = asdict(TrainConfig(model="segformer_b0", image_size=256))
    (b / "config.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="different"):
        collect_runs([a, b])


def test_full_training_plan_has_three_candidates_and_two_controls(tmp_path):
    plan = make_plan(TrainConfig(), tmp_path, seed=0)
    assert len(plan) == len({config.out for config in plan}) == 5
    assert [(config.model, config.task) for config in plan] == [
        ("resnet18", "classification"), ("segformer_b0", "joint"),
        ("mobilenetv4_unet", "joint"), ("segformer_b0", "classification"),
        ("mobilenetv4_unet", "classification")]
    assert all(not config.smoke and config.epochs == 30 for config in plan)
    with pytest.raises(ValueError, match="full-data"):
        make_plan(smoke_config(TrainConfig()), tmp_path, seed=0)


def test_source_compatibility_is_explicit_and_exact():
    original, fixed, unrelated = "a" * 64, "b" * 64, "c" * 64
    first = {"source_sha256": {"train_vision.py": original, "report_vision.py": "one"}}
    second = {"source_sha256": {"train_vision.py": fixed, "report_vision.py": "two"}}
    assert training_source(first) != training_source(second)
    compatibility = {"schema_version": 1, "reason": "Validation-only numerical recovery; finite paths unchanged",
                     "files": {"train_vision.py": {"canonical": original, "accepted": [original, fixed]}}}
    assert training_source(first, compatibility) == training_source(second, compatibility)
    second["source_sha256"]["train_vision.py"] = unrelated
    assert training_source(first, compatibility) != training_source(second, compatibility)
    assert "report_vision.py" not in training_source(first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA evaluation AMP fallback regression")
def test_nonfinite_amp_evaluation_retries_once_without_changing_training():
    class RangeFixture(torch.nn.Module):
        def __init__(self, corrupt=False):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([5., 1., 0., -1.]))
            self.calls, self.corrupt = [], corrupt

        def forward(self, image):
            enabled = torch.is_autocast_enabled("cuda")
            self.calls.append(enabled)
            logits = self.logits.expand(len(image), -1)
            if enabled or self.corrupt:
                logits = logits * float("nan")
            return {"class_logits": logits, "mask_logits": None}

    loader = torch.utils.data.DataLoader([
        {"image": torch.ones(3,32,32), "label": torch.tensor(0)} for _ in range(2)], batch_size=2)
    config = TrainConfig(device="cuda", amp=True)
    weights = torch.ones(4, device="cuda")
    model = RangeFixture().cuda()
    before = model.logits.detach().clone()
    result = run_epoch(model, loader, torch.device("cuda"), weights, config)
    assert result["fp32_fallback_batches"] == 1
    assert result["accuracy"] == 1
    assert model.calls == [True, False]
    assert torch.equal(model.logits, before)
    model.calls.clear()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(FloatingPointError):
        run_epoch(model, loader, torch.device("cuda"), weights, config, optimizer=optimizer,
                  scaler=torch.amp.GradScaler("cuda", enabled=False))
    assert model.calls == [True]
    corrupt = RangeFixture(corrupt=True).cuda()
    with pytest.raises(FloatingPointError):
        run_epoch(corrupt, loader, torch.device("cuda"), weights, config)
    assert corrupt.calls == [True, False]


class TinyModel(torch.nn.Module):
    """Fast deterministic integration fixture; real backbones are tested above."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.AdaptiveAvgPool2d(1),
                                       torch.nn.Flatten(), torch.nn.Dropout(0.2), torch.nn.Linear(4, 4))
        self.metadata = {"model": "fixture"}

    def forward(self, image):
        return {"class_logits": self.net(image), "mask_logits": None}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP overflow regression")
def test_amp_overflow_skips_update_then_recovers():
    model = torch.nn.Linear(3, 4).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    before = model.weight.detach().clone()
    hook = model.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
    loss = model(torch.ones(2, 3, device="cuda")).square().mean()
    assert optimizer_step(loss, model, optimizer, scaler, 1) is False
    assert torch.equal(model.weight, before)
    assert scaler.get_scale() == 512
    hook.remove()
    optimizer.zero_grad(set_to_none=True)
    loss = model(torch.ones(2, 3, device="cuda")).square().mean()
    assert optimizer_step(loss, model, optimizer, scaler, 1) is True
    assert not torch.equal(model.weight, before)


def test_resume_matches_uninterrupted_training_and_never_opens_test(vision_root, monkeypatch):
    monkeypatch.setattr("perception.train_vision.build_model", TinyModel)
    config = smoke_config(TrainConfig(root=str(vision_root), device="cpu", num_threads=2),
                          image_size=32, batch_size=2, epochs=3, augment=True, patience=3)
    full_out, resumed_out = vision_root / "full", vision_root / "resumed"
    full_config, resumed_config = replace(config, out=str(full_out)), replace(config, out=str(resumed_out))
    full = run_training(full_config)
    stopped = run_training(resumed_config, stop_after_epoch=1)
    assert stopped["status"] == "stopped_after_epoch"
    resumed = run_training(resumed_config, resume=resumed_out / "last.pt")
    full_state = torch.load(full_out / "last.pt", weights_only=True)
    resumed_state = torch.load(resumed_out / "last.pt", weights_only=True)
    assert full_state["history"] == resumed_state["history"]
    assert all(torch.equal(value, resumed_state["model_state"][key]) for key, value in full_state["model_state"].items())
    assert full["best_validation"] == resumed["best_validation"]
    assert resumed["test_accessed"] is False
    assert resumed["eligible_for_comparison"] is False
    assert json.loads((resumed_out / "metadata.json").read_text())["train_class_counts"] == [1, 1, 1, 1]
    with pytest.raises(FileExistsError):
        run_training(resumed_config)
    with pytest.raises(ValueError, match="configuration"):
        run_training(replace(resumed_config, seed=5), resume=resumed_out / "last.pt")
    with (vision_root / "prepared/train.jsonl").open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="manifest changed"):
        run_training(resumed_config, resume=resumed_out / "last.pt")
