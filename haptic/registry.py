"""설정 파일의 이름 문자열 → 구현 클래스.

모듈끼리 직접 import하지 않도록, 구현은 "패키지.모듈:이름" 문자열로만 등록하고 쓸 때 import한다.
새 구현을 추가하면 아래 REGISTRY에 한 줄을 더한다(각 담당이 자기 kind만).

kind별로 기대하는 모양(규약 v1에 아직 없는 것은 비공식, docs/CONTRACT_REQUESTS.md R-001 참고)
- mesh:      make(**params) -> SurfaceMesh
- prior:     obj.table() -> OrganPrior(장기별 정상 강성 표), obj.for_scene(scene) -> OrganPrior
- scenes:    obj.generate(mesh, table, n, seed) -> list[Scene]
- tissue:    contracts.Tissue
- estimator: contracts.LocalEstimator
- mapper:    contracts.Mapper
- policy:    contracts.Policy
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

REGISTRY: dict[str, dict[str, str]] = {
    "mesh": {
        "mock_grid": "perception.mock:make_grid_mesh",
        "dome": "perception.baseline:make_dome_mesh",
        "organ_npz": "contact.organ_mesh:load_organ_mesh",
        "surface_npz": "contact.organ_mesh:load_surface_mesh",
        "amos_liver": "perception.surface_recon:make_amos_liver_mesh",
        "reconstructed_liver": "perception.surface_recon:make_reconstructed_liver_mesh",
    },
    "prior": {
        "mock_prior": "perception.mock:MockPerception",
        "confusion_prior": "perception.baseline:ConfusionPerception",
        "segformer_prior": "perception.calibrated_prior:SegFormerPrior",
        "rgb_prior": "perception.scene_rgb:RGBScenePrior",
    },
    "scenes": {
        "mock_scenes": "contact.mock:MockSceneGenerator",
        "fixed_organ": "contact.run_organ:FixedOrganSceneGenerator",
        "fem_valid_scenes": "explore.fem_method:FEMValidSceneGenerator",
        "organ_lesion_scenes": "explore.organ_scenes:OrganLesionSceneGenerator",
    },
    "tissue": {
        "mock": "contact.mock:MockTissue",
        "surrogate": "contact.surrogate:SurrogateTissue",
        "fem": "contact.fem:FEMTissue",
        "fem_organ": "contact.organ_fem:OrganFEMTissue",
        "cached": "contact.cache:CachedTissue",
    },
    "estimator": {
        "hertz_ls": "contact.mock:HertzLSEstimator",
        "hertz_ls_calibrated": "contact.geometry_calibration:CalibratedHertzEstimator",
    },
    "mapper": {
        "mock_nearest": "mapping.mock:NearestMapper",
        "graph_gp": "mapping.graph_gp:GraphGPMapper",
    },
    "policy": {
        "random": "explore.mock:RandomPolicy",
        "grid": "explore.mock:GridPolicy",
        "gp_uncertainty": "explore.mock:UncertaintyPolicy",
        "grid_geodesic": "explore.policies:GeodesicGridPolicy",
        "gp_ucb": "explore.policies:UCBPolicy",
        "gp_ucb_budget": "explore.budget_policy:BudgetUCBPolicy",
        "gp_straddle": "explore.policies:StraddlePolicy",
        "gp_straddle_budget": "explore.policies:BudgetStraddlePolicy",
        "gp_uncertainty_unobserved": "explore.state_selector:UnobservedUncertaintyPolicy",
        "state_selector": "explore.state_selector:StateSelectorPolicy",
        "state_selector_early_boundary": "explore.early_boundary_selector:EarlyBoundarySelectorPolicy",
        "fem_curve_coverage": "explore.fem_method:FEMCurveCoveragePolicy",
    },
}


def resolve(kind: str, name: str) -> Any:
    """이름 → 클래스나 함수 객체."""
    if kind not in REGISTRY:
        raise KeyError(f"알 수 없는 kind {kind!r}. 가능: {sorted(REGISTRY)}")
    if name not in REGISTRY[kind]:
        raise KeyError(f"{kind}에 {name!r} 없음. 가능: {sorted(REGISTRY[kind])}")
    module_name, attr = REGISTRY[kind][name].split(":")
    return getattr(importlib.import_module(module_name), attr)


def build(kind: str, spec: dict | str, **defaults: Any) -> Any:
    """spec = {"name": ..., "params": {...}} 또는 이름 문자열.

    defaults(예: seed)는 대상이 그 인자를 받을 때만 넘기고, params에 같은 키가 있으면 params가 우선한다.
    """
    if isinstance(spec, str):
        spec = {"name": spec}
    target = resolve(kind, spec["name"])
    params = dict(spec.get("params") or {})
    sig = inspect.signature(target)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    for k, v in defaults.items():
        if k not in params and (accepts_kwargs or k in sig.parameters):
            params[k] = v
    return target(**params)
