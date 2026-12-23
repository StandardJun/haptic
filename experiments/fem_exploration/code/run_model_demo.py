"""실행: python run_model_demo.py --budget 40 (또는 --budget 45)

실제 TRAIN1001의 선택된 40회 또는45회 누르기를 순서대로 재생합니다.
정답 지도나 미측정 위치의 힘 곡선을 입력하지 않습니다. 새 FEM 계산도 없습니다.
원래 실행에서 저장한 지점의 예측과 배포용 모델 예측을 비교합니다.
"""
from pathlib import Path
import json
import os
import argparse

import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

from haptic import registry
from haptic.contracts import LocalStiffnessObs, OrganPrior, PressCommand, PressResult
from explore.fem_budget_extension import FEMBudgetExtensionPolicy
from explore.fem_residual_curve_head import FEMResidualCurveHead
from explore.fem_calibrated_reconstruction import FEMCalibratedReconstruction
from explore.regions import ContactRegion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget',type=int,choices=[40,45],default=40)
    budget = parser.parse_args().budget
    data = json.loads((ROOT / 'demo_input.json').read_text())
    paths = json.loads((ROOT / 'bundle_paths.json').read_text())
    mesh = registry.build('mesh', data['mesh'])
    prior = OrganPrior(**data['prior'])
    mapper = registry.build('mapper', data['mapper'])
    policy = FEMBudgetExtensionPolicy(paths['coverage'], seed=0)
    policy.set_contact_region(ContactRegion(
        mesh.mesh_id, np.asarray(data['allowed_vertices'], dtype=bool)))
    policy.reset(mesh, prior)
    head = FEMResidualCurveHead(paths['models'][str(budget)], mesh)
    reconstruction = FEMCalibratedReconstruction(paths['reconstruction'], mesh)
    raw = mapper.reset(mesh, prior)
    observations, presses = [], []
    with np.load(ROOT / 'demo_expected.npz') as archive:
        expected = {key: archive[key] for key in archive.files}
    saved_steps = {int(step):i for i,step in enumerate(expected['steps'])}
    for step in range(budget+1):
        if step:
            observation = LocalStiffnessObs(**data['observations'][step - 1])
            selected = policy.select(raw, mesh, prior, budget + 1 - step)
            assert selected == observation.vertex_id, '탐색 경로가 다릅니다'
            press_data = dict(data['presses'][step - 1])
            press_data['command'] = PressCommand(**press_data['command'])
            for key in ['depth_m', 'force_N']:
                press_data[key] = np.asarray(press_data[key], dtype=float)
            observations.append(observation)
            presses.append(PressResult(**press_data))
            raw = mapper.update(observation)
        prediction = head.predict_map(raw, prior, observations, presses)
        prediction = reconstruction.reconstruct(prediction, observations)
        if step not in saved_steps:continue
        tolerances = {'p_abnormal': 1e-8, 'mean_logE': 1e-12, 'sd_logE': 1e-12}
        for field, tolerance in tolerances.items():
            np.testing.assert_allclose(
                getattr(prediction, field), expected[field][saved_steps[step]],
                rtol=0, atol=tolerance, err_msg=f'접촉 {step}회, {field}',
            )
    print(f'성공: {budget}회버전 실제 측정 경로와 예측이 원래 코드와 일치합니다.')


if __name__ == '__main__':
    main()
