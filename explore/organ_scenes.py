"""장기 메시용 병변 장면 생성기. A가 내보낸 접촉 영역(카메라에 보이는 장기 표면) 아래에 병변을 둔다.

contact.mock.MockSceneGenerator와 같은 규칙이지만 (1) 병변의 기준 꼭짓점을 접촉 영역 안에서 고르고
(2) 병변 구가 장기 밖으로 나가면 다시 뽑는다(장기 FEM은 구가 장기 안에 완전히 들어 있어야 푼다).
누를 수 없는 뒷면 아래의 병변은 어떤 방법으로도 찾을 수 없어 평가에서 뺀다는 뜻이다. 이 제한을 결과에 함께 적는다.
장면 i의 병변 수는 i % 3 (0, 1, 2개가 같은 수).
"""

from __future__ import annotations

import numpy as np

from contact.mock import ray_hits_inclusion
from contact.organ_mesh import contains_point, surface_distance
from explore.regions import load_contact_region
from haptic.contracts import Inclusion, Scene


class OrganLesionSceneGenerator:
    def __init__(self, region_path, organ="liver", radius_m=(0.004, 0.010), depth_m=(0.003, 0.008),
                 stiffness_ratio=(2.5, 10.0), table_sd_scale=1.5, max_ray_m=0.025, scene_id_start=0,
                 min_separation_m=0.004):
        self.region_path, self.organ = region_path, organ
        self.radius_m, self.depth_m, self.stiffness_ratio = tuple(radius_m), tuple(depth_m), tuple(stiffness_ratio)
        self.table_sd_scale, self.max_ray_m = float(table_sd_scale), float(max_ray_m)
        self.scene_id_start, self.min_separation_m = int(scene_id_start), float(min_separation_m)

    def generate(self, mesh, table, n, seed):
        anchors = np.flatnonzero(load_contact_region(self.region_path, mesh).allowed_vertices)
        return [self._one(mesh, table, anchors, self.scene_id_start + i, i % 3, int(seed)) for i in range(int(n))]

    def _one(self, mesh, table, anchors, scene_id, count, seed):
        rng = np.random.default_rng([seed, scene_id])
        bg = float(rng.normal(table.mu_logE[self.organ], table.sd_logE[self.organ] * self.table_sd_scale))
        inclusions = []
        for _ in range(count):
            for _attempt in range(1000):
                v = int(rng.choice(anchors))
                r, depth = rng.uniform(*self.radius_m), rng.uniform(*self.depth_m)
                center = mesh.vertices[v] - mesh.normals[v] * (depth + r)
                if not contains_point(mesh, center) or surface_distance(mesh, center) <= r * 1.02:
                    continue
                if any(np.linalg.norm(center - o.center) < r + o.radius + self.min_separation_m for o in inclusions):
                    continue
                ratio = max(rng.uniform(*self.stiffness_ratio), table.abnormal_ratio * 1.01)
                inclusions.append(Inclusion(center.astype(np.float64), float(r), float(bg + np.log10(ratio))))
                break
            else:
                raise RuntimeError(f"장면 {scene_id}: 장기 안에 들어가는 병변을 만들지 못했다")
        gt_abnormal = np.zeros(mesh.n_vertices, dtype=bool)
        gt_logE = np.full(mesh.n_vertices, bg, dtype=np.float64)
        for inc in inclusions:
            hit = ray_hits_inclusion(mesh, inc, self.max_ray_m)
            gt_abnormal |= hit
            gt_logE[hit] = np.maximum(gt_logE[hit], inc.logE)
        return Scene(int(scene_id), self.organ, bg, inclusions, gt_abnormal, gt_logE, int(seed), mesh.mesh_id)
