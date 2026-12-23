"""누르기 결과를 파일에 저장해 두고 같은 입력이 오면 다시 풀지 않는 조직 래퍼. 시간 제한도 건다.

FEM은 결정적이라 (메시, 장면의 재료·내포물, 꼭짓점, 압입 조건, FEM 설정)이 같으면 결과가 같다.
처음 누를 때 실제 FEM을 풀어 저장하고, 여러 정책·시드를 비교할 때 같은 누르기를 다시 풀지 않는다.
정책은 누르기 전에 결과를 볼 수 없다(저장소는 press() 안에서만 읽는다). 접촉 불가도 저장해 같은 오류를 다시 낸다.

timeout_s를 주면 FEM을 별도 프로세스에서 풀고, 그 시간 안에 끝나지 않으면 프로세스를 끊고
InfeasibleContactError로 알린다. 장기 메시에서 드물게 요소 생성이 끝나지 않는 꼭짓점이 있어서다(보통 1초).
그런 꼭짓점은 접촉 불가와 똑같이 다뤄진다(예산을 쓰지 않고 다른 곳을 고른다).

설정: tissue: {name: cached, params: {tissue: {name: fem_organ, params: {...}}, cache_dir: results/.../cache, timeout_s: 30}}
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import tempfile
from pathlib import Path

import numpy as np

from haptic import registry
from haptic.contracts import PressResult
from haptic.errors import InfeasibleContactError

_FIELDS = ("depth_m", "force_N", "contact_ok", "peak_force_N", "probe_radius_m", "poisson_ratio", "backend")


def _serve(connection, spec, seed):
    tissue = registry.build("tissue", spec, seed=seed)
    while True:
        message = connection.recv()
        if message[0] == "reset":
            tissue.reset(message[1], message[2])
        elif message[0] == "press":
            try:
                result = tissue.press(message[1])
                connection.send(("ok", {name: getattr(result, name) for name in _FIELDS}))
            except InfeasibleContactError as exc:
                connection.send(("infeasible", str(exc)))
            except Exception as exc:  # 요소 퇴화 등 FEM 내부 실패도 그 꼭짓점의 접촉 불가로 본다
                connection.send(("infeasible", f"{type(exc).__name__}: {exc}"))
        else:
            return


class CachedTissue:
    def __init__(self, tissue, cache_dir, timeout_s: float | None = None, seed: int = 0):
        self.spec = tissue if isinstance(tissue, dict) else {"name": tissue}
        self.seed = seed
        self.timeout_s = None if timeout_s is None else float(timeout_s)
        self.inner = registry.build("tissue", self.spec, seed=seed)  # reset의 장면 검사와 timeout 없는 실행에 쓴다
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0
        self._child = None

    def reset(self, scene, mesh):
        self.inner.reset(scene, mesh)
        self.scene, self.mesh = scene, mesh
        digest = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode())
        digest.update(mesh.mesh_id.encode())
        for array in (mesh.vertices, mesh.faces, mesh.normals):
            digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(np.float64(scene.background_logE).tobytes())
        for inc in scene.inclusions:
            digest.update(np.r_[np.asarray(inc.center, dtype=np.float64), inc.radius, inc.logE].tobytes())
        self._scene_key = digest.hexdigest()[:24]
        self._child_ready = False

    def _stop_child(self):
        if self._child is not None:
            process, connection = self._child
            process.kill()
            process.join()
            connection.close()
            self._child = None

    def __del__(self):
        try:
            self._stop_child()
        except Exception:
            pass

    def _solve(self, cmd):
        if self.timeout_s is None:
            try:
                result = self.inner.press(cmd)
            except InfeasibleContactError as exc:
                return "infeasible", str(exc)
            return "ok", {name: getattr(result, name) for name in _FIELDS}
        if self._child is None:
            parent, child = multiprocessing.get_context("fork").Pipe()
            process = multiprocessing.get_context("fork").Process(target=_serve, args=(child, self.spec, self.seed), daemon=True)
            process.start()
            self._child, self._child_ready = (process, parent), False
        process, connection = self._child
        if not self._child_ready:
            connection.send(("reset", self.scene, self.mesh))
            self._child_ready = True
        connection.send(("press", cmd))
        if not connection.poll(self.timeout_s):
            self._stop_child()
            return "infeasible", f"FEM이 {self.timeout_s:g}초 안에 끝나지 않음"
        return connection.recv()

    def press(self, cmd):
        key = hashlib.sha256(f"{self._scene_key}|{int(cmd.vertex_id)}|{float(cmd.max_depth_m)!r}|{float(cmd.max_force_N)!r}".encode())
        path = self.cache_dir / self._scene_key[:2] / f"{self._scene_key}_{int(cmd.vertex_id)}_{key.hexdigest()[:8]}.npz"
        if path.exists():
            self.hits += 1
            with np.load(path, allow_pickle=False) as data:
                status, payload = ("infeasible", str(data["message"].item())) if data["infeasible"].item() else (
                    "ok", {name: data[name] for name in _FIELDS})
        else:
            self.misses += 1
            status, payload = self._solve(cmd)
            arrays = {"message": payload} if status == "infeasible" else {"message": "", **payload}
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
                np.savez(f, infeasible=status == "infeasible", **arrays)
            os.replace(f.name, path)
        if status == "infeasible":
            raise InfeasibleContactError(payload)
        return PressResult(cmd, np.asarray(payload["depth_m"], dtype=np.float64), np.asarray(payload["force_N"], dtype=np.float64),
                           bool(payload["contact_ok"]), float(payload["peak_force_N"]), float(payload["probe_radius_m"]),
                           float(payload["poisson_ratio"]), str(payload["backend"]))
