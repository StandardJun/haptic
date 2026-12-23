"""C 추론·지도: 메시 위 계층적 GP Mapper.

모델 (docs/mapping/README.md에 유도와 직관)
    f(v) = b + g(v)                       꼭짓점 v의 log10(E/Pa)
    b | 장기 o, 정상     ~ N(mu_o, sd_o²)                       환자 배경 강성
    b | 장기 o, 미만성   ~ N(mu_o + Δ, sd_o² + sd_Δ²)           배경 전체가 단단해진 상태(예: 섬유화)
    g = Φ w,  w ~ N(0, diag(S))            국소 편차. Φ는 표면 고유모드, S는 Matérn 스펙트럼
    y = f(v) + ε,  ε ~ N(0, sd_obs² + τ²)  관측. τ는 Hertz 모델 오차를 덮는 바닥 잡음

θ = [b, w]에 대해 선형 가우시안이라 관측 1개마다 칼만 갱신(rank-1)으로 사후 분포가 닫힌 형태로 나온다.
가설(장기 × {정상, 미만성})마다 따로 계산하고, 각 가설의 주변 우도(관측이 그 가설에서 얼마나
그럴듯한가)로 가설 확률을 갱신한다.
p_abnormal(v) = P(g(v) > log10 k) = P(f(v) − b > log10 k).
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import ndtr

from haptic.contracts import ORGANS, LocalStiffnessObs, OrganPrior, StiffnessMap, SurfaceMesh
from mapping.spectral import eigenmodes, matern_spectrum

_VAR_FLOOR = 1e-10


class _Hypothesis:
    """가설 하나(장기 × 배경 상태)의 사후 분포와 꼭짓점별 요약값."""

    def __init__(self, organ: str, state: str, log_prior: float, mu_b: float, sd_b: float, S: np.ndarray, var_g0: np.ndarray):
        self.organ = organ
        self.state = state
        self.log_prior = log_prior
        self.log_evidence = 0.0
        self.theta = np.concatenate([[mu_b], np.zeros(len(S))])
        self.P = np.diag(np.concatenate([[sd_b**2], S]))
        n = len(var_g0)
        self.mean_g = np.zeros(n)
        self.var_g = var_g0.copy()
        self.mean_f = np.full(n, mu_b)
        self.var_f = var_g0 + sd_b**2

    def update(self, H: np.ndarray, v: int, y: float, r: float) -> None:
        h = H[v]
        Ph = self.P @ h
        s = float(h @ Ph) + r  # 예측 분산
        resid = y - float(h @ self.theta)  # 예측과 관측의 차이(혁신)
        self.log_evidence += -0.5 * (np.log(2 * np.pi * s) + resid**2 / s)

        cov_f = H @ Ph  # 모든 꼭짓점 f와 이번 관측 사이 공분산
        cov_g = cov_f - Ph[0]  # H = [1, Φ]이므로 g 부분은 b 성분을 뺀 것
        self.mean_f += cov_f * (resid / s)
        self.var_f = np.maximum(self.var_f - cov_f**2 / s, _VAR_FLOOR)
        self.mean_g += cov_g * (resid / s)
        self.var_g = np.maximum(self.var_g - cov_g**2 / s, _VAR_FLOOR)
        self.theta += Ph * (resid / s)
        self.P -= np.outer(Ph, Ph) / s
        self.P = 0.5 * (self.P + self.P.T)


class GraphGPMapper:
    """
    lengthscale_m: 국소 강성 편차의 상관 길이 [m].
    lengthscale_reference_area_m2: 지정하면 입력 표면 삼각형 면적의 합을 기준 면적으로 나눈 뒤
        그 제곱근을 lengthscale_m에 곱한다. 생략하면 lengthscale_m를 그대로 쓴다.
    nu: Matérn 매끄러움(1.5 = 한 번 미분 가능).
    sigma_g: 국소 편차의 사전 표준편차 [log10 Pa]. 0.3 = log10(2) → 사전에서 k=2배 초과 확률 약 16%.
    n_modes: 쓸 고유모드 수(상수 모드 제외).
    model_noise: 관측 분산에 더하는 바닥 잡음 τ [log10 Pa].
    hierarchical: False면 배경을 장기 평균으로 고정(ablation, 사전 표준편차를 1e-4로).
    normalize_variance: True면 꼭짓점마다 사전 분산을 sigma_g²로 맞춘다(경계 인공물 제거).
    diffuse_prob: 미만성 질환(배경 전체 상승) 가설의 사전 확률. 0이면 가설을 만들지 않는다.
    diffuse_shift, diffuse_sd: 미만성 상태의 배경 상승 Δ의 평균과 표준편차 [log10 Pa]. 임시값.
    broad_prob: "사전이 이 환자에게 안 맞는다" 가설의 사전 확률. 0이면 만들지 않는다.
        이 가설의 배경은 N(mu_o, broad_sd²)로 정상 가설보다 훨씬 넓다. 처음 몇 번 누른 값이 장기 표와 크게 다르면
        (아주 무르거나 아주 단단한 환자) 이 가설로 옮겨 가서 표를 약하게 믿는다.
    broad_sd: 그 가설의 배경 표준편차 [log10 Pa].
    background: 이상 판정에 쓰는 배경. "model"은 칼만 필터의 b 그대로, "robust"는 혹으로 보이지 않는 관측만으로
        다시 잰 배경. 지도 평균(mean_logE)은 두 경우 같고 p_abnormal과 background_logE만 달라진다.
    inlier_frac: robust에서 "혹이 아니다"로 보는 범위. 배경 + inlier_frac · log10 k 아래인 관측만 배경 계산에 쓴다.
    background_obs_sd: robust에서 정상 조직 관측 하나가 배경에서 벗어나는 정도 [log10 Pa](관측 잡음 + 정상 조직의 얼룩).
    apparent_contrast_scale: 압입 보정에서 얻은 겉보기 로그 강성 대비 / 재료 로그 강성 대비.
        이상 확률의 강성 문턱에만 곱한다. 기본값 1은 재료 강성 문턱을 그대로 쓴다.
    single_hypothesis: True면 가설을 하나만 둔다. 배경 사전은 장기 확률로 섞은 분포의 평균과 분산을 갖는
        가우시안 하나다(평균 = Σ p_o·mu_o, 분산 = Σ p_o·(sd_o² + mu_o²) − 평균²). 미만성·broad 상태는 쓰지 않는다.
        장기 인식이 틀려도 배경은 관측 몇 개로 다시 정해지므로 가설을 나눠 둘 필요가 없다는 판단이다.
    """

    def __init__(
        self,
        lengthscale_m: float = 0.008,
        nu: float = 1.5,
        sigma_g: float = 0.3,
        n_modes: int = 200,
        model_noise: float = 0.05,
        hierarchical: bool = True,
        normalize_variance: bool = True,
        diffuse_prob: float = 0.2,
        diffuse_shift: float = 0.5,
        diffuse_sd: float = 0.2,
        background: str = "model",
        inlier_frac: float = 0.5,
        background_obs_sd: float = 0.05,
        broad_prob: float = 0.0,
        broad_sd: float = 0.5,
        lengthscale_reference_area_m2: float | None = None,
        apparent_contrast_scale: float = 1.0,
        single_hypothesis: bool = False,
    ):
        self.single_hypothesis = bool(single_hypothesis)
        if not 0.0 <= broad_prob < 1.0 or diffuse_prob + broad_prob >= 1.0:
            raise ValueError("broad_prob는 [0, 1) 범위이고 diffuse_prob와의 합이 1보다 작아야 한다")
        self.broad_prob = broad_prob
        self.broad_sd = broad_sd
        if background not in ("model", "robust"):
            raise ValueError("background는 model 또는 robust")
        self.background = background
        self.inlier_frac = inlier_frac
        self.background_obs_sd = background_obs_sd
        if not 0.0 <= diffuse_prob < 1.0:
            raise ValueError("diffuse_prob는 [0, 1) 범위")
        self.diffuse_prob = diffuse_prob
        self.diffuse_shift = diffuse_shift
        self.diffuse_sd = diffuse_sd
        if not np.isfinite(lengthscale_m) or lengthscale_m <= 0:
            raise ValueError("lengthscale_m must be finite and positive")
        if lengthscale_reference_area_m2 is not None and (
            not np.isfinite(lengthscale_reference_area_m2) or lengthscale_reference_area_m2 <= 0
        ):
            raise ValueError("lengthscale_reference_area_m2 must be finite and positive")
        self.lengthscale_m = lengthscale_m
        self.lengthscale_reference_area_m2 = lengthscale_reference_area_m2
        if not np.isfinite(apparent_contrast_scale) or not 0 < apparent_contrast_scale <= 1:
            raise ValueError("apparent_contrast_scale must be finite and in (0, 1]")
        self.apparent_contrast_scale = apparent_contrast_scale
        self.nu = nu
        self.sigma_g = sigma_g
        self.n_modes = n_modes
        self.model_noise = model_noise
        self.hierarchical = hierarchical
        self.normalize_variance = normalize_variance
        self._basis_cache: dict = {}

    # ------------------------------------------------------------ 기저

    def _basis(self, mesh: SurfaceMesh) -> tuple[np.ndarray, np.ndarray]:
        """(Φ (N, K), S (K,)). 같은 메시면 재사용(고유값 분해가 가장 비싼 단계)."""
        geometry = hashlib.blake2b(digest_size=16)
        geometry.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64))
        geometry.update(np.ascontiguousarray(mesh.faces, dtype=np.int64))
        key = (mesh.n_vertices, geometry.digest(), self.n_modes, self.lengthscale_m, self.lengthscale_reference_area_m2,
               self.nu, self.sigma_g, self.normalize_variance)
        if key not in self._basis_cache:
            lam, phi, mass = eigenmodes(mesh, self.n_modes)
            area_m2 = float(mass.sum())
            lengthscale_m = self.lengthscale_m
            if self.lengthscale_reference_area_m2 is not None:
                lengthscale_m *= np.sqrt(area_m2 / self.lengthscale_reference_area_m2)
            # 상수 모드(λ=0)는 버린다: 표면 전체를 같이 올리는 성분은 배경 b가 맡는다
            lam, phi = lam[1:], phi[:, 1:]
            S = matern_spectrum(lam, lengthscale_m, self.nu)
            var_v = (phi**2) @ S
            if self.normalize_variance:
                # 자유 경계 근처에서 모드 진폭이 커서 사전 분산이 부푸는 것을 없앤다: 모든 꼭짓점 사전 분산 = sigma_g²
                phi = phi * (self.sigma_g / np.sqrt(var_v))[:, None]
            else:
                S = S * self.sigma_g**2 / (mass @ var_v / mass.sum())  # 면적 가중 평균 사전 분산 = sigma_g²
            info = {"n_modes": len(S), "lambda_max": float(lam[-1]), "spectrum_tail_ratio": float(S[-1] / S[0]),
                    "prior_var_max_over_min": float(var_v.max() / var_v.min()),
                    "surface_area_m2": area_m2, "effective_lengthscale_m": float(lengthscale_m)}
            self._basis_cache[key] = (phi, S, info)
        phi, S, info = self._basis_cache[key]
        self.info = info.copy()
        return phi, S

    # ------------------------------------------------------------ Mapper 인터페이스

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> StiffnessMap:
        self.mesh, self.prior = mesh, prior
        phi, S = self._basis(mesh)
        self.H = np.hstack([np.ones((mesh.n_vertices, 1)), phi])
        var_g0 = (phi**2) @ S
        self._var_g0 = var_g0
        self.hyps = []
        self._b_prior: list[tuple[float, float]] = []  # 가설별 배경 사전 (평균, 표준편차). robust 배경 계산용
        if self.single_hypothesis:
            organs = [o for o in ORGANS if prior.organ_probs[o] > 0]
            p = np.array([prior.organ_probs[o] for o in organs], dtype=float)
            p = p / p.sum()
            mu = np.array([prior.mu_logE[o] for o in organs])
            sd = np.array([prior.sd_logE[o] for o in organs])
            mu_b = float(p @ mu)
            sd_b = float(np.sqrt(p @ (sd**2 + mu**2) - mu_b**2)) if self.hierarchical else 1e-4
            self._b_prior.append((mu_b, sd_b))
            self.hyps.append(_Hypothesis(organ="mixed", state="normal", log_prior=0.0, mu_b=mu_b, sd_b=sd_b, S=S, var_g0=var_g0))
        for o in ([] if self.single_hypothesis else ORGANS):
            if prior.organ_probs[o] <= 0:  # 확률 0인 장기는 계산하지 않는다
                continue
            mu, sd = prior.mu_logE[o], prior.sd_logE[o]
            # (상태, 상태 확률, 배경 평균, 배경 표준편차)
            states = [("normal", 1.0 - self.diffuse_prob - self.broad_prob, mu, sd)]
            if self.diffuse_prob > 0:
                states.append(("diffuse", self.diffuse_prob, mu + self.diffuse_shift, float(np.hypot(sd, self.diffuse_sd))))
            if self.broad_prob > 0:
                states.append(("broad", self.broad_prob, mu, float(max(sd, self.broad_sd))))
            for state, p_state, mu_b, sd_b in states:
                self._b_prior.append((mu_b, sd_b if self.hierarchical else 1e-4))
                self.hyps.append(
                    _Hypothesis(
                        organ=o,
                        state=state,
                        log_prior=float(np.log(prior.organ_probs[o]) + np.log(p_state)),
                        mu_b=mu_b,
                        sd_b=sd_b if self.hierarchical else 1e-4,
                        S=S,
                        var_g0=var_g0,
                    )
                )
        self.observed: list[int] = []
        return self._map()

    def update(self, obs: LocalStiffnessObs) -> StiffnessMap:
        r = obs.sd_logE**2 + self.model_noise**2
        for hyp in self.hyps:
            hyp.update(self.H, obs.vertex_id, obs.logE_hat, r)
        self.observed.append(int(obs.vertex_id))
        return self._map()

    # ------------------------------------------------------------ 가설 섞기

    def _weights(self) -> np.ndarray:
        """가설별 사후 확률(합 1)."""
        logw = np.array([h.log_prior + h.log_evidence for h in self.hyps])
        w = np.exp(logw - logw.max())
        return w / w.sum()

    @property
    def organ_posterior(self) -> dict[str, float]:
        """장기별 사후 확률(배경 상태는 합산). 규약의 StiffnessMap에는 없어서 속성으로만 노출."""
        if self.single_hypothesis:  # 가설이 하나라 관측으로 장기 확률을 갱신하지 않는다
            return {o: float(self.prior.organ_probs[o]) for o in ORGANS}
        post = {o: 0.0 for o in ORGANS}
        for h, wi in zip(self.hyps, self._weights()):
            post[h.organ] += float(wi)
        return post

    @property
    def log_evidence(self) -> float:
        """지금까지의 관측이 이 모델(가설 혼합)에서 나올 로그 확률. 하이퍼파라미터 비교에 쓴다(mapping/fit_hyper.py)."""
        logw = np.array([h.log_prior + h.log_evidence for h in self.hyps])
        return float(logw.max() + np.log(np.exp(logw - logw.max()).sum()))

    @property
    def broad_probability(self) -> float:
        """사전이 안 맞는다는 가설의 사후 확률. 속성으로만 노출."""
        return float(sum(wi for h, wi in zip(self.hyps, self._weights()) if h.state == "broad"))

    @property
    def diffuse_probability(self) -> float:
        """미만성 질환(배경 전체 상승) 상태일 사후 확률. 속성으로만 노출."""
        return float(sum(wi for h, wi in zip(self.hyps, self._weights()) if h.state == "diffuse"))

    def _robust_background(self, w: np.ndarray, mean_f: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
        """혹으로 보이지 않는 관측만으로 다시 잰 가설별 배경 (평균 (H,), 분산 (H,)).

        칼만 필터의 b는 g의 평균이 0으로 묶여 있어서 혹(양의 편차만 있음)의 평균만큼 높게 나온다.
        여기서는 누른 꼭짓점의 지도 평균 중 "배경 + inlier_frac·log10 k" 아래인 것만 배경의 직접 관측으로 보고,
        가설의 배경 사전과 정밀도 가중 평균을 낸다. 가장 낮은 관측에서 시작해 포함 집합이 안 바뀔 때까지 반복한다.
        혹은 위로만 튀므로 낮은 쪽에서 시작하면 혹 관측이 섞이지 않는다.
        """
        mu0 = np.array([m for m, _ in self._b_prior])
        prec0 = 1.0 / np.array([s for _, s in self._b_prior]) ** 2
        vals = mean_f[np.unique(self.observed)]
        rho = self.background_obs_sd**2
        b = float(vals.min())
        inl = None
        for _ in range(20):
            new = vals < b + self.inlier_frac * k
            if inl is not None and (new == inl).all():
                break
            inl = new
            n = int(inl.sum())
            mean_h = (mu0 * prec0 + vals[inl].sum() / rho) / (prec0 + n / rho)
            b = float(w @ mean_h)
        n = int(inl.sum())
        mean_h = (mu0 * prec0 + vals[inl].sum() / rho) / (prec0 + n / rho)
        return mean_h, 1.0 / (prec0 + n / rho)

    def _map(self) -> StiffnessMap:
        w = self._weights()
        mean_f = sum(wi * h.mean_f for wi, h in zip(w, self.hyps))
        second = sum(wi * (h.var_f + h.mean_f**2) for wi, h in zip(w, self.hyps))
        sd_f = np.sqrt(np.maximum(second - mean_f**2, _VAR_FLOOR))

        material_threshold = np.log10(self.prior.abnormal_ratio)
        k = material_threshold * self.apparent_contrast_scale
        if self.background == "robust" and self.observed:
            mb, vb = self._robust_background(w, mean_f, material_threshold)
            # 가설별로 (배경에서 벗어난 정도)가 문턱을 넘을 확률. 국소 불확실성은 g의 분산을 그대로 쓴다.
            # 벗어난 정도 = g 평균 + c·(칼만 배경 − 다시 잰 배경). c는 그 꼭짓점이 관측으로 정해진 정도(0~1)다.
            # 누른 곳 근처(c≈1)에서는 f − 다시 잰 배경이 되고, 아무것도 모르는 곳(c≈0)에서는 0이 된다.
            # c 없이 전부 보정하면 배경이 사전과 많이 다른 환자에서 안 누른 곳이 통째로 이상으로 보인다.
            c = 1.0 - self.hyps[0].var_g / self._var_g0
            p = sum(wi * ndtr((h.mean_g + c * (h.theta[0] - bi) - k) / np.sqrt(h.var_g)) for wi, h, bi in zip(w, self.hyps, mb))
        else:
            p = sum(wi * ndtr((h.mean_g - k) / np.sqrt(h.var_g)) for wi, h in zip(w, self.hyps))
            mb = np.array([h.theta[0] for h in self.hyps])
            vb = np.array([h.P[0, 0] for h in self.hyps])
        b_mean = float(w @ mb)
        b_sd = float(np.sqrt(max(w @ (vb + mb**2) - b_mean**2, _VAR_FLOOR)))

        return StiffnessMap(
            mesh_id=self.mesh.mesh_id,
            mean_logE=mean_f,
            sd_logE=sd_f,
            p_abnormal=np.clip(p, 0.0, 1.0),
            background_logE=(b_mean, b_sd),
            n_obs=len(self.observed),
            observed_vertices=list(self.observed),
        )
