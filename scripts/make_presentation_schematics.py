"""최종 발표용 도식(흑백 블록 도식, 중간 발표 Overview와 같은 스타일)을 만든다.

실행: python scripts/make_presentation_schematics.py [--out docs/figs/pipeline] [--run results/pipeline]
만드는 것(<out>/)
  schematic_overview.png        전체 파이프라인: 장면 → 영상 → Perception → (Exploration → Contact physics → Stiffness mapping 반복) → 판정 → 평가
  schematic_interfaces.png      파트 사이에 오가는 자료(무엇을 주고받는가)
  schematic_midterm_vs_final.png 중간 발표 때와 달라진 것(대역이던 부분이 실제 구현으로 바뀐 곳)
  schematic_perception.png      Perception 단계: 렌더 → 검출 → 분할 → 메시로 옮기기 → 접촉 영역·장기 사전 (실제 영상 포함, 인지 결과가 있을 때)
  schematic_exploration.png     40회 예산의 시간표: 누를 곳 고르기와 이상 판정이 접촉 횟수에 따라 어떻게 바뀌는가
  schematic_sensing_depth.png   0.5 mm 압입이 느끼는 깊이: 접촉 반지름 도식 + AMOS 간 FEM 측정값
  results_paper.png             네 지표 곡선(흑백, --run의 metrics.csv가 있을 때)
도식의 숫자는 실험 기록과 설정 파일에서 온 것이다. 글자는 영어다.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "axes.linewidth": 0.8, "savefig.dpi": 220, "figure.dpi": 110,
})
K = "black"


def canvas(width, height, xmax=100.0):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax * height / width)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), *, dashed=False, fill="white", title_size=10.5, size=9, lw=0.9):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=K, lw=lw, ls=(0, (4, 3)) if dashed else "-", zorder=2))
    n = len(lines)
    step = 2.35 * size / 9
    top = y + h / 2 + step * n / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - step * (i + 1), line, ha="center", va="center", fontsize=size, zorder=3)
    return (x, y, w, h)


def arrow(ax, p, q, *, dashed=False, label=None, label_offset=(0, 1.2), size=8.5, lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, color=K,
                                 ls=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=4))
    if label:
        ax.text((p[0] + q[0]) / 2 + label_offset[0], (p[1] + q[1]) / 2 + label_offset[1], label,
                ha="center", va="center", fontsize=size, zorder=5)


def line(ax, points, *, dashed=False, lw=0.9):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=K, lw=lw, ls=(0, (4, 3)) if dashed else "-", zorder=4)


def legend(ax, x, y, entries, size=8.5):
    for i, (dashed, text) in enumerate(entries):
        yy = y - 2.4 * i
        line(ax, [(x, yy), (x + 4, yy)], dashed=dashed)
        ax.text(x + 5.2, yy, text, va="center", fontsize=size)


def overview(out):
    fig, ax = canvas(11.5, 7.0)
    # 위 줄: 장면 → 영상 → Perception → 두 출력
    box(ax, 6, 49.5, 13, 8, "Synthetic scene", [r"organ type, mesh $\mathcal{M}$", r"true $E^{*}(v)$, lesions"], dashed=True, size=8.3)
    box(ax, 21.5, 54.2, 13.5, 5, "Organ view", ["AMOS patient render"], size=8.3, title_size=10)
    box(ax, 21.5, 47.8, 13.5, 5, "Surface view", ["rendered patch"], size=8.3, title_size=10)
    box(ax, 37.5, 49.5, 17, 8, "Perception", ["SegFormer-B0 detection", "+ segmentation, full frame"], size=8.5)
    box(ax, 58, 54.2, 15.5, 5, "Organ prior", [r"$p(o)$ from organ view; $\mu_o,\ \sigma_o,\ k$"], size=8, title_size=10)
    box(ax, 58, 47.8, 15.5, 5, "Contact region", [r"$\mathcal{R}\subset\mathcal{M}$: visible, in mask"], size=8.3, title_size=10)
    arrow(ax, (19, 55), (21.5, 56.7))
    arrow(ax, (19, 52), (21.5, 50.3))
    arrow(ax, (35, 56.7), (37.5, 55))
    arrow(ax, (35, 50.3), (37.5, 52))
    arrow(ax, (54.5, 55), (58, 56.7))
    arrow(ax, (54.5, 52), (58, 50.3))
    legend(ax, 78.5, 58, [(False, "online data flow"), (True, "ground truth (simulator only)")], size=8)
    # 반복
    ax.add_patch(Rectangle((5.5, 17.5), 92.5, 22, fc="none", ec=K, lw=0.9, ls=(0, (4, 3)), zorder=1))
    ax.text(7, 19.3, r"repeat for $t = 1,\ \ldots,\ T$  (contact budget $T = 40$)", fontsize=8.5, style="italic")
    box(ax, 9, 24, 21, 10, "Exploration", [r"next vertex $v_t \in \mathcal{R}$", "fixed coverage, then", "uncertainty / boundary"])
    box(ax, 40, 24, 23, 10, "Contact physics", [r"FEM press $\rightarrow F(\delta)$", r"Hertz fit: $y_t=\log_{10}\hat{E}\pm\sigma_t$"])
    box(ax, 73, 24, 22, 10, "Stiffness mapping", [r"$f(v)=b+g(v)$, graph GP on $\mathcal{M}$", r"$\mu(v),\ \sigma(v),\ p_{\mathrm{abn}}(v)$"])
    arrow(ax, (30, 29), (40, 29), label=r"$v_t$, depth")
    arrow(ax, (63, 29), (73, 29), label=r"$y_t$")
    line(ax, [(81, 34), (81, 37), (22, 37)])
    arrow(ax, (22, 37), (22, 34))
    ax.text(51.5, 38.1, r"updated map $S_t$", ha="center", fontsize=8.5)
    # Perception의 두 출력이 반복으로 들어간다
    line(ax, [(65.75, 47.8), (65.75, 45.6), (13, 45.6)])
    arrow(ax, (13, 45.6), (13, 34))
    ax.text(40, 46.7, "where pressing is allowed", ha="center", fontsize=8.5)
    line(ax, [(73.5, 56.7), (76, 56.7), (76, 43.6), (89, 43.6)])
    arrow(ax, (89, 43.6), (89, 34))
    ax.text(90, 41.6, "prior", ha="left", fontsize=8.5)
    # 아래: 판정, 결과, 평가
    box(ax, 40, 6, 23, 8.5, "Detection head", ["selected force curves + map", r"$\rightarrow$ anomaly score, calibrated $\hat{E}(v)$"], size=8.5)
    box(ax, 73, 6, 22, 8.5, r"Stiffness map $S_T$", ["+ anomaly region"])
    arrow(ax, (51.5, 24), (51.5, 14.5), label=r"$F(\delta)$ curves", label_offset=(6.5, 0.6))
    arrow(ax, (84, 24), (84, 14.5), label=r"$S_T$", label_offset=(2.2, 0.6))
    arrow(ax, (63, 10.2), (73, 10.2))
    box(ax, 9, 6, 21, 8.5, "Evaluation", ["Dice, false alarm,", "map RMSE, clean-scene FP"], size=8.5)
    line(ax, [(84, 6), (84, 2.6), (19.5, 2.6)])
    arrow(ax, (19.5, 2.6), (19.5, 6))
    # 정답(시뮬레이터 전용)
    line(ax, [(6, 53.5), (3, 53.5), (3, 10.2)], dashed=True)
    arrow(ax, (3, 10.2), (9, 10.2), dashed=True)
    line(ax, [(15.5, 49.5), (15.5, 42), (46, 42)], dashed=True)
    arrow(ax, (46, 42), (46, 34), dashed=True)
    ax.text(31, 43, "tissue response", ha="center", fontsize=8, style="italic")
    fig.savefig(out / "schematic_overview.png")
    plt.close(fig)


def interfaces(out):
    fig, ax = canvas(11.5, 5.4)
    w, h = 16, 9
    xs = {"P": 2, "E": 29, "C": 56, "M": 83}
    y = 26.5
    box(ax, xs["P"], y, w, h, "Perception", ["image $\\to$ organ, mask", "mask $\\to$ mesh vertices"], size=8.5)
    box(ax, xs["E"], y, w, h, "Exploration", ["where to press next;", "what is abnormal"], size=8.5)
    box(ax, xs["C"], y, w, h, "Contact physics", ["FEM press;", "local stiffness estimate"], size=8.5)
    box(ax, xs["M"], y, w, h, "Stiffness mapping", ["map + uncertainty", "from sparse presses"], size=8.5)
    mid = y + h / 2
    arrow(ax, (xs["P"] + w, mid), (xs["E"], mid))
    ax.text((xs["P"] + w + xs["E"]) / 2, mid + 4.2, "allowed vertex", ha="center", fontsize=8.3)
    ax.text((xs["P"] + w + xs["E"]) / 2, mid + 1.9, r"IDs $\mathcal{R}$", ha="center", fontsize=8.3)
    arrow(ax, (xs["E"] + w, mid), (xs["C"], mid))
    ax.text((xs["E"] + w + xs["C"]) / 2, mid + 4.2, r"vertex $v_t$,", ha="center", fontsize=8.3)
    ax.text((xs["E"] + w + xs["C"]) / 2, mid + 1.9, "max depth, force", ha="center", fontsize=8.3)
    arrow(ax, (xs["C"] + w, mid), (xs["M"], mid))
    ax.text((xs["C"] + w + xs["M"]) / 2, mid + 4.2, r"$\log_{10}\hat{E}(v_t)$,", ha="center", fontsize=8.3)
    ax.text((xs["C"] + w + xs["M"]) / 2, mid + 1.9, r"its s.d. $\sigma_t$", ha="center", fontsize=8.3)
    # Perception → Mapping (위로 돌아서)
    line(ax, [(xs["P"] + w / 2, y + h), (xs["P"] + w / 2, y + h + 6.5), (xs["M"] + w / 2, y + h + 6.5)])
    arrow(ax, (xs["M"] + w / 2, y + h + 6.5), (xs["M"] + w / 2, y + h))
    ax.text(50, y + h + 7.8, r"organ probabilities $p(o)$ + literature stiffness table $\mu_o,\ \sigma_o$, abnormal ratio $k$",
            ha="center", fontsize=8.3)
    # Mapping → Exploration (아래로 돌아서)
    line(ax, [(xs["M"] + w / 2, y), (xs["M"] + w / 2, y - 7), (xs["E"] + w * 0.7, y - 7)])
    arrow(ax, (xs["E"] + w * 0.7, y - 7), (xs["E"] + w * 0.7, y))
    ax.text((xs["M"] + xs["E"] + w * 1.2) / 2, y - 5.6, r"map $S_t$: $\mu(v),\ \sigma(v),\ p_{\mathrm{abn}}(v)$, pressed vertices",
            ha="center", fontsize=8.3)
    # Contact → Exploration(판정): 힘 곡선
    line(ax, [(xs["C"] + w / 2, y), (xs["C"] + w / 2, y - 3.2), (xs["E"] + w * 0.3, y - 3.2)])
    arrow(ax, (xs["E"] + w * 0.3, y - 3.2), (xs["E"] + w * 0.3, y))
    ax.text((xs["C"] + xs["E"] + w * 0.8) / 2 + 2.5, y - 1.9, r"force curve $F(\delta)$", ha="center", fontsize=8.3)
    # 아래 표: 공통 규약
    rows = [("Shared mesh", r"all parts index the same surface vertices of $\mathcal{M}$ (225 vertices, 49 contact sites)"),
            ("Press command", r"vertex ID, max depth 0.5 mm, max force 1 N $\;\rightarrow\;$ 4-point force–indentation curve"),
            ("Local observation", r"$\log_{10}\hat{E}$ with s.d. (least-squares Hertz fit, $\sigma \geq 0.02$)"),
            ("Stiffness map", r"per-vertex mean, s.d. and abnormal probability; patient background $b$")]
    y0 = 12.5
    line(ax, [(4, y0 + 2), (96, y0 + 2)], lw=0.8)
    for i, (name, text) in enumerate(rows):
        yy = y0 - 3.1 * i
        ax.text(5, yy, name, fontsize=8.8, fontweight="bold", va="center")
        ax.text(26, yy, text, fontsize=8.8, va="center")
    line(ax, [(4, y0 - 3.1 * len(rows) + 1.2), (96, y0 - 3.1 * len(rows) + 1.2)], lw=0.8)
    fig.savefig(out / "schematic_interfaces.png")
    plt.close(fig)


def midterm_vs_final(out):
    fig, ax = canvas(11.5, 5.0)
    cols = [("Perception", 22), ("Exploration", 41), ("Contact physics", 60), ("Stiffness mapping", 79)]
    w, h = 16.5, 9.5
    for name, x in cols:
        ax.text(x + w / 2, 41.3, name, ha="center", fontsize=10.5, fontweight="bold")
    gray = "#e3e3e3"
    rows = [
        ("Midterm", 28.5, [
            (["organ label drawn from a", "confusion matrix (stand-in)"], gray),
            (["rule-based router +", "logistic head on map features"], "white"),
            (["analytic surrogate tissue", "(stand-in), 4 mm press"], gray),
            (["hierarchical graph GP", "961-vertex patch"], "white")]),
        ("Final", 14.5, [
            (["SegFormer-B0 inference on", "rendered organ + surface images"], "white"),
            (["coverage prefix + router;", "head on FEM force curves"], "white"),
            (["finite-element solve at", "every press, 0.5 mm"], "white"),
            (["same model, one hypothesis; prior", "from image; 225 vertices, 49 sites"], "white")]),
    ]
    for label, y, cells in rows:
        ax.text(11, y + h / 2, label, ha="center", va="center", fontsize=11, fontweight="bold")
        for (name, x), (lines, fill) in zip(cols, cells):
            ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=K, lw=0.9, zorder=2))
            for i, text in enumerate(lines):
                ax.text(x + w / 2, y + h / 2 + 1.3 - 2.6 * i, text, ha="center", va="center", fontsize=8.6, zorder=3)
        for (_, x0), (_, x1) in zip(cols[:-1], cols[1:]):
            arrow(ax, (x0 + w, y + h / 2), (x1, y + h / 2))
    for _, x in cols:
        arrow(ax, (x + w / 2, 28.5), (x + w / 2, 24.2))
    ax.add_patch(Rectangle((4, 8.6), 3.2, 2.2, fc=gray, ec=K, lw=0.8))
    ax.text(8.3, 9.7, "stand-in for a part that was not yet connected", fontsize=8.8, va="center")
    ax.text(4, 5.4, "Midterm: 100 scenes, Dice 0.717 at 40 presses on the surrogate.    "
                    "Final: 99 new scenes, Dice 0.39 at 40 presses with real FEM and image inference.",
            fontsize=8.8, va="center")
    ax.text(4, 2.6, "The two numbers are not comparable: tissue model, press depth, mesh and lesion depth all differ.",
            fontsize=8.8, va="center", style="italic")
    fig.savefig(out / "schematic_midterm_vs_final.png", dpi=300)
    plt.close(fig)


def perception(out, perception_root, scene_id):
    fig, ax = canvas(11.5, 4.9)
    stages = [("Scene", ["organ type + surface", "camera $K,\\ T_{cw}$"], True),
              ("Two images", ["organ view (AMOS render)", "surface view (patch)"], False),
              ("Detector", ["SegFormer-B0, full frame", "organ boxes + evidence"], False),
              ("Segmenter", ["SegFormer-B0 on the box", "mask + organ probabilities"], False),
              ("Mask $\\to$ mesh", ["surface view: project vertices,", "keep visible ones in mask"], False)]
    w, h, gap = 15.6, 8, 3.3
    y = 31
    for i, (title, lines, dashed) in enumerate(stages):
        x = 3 + i * (w + gap)
        box(ax, x, y, w, h, title, lines, dashed=dashed, size=8.3, title_size=10)
        if i:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))
    x_last = 3 + 4 * (w + gap)
    x_seg = 3 + 3 * (w + gap)
    box(ax, x_seg, 11, w, 8, "Organ prior", [r"organ view: $p(o)$ + table", "(to Stiffness mapping)"], size=8.3, title_size=10)
    box(ax, x_last, 11, w, 8, "Contact region", [r"$\mathcal{R}$ = allowed $\cap$ 49 sites", "(to Exploration)"], size=8.3, title_size=10)
    arrow(ax, (x_seg + w / 2, y), (x_seg + w / 2, 19))
    arrow(ax, (x_last + w / 2, y), (x_last + w / 2, 19))
    root = Path(perception_root) / f"scene_{scene_id}" if perception_root else None
    if root is not None and (root / "rgb.png").is_file():
        from PIL import Image
        rgb = np.asarray(Image.open(root / "rgb.png").convert("RGB"))
        organ = json.loads((root / "organ_view.json").read_text()) if (root / "organ_view.json").is_file() else None
        mask = np.asarray(Image.open(root / "mask.png")) > 0
        record = json.loads((root / "prediction.json").read_text())
        with np.load(root / "region.npz") as region:
            xy, a_allowed, allowed = region["vertices"][:, :2] * 1000, region["a_allowed_vertices"], region["allowed_vertices"]
        size = 0.215
        panels = ((rgb, "surface view"), (None, "predicted mask"), (None, "vertices on the mesh"))
        if organ is not None:
            panels = ((np.asarray(Image.open(root / "organ_view.png").convert("RGB")), f"organ view: {organ['label']}"),) + panels
        for k, (image, caption) in enumerate(panels):
            inset = fig.add_axes([0.02 + k * 0.142, 0.03, size * 4.9 / 11.5 * 1.3, size * 1.3])
            kind = caption.split(":")[0]
            if kind in ("surface view", "organ view"):
                inset.imshow(image)
            elif kind == "predicted mask":
                inset.imshow(np.where(mask, 255, 0), cmap="gray", vmin=0, vmax=255)
            else:
                inset.scatter(*xy.T, s=1.5, color="#bdbdbd")
                inset.scatter(*xy[a_allowed].T, s=3, color="#7f7f7f")
                inset.scatter(*xy[allowed].T, s=9, color=K)
                inset.set_aspect("equal")
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_title(caption, fontsize=8.3, pad=2)
        organ_text = "" if organ is None else (f"organ view: predicted {organ['label']} ($p$ = {max(organ['probabilities']):.2f}), "
                                               f"true {organ['scene_organ']};  ")
        ax.text(3, 26.3, f"scene {scene_id}:  {organ_text}surface mask IoU {record['mask_iou_vs_render']:.2f},  "
                         f"{int(allowed.sum())} of 49 sites allowed", fontsize=8.6, va="center")
    ax.text(3, 23.4, "No ground-truth mask or region of interest is given to the models.", fontsize=8.6, va="center", style="italic")
    fig.savefig(out / "schematic_perception.png")
    plt.close(fig)


def exploration(out):
    fig, ax = canvas(11.5, 4.6)
    x0, x1 = 16, 96

    def xpos(t):
        return x0 + (x1 - x0) * t / 40

    ax.text(2, 31.5, "Where\nto press", fontsize=10.5, fontweight="bold", va="center", linespacing=1.4)
    ax.text(2, 19.5, "What is\nabnormal", fontsize=10.5, fontweight="bold", va="center", linespacing=1.4)
    # 축
    line(ax, [(x0, 8), (x1, 8)])
    for t in (0, 5, 10, 20, 30, 40):
        line(ax, [(xpos(t), 7.3), (xpos(t), 8.7)])
        ax.text(xpos(t), 5.3, str(t), ha="center", fontsize=9)
    ax.text((x0 + x1) / 2, 2.2, "number of presses $t$", ha="center", fontsize=9.5)

    def span(y, a, b, title, text, fill="white", h=7):
        ax.add_patch(Rectangle((xpos(a), y), xpos(b) - xpos(a), h, fc=fill, ec=K, lw=0.9, zorder=2))
        ax.text((xpos(a) + xpos(b)) / 2, y + h / 2 + 1.25, title, ha="center", va="center", fontsize=9, fontweight="bold", zorder=3)
        ax.text((xpos(a) + xpos(b)) / 2, y + h / 2 - 1.35, text, ha="center", va="center", fontsize=8.2, zorder=3)

    span(28, 0, 5, "fixed", "5 sites", fill="#e3e3e3")
    span(28, 5, 40, "state-based router", "picks one expert per press:  coverage  |  uncertainty  |  boundary (straddle)")
    span(16, 0, 5, "map", "only", fill="#e3e3e3")
    span(16, 5, 10, "early", "near contacts")
    span(16, 10, 30, "curve classifier", "features of the selected force curves + map")
    span(16, 30, 40, "+ residual", "correction")
    ax.text(x0, 12.4, "The policy sees only the graph-GP map. The detection head never changes which vertex is pressed next.",
            fontsize=8.6, style="italic")
    fig.savefig(out / "schematic_exploration.png")
    plt.close(fig)


def sensing_depth(out, sweep_path):
    fig = plt.figure(figsize=(11.5, 4.3))
    ax = fig.add_axes([0.03, 0.06, 0.44, 0.88])
    ax.set_xlim(-12, 12)
    ax.set_ylim(-11.5, 10.5)
    ax.set_aspect("equal")
    ax.axis("off")
    radius, depth = 5.0, 0.5
    a = np.sqrt(radius * depth)
    ax.add_patch(Rectangle((-11.5, -11), 23, 11, fc="#f2f2f2", ec="none"))
    ax.plot([-11.5, 11.5], [0, 0], color=K, lw=0.9)
    ax.add_patch(Circle((0, radius - depth), radius, fc="white", ec=K, lw=0.9, zorder=3))
    ax.text(0, radius - depth + 0.2, "probe\n$R$ = 5 mm", ha="center", va="center", fontsize=9, zorder=4)
    ax.annotate(r"contact radius $a=\sqrt{R\delta}\approx 1.6$ mm", xy=(a, 0), xytext=(5.4, 3.4), fontsize=9,
                arrowprops=dict(arrowstyle="-", lw=0.7, color=K))
    for scale, style in ((1, "-"), (2, (0, (4, 3))), (3, (0, (1, 3)))):
        ax.add_patch(Arc((0, 0), 2 * scale * a * 1.25, 2 * scale * a * 1.25, theta1=180, theta2=360, ec=K, lw=0.7, ls=style))
    ax.text(6.6, -3.6, "stress falls off\nwithin a few $a$", fontsize=8.5, ha="left", va="center")
    ax.add_patch(Circle((-5.2, -7.2), 2.6, fc="#bdbdbd", ec=K, lw=0.9))
    ax.text(-5.2, -7.2, "lesion", ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(-9.6, 0), xytext=(-9.6, -4.6), arrowprops=dict(arrowstyle="<->", lw=0.8, color=K))
    ax.text(-9.2, -2.3, "depth of\nlesion top", fontsize=8.5, va="center")
    ax.text(-11.8, 4.2, r"indentation $\delta$ = 0.5 mm", ha="left", fontsize=9)

    bx = fig.add_axes([0.56, 0.17, 0.41, 0.70])
    if sweep_path and Path(sweep_path).is_file():
        results = json.loads(Path(sweep_path).read_text())
        for radius_m, marker in ((0.006, "o"), (0.010, "s"), (0.014, "^")):
            tops = sorted({r["top"] for r in results if r["R"] == radius_m})
            peaks = [[r["rows"][0][1] for r in results if r["R"] == radius_m and r["top"] == t] for t in tops]
            bx.errorbar(np.array(tops) * 1e3, [np.mean(p) for p in peaks], yerr=[np.std(p) for p in peaks], color=K, lw=0.9,
                        marker=marker, ms=5, mfc="white", capsize=2.5, label=f"lesion radius {radius_m * 1e3:.0f} mm")
        far = [abs(x[1]) for r in results for x in r["rows"] if x[0] > 3 * r["R"]]
        bx.axhspan(0, np.quantile(far, 0.95), color="#d9d9d9", label="numerical noise (95%)")
    bx.set_xlabel("depth of lesion top below surface [mm]")
    bx.set_ylabel(r"apparent contrast above lesion [$\log_{10}$]")
    bx.set_title("Organ-mesh FEM (AMOS liver), lesion 5$\\times$ stiffer", fontsize=10)
    bx.legend(fontsize=8.5, frameon=False)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    fig.savefig(out / "schematic_sensing_depth.png")
    plt.close(fig)


def results_paper(out, run, full="rgb", without="no_a"):
    path = Path(run) / "metrics.csv"
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    budget = max(int(r["step"]) for r in rows)
    styles = [(full, "head", "-", 1.6, "full pipeline"),
              (without, "head", (0, (4, 3)), 1.1, "without perception (all 49 sites, flat prior)"),
              (full, "raw", (0, (1, 2)), 1.1, "full pipeline, graph-GP map only")]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9), layout="constrained")
    for prior, output, ls, lw, label in styles:
        curves = [[], [], [], []]
        for step in range(budget + 1):
            sel = [r for r in rows if r["prior"] == prior and r["output"] == output and int(r["step"]) == step]
            abnormal = [float(r["dice"]) for r in sel if int(r["n_gt_abnormal"]) > 0]
            clean = [float(r["clean_scene_false_positive"]) for r in sel if int(r["n_gt_abnormal"]) == 0]
            curves[0].append(np.mean(abnormal))
            curves[1].append(100 * np.mean([float(r["false_alarm_rate"]) for r in sel]))
            curves[2].append(np.mean([float(r["logE_rmse"]) for r in sel]))
            curves[3].append(100 * np.mean(clean))
        for ax, values in zip(axes, curves):
            ax.plot(range(budget + 1), values, color=K, ls=ls, lw=lw, label=label)
    titles = ("Dice (lesion scenes)", "False-alarm rate [%]", r"Map RMSE [$\log_{10}$ Pa]", "Clean-scene FP [%]")
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("number of presses")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[3].set_ylim(-0.5, 10)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[3].legend(handles, labels, fontsize=7.5, frameon=False, loc="upper center")
    fig.savefig(out / "results_paper.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/figs/pipeline")
    ap.add_argument("--run", default="results/pipeline")
    ap.add_argument("--perception-root", default="results/pipeline_perception")
    ap.add_argument("--scene", type=int, default=12052)
    ap.add_argument("--conditions", nargs=2, default=["rgb", "no_a"], help="결과 곡선의 조건 이름: 전체 연결, 비교 조건")
    ap.add_argument("--sweep", default=None, help="AMOS 간 FEM 깊이 실험의 원자료(JSON). 없으면 도식만 그린다")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overview(out)
    interfaces(out)
    midterm_vs_final(out)
    perception(out, args.perception_root, args.scene)
    exploration(out)
    sensing_depth(out, args.sweep)
    results_paper(out, args.run, *args.conditions)


if __name__ == "__main__":
    main()
