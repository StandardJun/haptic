"""팀이 올린 Hamlyn 프레임(assets/hamlyn_frames/hamlyn_<번호>/frame.png)에 고정된 SegFormer-B0를 돌려 장기 확률을 적는다.

실행(저장소 루트): python scripts/hamlyn_frame_organs.py
출력: experiments/hamlyn_final/frame_organs.json (영상마다 판정, 확률[liver, spleen, pancreas, other], 팀 마스크와의 IoU)
이 프레임들에는 장기 정답이 없다. 맞았는지는 알 수 없다.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.scene_rgb import ORGANS, load_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    model, info = load_model("auto")
    out = {"model": info, "organs": list(ORGANS), "frames": {}}
    for folder in sorted((ROOT / "assets" / "hamlyn_frames").glob("hamlyn_*")):
        rgb = Image.open(folder / "frame.png").convert("RGB")
        team_mask = np.asarray(Image.open(folder / "mask.png")) > 0
        predictions = model.predict(rgb)
        record = {"frame": f"assets/hamlyn_frames/{folder.name}/frame.png", "proposals": len(predictions)}
        if predictions and predictions[0]["mask"].any():
            first = predictions[0]
            mask = np.asarray(first["mask"], dtype=bool)
            record.update(status="ok", label=first["label"], score=float(first["score"]),
                          probabilities=[float(p) for p in first["probabilities"]],
                          iou_vs_team_mask=float((mask & team_mask).sum() / max((mask | team_mask).sum(), 1)))
        else:
            record.update(status="no_detection", label=None, probabilities=None)
        out["frames"][folder.name.split("_")[1]] = record
        print(folder.name, record.get("label"), record.get("probabilities"))
    path = ROOT / "experiments" / "hamlyn_final" / "frame_organs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
