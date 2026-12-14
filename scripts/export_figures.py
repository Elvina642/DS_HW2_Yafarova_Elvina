"""Save report figures into reports/figures/ from notebook outputs + results.csv."""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
NB = ROOT / "notebooks" / "yolo_traffic_sign_detection.ipynb"
CSV = ROOT / "runs" / "y11n_seed0" / "results.csv"

YLAD = [
    ("y11n_scratch", "без весов COCO, для сравнения", 0.3062),
    ("y11n_seed0", "YOLO11n, веса COCO, 30 эпох, сид 0", 0.5382),
    ("y11n_seed1", "то же, сид 1", 0.5531),
    ("y11n_60ep", "60 эпох вместо 30", 0.5503),
    ("y11s", "YOLO11s", 0.5453),
    ("y26n", "YOLO26n", 0.5318),
    ("y11s_cos", "cos_lr=True", 0.5349),
    ("y11s_100ep", "100 эпох", 0.5494),
]
BASE0_MAP, NOISE, BEST = 0.5382, 0.0149, "y11n_seed0"


def save_notebook_pngs() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    names = {
        3: "00_dataset_preview.png",
        5: "01_train_curves_loss_map.png",
        12: "02_ladder_map.png",
        13: "03_data_fraction.png",
        17: "04_worst_errors.png",
    }
    for i, c in enumerate(nb["cells"]):
        if i not in names:
            continue
        for o in c.get("outputs", []):
            data = o.get("data") or {}
            if "image/png" not in data:
                continue
            raw = base64.b64decode(data["image/png"])
            path = OUT / names[i]
            path.write_bytes(raw)
            print("wrote", path.name, len(raw), "bytes")
            break


def save_loss_map_from_csv() -> None:
    with CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in list(r):
            r[k.strip()] = r.pop(k)
    ep = [float(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    pairs = [
        (axes[0, 0], "train/box_loss", "val/box_loss", "box_loss"),
        (axes[0, 1], "train/cls_loss", "val/cls_loss", "cls_loss"),
        (axes[1, 0], "train/dfl_loss", "val/dfl_loss", "dfl_loss"),
    ]
    for ax, tr, va, title in pairs:
        ax.plot(ep, [float(r[tr]) for r in rows], label="train")
        ax.plot(ep, [float(r[va]) for r in rows], label="val")
        ax.set(title=title, xlabel="эпоха")
        ax.legend()
    ax = axes[1, 1]
    ax.plot(ep, [float(r["metrics/mAP50(B)"]) for r in rows], label="mAP50")
    ax.plot(ep, [float(r["metrics/mAP50-95(B)"]) for r in rows], label="mAP50-95")
    ax.set(title="Метрики на val (y11n_seed0)", xlabel="эпоха", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    path = OUT / "01b_train_curves_box_cls_dfl_map.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path.name)


def save_ladder() -> None:
    steps = [x[0] for x in YLAD]
    vals = [x[2] for x in YLAD]
    whats = [x[1] for x in YLAD]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    colors = []
    for step, what in zip(steps, whats):
        if "сравнения" in what:
            colors.append("#9aa0a6")
        elif step == BEST:
            colors.append("#1a73e8")
        else:
            colors.append("#5f6368")
    ax.bar(steps, vals, color=colors)
    ax.axhspan(BASE0_MAP - NOISE, BASE0_MAP + NOISE, color="#f9ab00", alpha=0.2, label="база ± шум")
    ax.set(title=f"val mAP50-95, выбран {BEST}", ylim=(0.25, 0.6))
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = OUT / "02b_ladder_map.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path.name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    save_notebook_pngs()
    save_loss_map_from_csv()
    save_ladder()
    print("done ->", OUT)


if __name__ == "__main__":
    main()
