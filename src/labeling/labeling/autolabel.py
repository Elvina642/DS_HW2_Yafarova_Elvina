"""
Предразметка: модель ставит рамки, человек их проверяет в label_tool.py. Обычно это в разы быстрее,
чем рисовать каждую рамку с нуля.

Две модели на выбор:
  1. YOLO-World (по умолчанию): детектор с открытым словарём, классы задаются текстом, обучение не нужно.
     python autolabel.py --src raw --out pool --names zebra,elephant --prompts "zebra,elephant"
  2. Свой детектор после первого обучения (best.pt). Разметили 200 снимков руками, обучили,
     предразметили остальные, поправили, обучили снова.
     python autolabel.py --src raw --out pool --names zebra,elephant --model runs/detect/train/weights/best.pt

Метки пишутся в pool/labels/<имя>.txt, снимки не копируются: в датасет снимок попадёт, только когда
вы откроете его в label_tool.py, проверите и нажмёте Enter. Уже существующие метки не перезаписываются
(--overwrite меняет это). Список снимков по возрастанию уверенности лежит в pool/autolabel_review.csv:
проверяйте сверху, там больше ошибок.

Тестовую часть размечайте руками целиком: если тест размечен той же моделью, mAP измеряет согласие
с предразметкой, а не качество.

Зависимости: pip install ultralytics (YOLO-World при первом запуске сам доставит пакет CLIP)
"""
import argparse
import csv
from pathlib import Path

from yolo_utils import find_images, out_name, write_labels, xyxy_to_yolo


def main():
    ap = argparse.ArgumentParser(description="Предразметка рамок YOLO")
    ap.add_argument("--src", type=Path, required=True, help="папка со снимками, как для label_tool.py")
    ap.add_argument("--out", type=Path, required=True, help="пул разметки (тот же --out, что у label_tool.py)")
    ap.add_argument("--names", required=True, help="классы датасета через запятую, в порядке id")
    ap.add_argument("--prompts", default=None, help="текст для YOLO-World по классам (по умолчанию = names)")
    ap.add_argument("--model", default="yolov8s-worldv2.pt", help="yolov8s-worldv2.pt / yolov8x-worldv2.pt или свой best.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="0 для GPU, cpu для процессора")
    ap.add_argument("--overwrite", action="store_true", help="перезаписывать существующие метки")
    args = ap.parse_args()

    from ultralytics import YOLO

    names = [n.strip() for n in args.names.split(",")]
    model = YOLO(args.model)
    if "world" in Path(args.model).name.lower():
        prompts = [p.strip() for p in (args.prompts or args.names).split(",")]
        if len(prompts) != len(names):
            raise SystemExit("--prompts: столько же пунктов, сколько --names")
        model.set_classes(prompts)  # id класса = позиция в списке
        to_ours = {i: i for i in range(len(names))}
    else:  # свой детектор: сопоставляем классы по именам
        model_names = model.names
        to_ours = {k: names.index(v) for k, v in model_names.items() if v in names}
        missing = set(names) - set(model_names.values())
        if missing:
            print(f"!! модель не знает классы {sorted(missing)}, их рамки ставьте руками")

    images = find_images(args.src)
    rows_csv, written, skipped = [], 0, 0
    for path in images:
        name = out_name(args.src, path)
        lab = args.out / "labels" / f"{Path(name).stem}.txt"
        if lab.exists() and not args.overwrite:
            skipped += 1
            continue
        r = model.predict(str(path), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        H, W = r.orig_shape
        rows, confs = [], []
        for c, cf, (x1, y1, x2, y2) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            if int(c) in to_ours:
                rows.append((to_ours[int(c)], *xyxy_to_yolo(x1, y1, x2, y2, W, H)))
                confs.append(cf)
        write_labels(lab, rows)
        written += 1
        rows_csv.append({"file": name, "boxes": len(rows), "min_conf": round(min(confs), 3) if confs else "",
                         "classes": " ".join(names[r[0]] for r in rows)})
    rows_csv.sort(key=lambda r: (r["min_conf"] == "", r["min_conf"] if r["min_conf"] != "" else 1.0))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    with open(args.out / "autolabel_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "boxes", "min_conf", "classes"])
        w.writeheader()
        w.writerows(rows_csv)
    print(f"Предразмечено {written} снимков, пропущено с готовыми метками {skipped}. "
          f"Снимки без рамок ({sum(r['boxes'] == 0 for r in rows_csv)}) проверьте отдельно: "
          f"там пропуски или отрицательные примеры.\n"
          f"Дальше: python label_tool.py --src {args.src} --out {args.out} --names {args.names} --resume")


if __name__ == "__main__":
    main()
