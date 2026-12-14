"""
Ручная разметка рамок в формате YOLO.

Использование:
  python label_tool.py --src raw --out pool --names buffalo,elephant,rhino,zebra

  --src     папка со снимками; подпапки считаются источниками (видео, съёмка, сайт):
            raw/video1/f_001.jpg сохранится как video1__f_001.jpg
  --out     куда сохранять: out/images/<имя>.jpg и out/labels/<имя>.txt (общий пул, без деления)
  --split   по умолчанию none: делит на train/val/test потом prepare_dataset.py по источникам
            и после удаления дубликатов. Старый режим со случайным делением: --split 0.8/0.1/0.1
  --resume  показывать только снимки, которых ещё нет в out/images

Если для снимка уже есть метки (предразметка autolabel.py или прошлый проход), они открываются
для правки, и при сохранении файл перезаписывается на том же месте.

Управление:
  0..9          активный класс
  ЛКМ, протянуть  новая рамка активного класса
  ПКМ           удалить рамку под курсором
  Enter         сохранить снимок и метки, дальше. Без рамок снимок сохранится как отрицательный пример
  Z / Backspace отменить последнюю рамку
  N             пропустить снимок (не сохранять)
  P             предыдущий снимок
  Q / Esc       выход

Зависимости: pip install opencv-python numpy
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from yolo_utils import (copy_file, cv_imread, find_images, out_name, path_exists, read_labels,
                        write_labels, xyxy_to_yolo, yolo_to_xyxy)

COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0),
          (255, 0, 0), (255, 0, 255), (128, 0, 255), (255, 128, 0), (200, 200, 200)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
SPLITS = ("train", "val", "test")


def parse_split(spec):
    if spec == "none":
        return None
    parts = [float(x) for x in spec.split("/")]
    if len(parts) != 3 or abs(sum(parts) - 1.0) > 1e-3:
        raise SystemExit(f"--split: none или три числа через '/', сумма 1.0 (было {spec})")
    return parts


def assign_splits(names, ratios, seed):
    shuf = list(names)
    random.Random(seed).shuffle(shuf)
    n_tr, n_va = round(len(shuf) * ratios[0]), round(len(shuf) * ratios[1])
    return {n: "train" if i < n_tr else "val" if i < n_tr + n_va else "test" for i, n in enumerate(shuf)}


def fit_to_screen(img, max_w=1400, max_h=860):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s < 1.0:
        return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s
    return img, 1.0


def existing(out_root, name):
    """Где уже лежат метки и снимок: в пуле (out/labels) или в одной из частей (out/labels/train ...)."""
    stem = Path(name).stem
    for sub in ("",) + SPLITS:
        lab = out_root / "labels" / sub / f"{stem}.txt"
        img = out_root / "images" / sub / name
        if path_exists(lab) or path_exists(img):
            return sub, lab, img
    return None, None, None


class Annotator:
    def __init__(self, names):
        self.names = names
        self.active = 0
        self.boxes = []  # (cls, x1, y1, x2, y2) в координатах окна
        self.start = self.cur = None
        self.dragging = False

    def label(self, c):
        return self.names[c] if self.names and c < len(self.names) else f"class_{c}"

    def on_mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.start, self.cur, self.dragging = (x, y), (x, y), True
        elif ev == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.cur = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            (x1, y1), (x2, y2) = self.start, (x, y)
            if abs(x2 - x1) > 3 and abs(y2 - y1) > 3:
                self.boxes.append((self.active, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            self.start = self.cur = None
        elif ev == cv2.EVENT_RBUTTONDOWN:
            inside = [i for i, (_, x1, y1, x2, y2) in enumerate(self.boxes) if x1 <= x <= x2 and y1 <= y <= y2]
            if inside:  # самая маленькая рамка под курсором: вложенные рамки тоже можно удалить
                i = min(inside, key=lambda i: (self.boxes[i][3] - self.boxes[i][1]) * (self.boxes[i][4] - self.boxes[i][2]))
                self.boxes.pop(i)


def render(disp, ann, status):
    canvas = disp.copy()
    for cls, x1, y1, x2, y2 in ann.boxes:
        col = COLORS[cls % len(COLORS)]
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(canvas, ann.label(cls), (int(x1), max(15, int(y1) - 6)), FONT, 0.5, col, 1, cv2.LINE_AA)
    if ann.dragging and ann.start and ann.cur:
        cv2.rectangle(canvas, ann.start, ann.cur, COLORS[ann.active % len(COLORS)], 1, cv2.LINE_AA)
    col = COLORS[ann.active % len(COLORS)]
    cv2.rectangle(canvas, (canvas.shape[1] - 28, 4), (canvas.shape[1] - 4, 28), col, -1)
    cv2.rectangle(canvas, (canvas.shape[1] - 28, 4), (canvas.shape[1] - 4, 28), (0, 0, 0), 1)
    strip = np.full((28, canvas.shape[1], 3), 40, dtype=np.uint8)
    cv2.putText(strip, status, (8, 19), FONT, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([canvas, strip])


def main():
    ap = argparse.ArgumentParser(description="Ручная разметка рамок YOLO")
    ap.add_argument("--src", type=Path, required=True, help="папка со снимками (рекурсивно)")
    ap.add_argument("--out", type=Path, required=True, help="папка пула или датасета")
    ap.add_argument("--names", default=None, help="имена классов через запятую")
    ap.add_argument("--split", default="none", help="none (по умолчанию) или 0.8/0.1/0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="пропускать уже сохранённые снимки")
    args = ap.parse_args()

    names = [n.strip() for n in args.names.split(",")] if args.names else None
    ratios = parse_split(args.split)
    images = [p.resolve() for p in find_images(args.src)]
    if not images:
        raise SystemExit(f"Не нашёл снимков в {args.src}")
    src_root = args.src.resolve()
    target = {p: out_name(src_root, p) for p in images}
    clash = len(set(target.values())) < len(target)
    if clash:
        raise SystemExit("Два снимка получают одно имя в датасете: переименуйте файлы или разнесите по подпапкам")
    plan = assign_splits(target.values(), ratios, args.seed) if ratios else None

    args.out.mkdir(parents=True, exist_ok=True)
    if names:
        (args.out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    if args.resume:  # сохранённый снимок лежит в out/images; одна предразметка без снимка не считается
        def done(p):
            img = existing(args.out, target[p])[2]
            return img is not None and path_exists(img)
        images = [p for p in images if not done(p)]
        print(f"Осталось {len(images)} снимков из {len(target)}")

    win = "label_tool"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    ann = Annotator(names)
    cv2.setMouseCallback(win, ann.on_mouse)
    saved = 0
    i = 0
    try:
        while 0 <= i < len(images):
            path = images[i]
            try:
                orig = cv_imread(path)
            except OSError as e:
                print(f"!! не открылся: {path} ({e})")
                i += 1
                continue
            if orig is None:
                print(f"!! не открылся: {path}")
                i += 1
                continue
            H, W = orig.shape[:2]
            disp, scale = fit_to_screen(orig)
            name = target[path]
            sub, lab_path, _ = existing(args.out, name)
            if sub is None:  # новый снимок: в пул или в часть из плана
                sub = plan[name] if plan else ""
                lab_path = args.out / "labels" / sub / f"{Path(name).stem}.txt"
            ann.boxes = [(c, *(v * scale for v in yolo_to_xyxy(cx, cy, w, h, W, H))) for c, cx, cy, w, h in read_labels(lab_path)]
            ann.start = ann.cur = None
            ann.dragging = False
            while True:
                where = sub or "пул"
                msg = (f"[{i + 1}/{len(images)}] {name}  {where}  класс {ann.active}: {ann.label(ann.active)}  "
                       f"рамок {len(ann.boxes)}  Enter сохранить  ПКМ удалить  Z отмена  N пропуск  P назад  Q выход")
                cv2.imshow(win, render(disp, ann, msg))
                k = cv2.waitKey(20) & 0xFFFF
                if k == 0xFFFF:
                    continue
                if ord("0") <= k <= ord("9"):
                    ann.active = k - ord("0")
                elif k in (13, 10):
                    try:
                        rows = [(c, *xyxy_to_yolo(x1 / scale, y1 / scale, x2 / scale, y2 / scale, W, H))
                                for c, x1, y1, x2, y2 in ann.boxes]
                        write_labels(lab_path, [r for r in rows if r[3] > 0 and r[4] > 0])
                        img_dst = args.out / "images" / sub / name
                        if not path_exists(img_dst):
                            copy_file(path, img_dst)
                    except OSError as e:
                        print(f"!! не сохранился {name}: {e}")
                        i += 1
                        break
                    saved += 1
                    i += 1
                    break
                elif k in (ord("z"), ord("Z"), 8):
                    if ann.boxes:
                        ann.boxes.pop()
                elif k in (ord("n"), ord("N")):
                    i += 1
                    break
                elif k in (ord("p"), ord("P")) and i > 0:
                    i -= 1
                    break
                elif k in (ord("q"), ord("Q"), 27):
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("\nВыход.")
    finally:
        cv2.destroyAllWindows()
        if plan:  # старый режим: сразу готовый датасет со своим data.yaml
            lines = ["train: images/train", "val: images/val", "test: images/test", "", "names:"]
            lines += [f"  {k}: {n}" for k, n in enumerate(names or [])]
            (args.out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Сохранено снимков за сессию: {saved}. Дальше: python prepare_dataset.py --pool {args.out} ...")


if __name__ == "__main__":
    main()
