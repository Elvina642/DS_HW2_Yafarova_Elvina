"""
Из пула разметки готовый датасет YOLO: проверка меток, дубликаты, деление по источникам, data.yaml, статистика.

Использование:
  python prepare_dataset.py --pool pool --out my_dataset --zip

Что делает:
  1. Проверяет каждую строку меток: 5 чисел, класс из списка, координаты в [0, 1], рамка внутри снимка.
  2. Ищет почти одинаковые снимки (dHash). По умолчанию оставляет один из группы дубликатов;
     с --dups keep оставляет все, но кладёт их в одну часть.
  3. Делит на train/val/test (по умолчанию 0.7/0.15/0.15) по источникам: всё, что пришло из одного
     видео или одной съёмки (часть имени до '__'), попадает в одну часть.
  4. Копирует снимки в out/images/{train,val,test}, метки в out/labels/{...}, пишет data.yaml без
     абсолютных путей: Ultralytics ищет данные рядом с yaml, поэтому датасет работает и на Kaggle.
  5. Печатает статистику (снимки, рамки по классам, доля отрицательных, размеры рамок при imgsz 640)
     и рисует превью с рамками out/preview_<часть>.jpg. Превью стоит пролистать глазами.
  6. С --zip упаковывает out в out.zip для загрузки на Kaggle (Datasets > New Dataset).

Зависимости: pip install opencv-python numpy
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from yolo_utils import (IMG_EXTS, copy_file, cv_imread, cv_imwrite, dhash, path_exists,
                        read_labels, read_names, source_of, source_of_smart, win_long,
                        yolo_to_xyxy)

SPLITS = ("train", "val", "test")
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0),
          (255, 0, 0), (255, 0, 255), (128, 0, 255), (255, 128, 0), (200, 200, 200)]


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def collect(pool):
    """Пары (снимок, файл меток). Понимает и плоский пул, и папки train/val/test старого режима."""
    items, unlabeled = [], []
    for img in sorted((pool / "images").rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        rel = img.relative_to(pool / "images")
        lab = (pool / "labels" / rel).with_suffix(".txt")
        (items if path_exists(lab) else unlabeled).append((img, lab))
    return items, unlabeled


def check_labels(items, n_classes, tol=0.01):
    """Метки каждого снимка и список ошибок формата."""
    labels, errors = [], []
    for img, lab in items:
        rows = []
        with open(win_long(lab), encoding="utf-8") as f:
            lines = f.read().splitlines()
        for k, line in enumerate(lines, 1):
            if not line.strip():
                continue
            parts = line.split()
            where = f"{lab.name}:{k}"
            try:
                c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            except (ValueError, IndexError):
                errors.append(f"{where}: не 5 чисел: '{line}'")
                continue
            if len(parts) != 5:
                errors.append(f"{where}: {len(parts)} чисел вместо 5 (полигон сегментации?)")
            if not 0 <= c < n_classes:
                errors.append(f"{where}: класс {c}, а классов {n_classes}")
            if not (0 < w <= 1 + tol and 0 < h <= 1 + tol):
                errors.append(f"{where}: ширина/высота {w:.3f}/{h:.3f} вне (0, 1]")
            if cx - w / 2 < -tol or cy - h / 2 < -tol or cx + w / 2 > 1 + tol or cy + h / 2 > 1 + tol:
                errors.append(f"{where}: рамка выходит за снимок")
            rows.append((c, cx, cy, w, h))
        labels.append(rows)
    return labels, errors


def hamming_pairs(hashes, thresh, chunk=1024):
    """Пары снимков с расстоянием Хэмминга dHash не больше thresh (матрично, по кускам)."""
    bits = ((np.array(hashes, dtype=np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(np.float32)
    pairs = []
    for s in range(0, len(bits), chunk):
        b = bits[s:s + chunk]
        dist = b @ (1 - bits).T + (1 - b) @ bits.T  # число различающихся бит
        for i, j in zip(*np.nonzero(dist <= thresh)):
            if s + i < j:
                pairs.append((s + i, int(j)))
    return pairs


def assign(groups, sizes, ratios, seed):
    """Жадно: группы от больших к меньшим, каждая в часть с наибольшей недостачей до целевой доли."""
    order = list(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -sizes[g])
    total, have, plan = sum(sizes.values()), [0, 0, 0], {}
    for g in order:
        k = max(range(3), key=lambda i: (ratios[i] * total - have[i], -i))
        plan[g] = SPLITS[k]
        have[k] += sizes[g]
    return plan


def preview(out, split, names, n=12, seed=0, thumb=320):
    imgs = sorted((out / "images" / split).glob("*"))
    random.Random(seed).shuffle(imgs)
    tiles = []
    for p in imgs[:n]:
        im = cv_imread(p)
        H, W = im.shape[:2]
        lab = out / "labels" / split / f"{p.stem}.txt"
        for c, cx, cy, w, h in read_labels(lab):
            x1, y1, x2, y2 = map(int, yolo_to_xyxy(cx, cy, w, h, W, H))
            col = COLORS[int(c) % len(COLORS)]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, max(2, W // 200))
            cv2.putText(im, names[int(c)], (x1 + 4, y1 + 4 + W // 30), cv2.FONT_HERSHEY_SIMPLEX, W / 900, col, max(1, W // 400))
        s = thumb / W
        tiles.append(cv2.resize(im, (thumb, max(1, int(H * s)))))
    if not tiles:
        return None
    rows = []
    for i in range(0, len(tiles), 4):
        row = tiles[i:i + 4]
        h = max(t.shape[0] for t in row)
        row = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in row]
        row += [np.full((h, thumb + 4, 3), 255, np.uint8)] * (4 - len(row))
        rows.append(cv2.copyMakeBorder(np.hstack(row), 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    path = out / f"preview_{split}.jpg"
    cv_imwrite(path, np.vstack(rows), quality=85)
    return path


def main():
    ap = argparse.ArgumentParser(description="Пул разметки -> датасет YOLO")
    ap.add_argument("--pool", type=Path, required=True, help="папка с images/ и labels/ (выход label_tool.py)")
    ap.add_argument("--out", type=Path, required=True, help="куда собрать датасет")
    ap.add_argument("--names", default=None, help="классы через запятую; по умолчанию из pool/classes.txt")
    ap.add_argument("--split", default="0.7/0.15/0.15", help="доли train/val/test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dup-thresh", type=int, default=4, help="дубликаты: не больше стольких различных бит dHash из 64")
    ap.add_argument("--dups", choices=["drop", "keep"], default="drop", help="drop: оставить один снимок из группы")
    ap.add_argument("--group", choices=["source", "smart", "image"], default="source",
                    help="source: до последнего '__'; smart: видео/корзины (ровнее val/test); image: по снимкам")
    ap.add_argument("--zip", action="store_true", help="упаковать датасет в zip для Kaggle")
    ap.add_argument("--force", action="store_true", help="перезаписать непустую папку --out")
    args = ap.parse_args()

    names = [n.strip() for n in args.names.split(",")] if args.names else (
        read_names(args.pool / "classes.txt") or read_names(args.pool / "data.yaml"))
    if not names:
        raise SystemExit("Не знаю имён классов: передайте --names или положите pool/classes.txt")
    ratios = [float(x) for x in args.split.split("/")]
    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise SystemExit(f"{args.out} не пуста: укажите другую папку или --force")
        shutil.rmtree(win_long(args.out), ignore_errors=True)

    # 1. метки
    items, unlabeled = collect(args.pool)
    if unlabeled:
        print(f"!! {len(unlabeled)} снимков без файла меток пропущены (например {unlabeled[0][0].name}). "
              f"Отрицательный пример это снимок с пустым .txt: откройте его в label_tool.py и нажмите Enter без рамок")
    if not items:
        raise SystemExit("В пуле нет размеченных снимков")
    labels, errors = check_labels(items, len(names))
    if errors:
        print(f"Ошибки в метках ({len(errors)}):")
        print("\n".join("  " + e for e in errors[:30]))
        raise SystemExit("Исправьте метки (label_tool.py откроет их для правки) и запустите снова")

    # 2. дубликаты
    imgs = [cv_imread(p) for p, _ in items]
    bad = [items[i][0].name for i, im in enumerate(imgs) if im is None]
    if bad:
        raise SystemExit(f"Не открылись снимки: {bad[:5]}")
    sizes_px = [im.shape[:2] for im in imgs]
    pairs = hamming_pairs([dhash(im) for im in imgs], args.dup_thresh)
    dup = DSU(len(items))
    for i, j in pairs:
        dup.union(i, j)
    clusters = defaultdict(list)
    for i in range(len(items)):
        clusters[dup.find(i)].append(i)
    dup_groups = [c for c in clusters.values() if len(c) > 1]
    keep = sorted(c[0] for c in clusters.values()) if args.dups == "drop" else list(range(len(items)))
    print(f"Размечено снимков: {len(items)}. Групп дубликатов: {len(dup_groups)} "
          f"({sum(len(c) for c in dup_groups)} снимков), {'оставляем по одному' if args.dups == 'drop' else 'оставляем все в одной части'}")
    for c in dup_groups[:5]:
        print("   ", " = ".join(items[i][0].name for i in c[:4]))

    # 3. деление по источникам (дубликаты при --dups keep тоже держим вместе)
    if args.group == "smart":
        key_of = source_of_smart
    elif args.group == "source":
        key_of = source_of
    else:
        key_of = lambda n: n
    grp = DSU(len(items))
    first_of_source = {}
    for i in keep:
        key = key_of(items[i][0].name)
        if key in first_of_source:
            grp.union(i, first_of_source[key])
        else:
            first_of_source[key] = i
    print(f"Режим деления: {args.group}, уникальных источников: {len(first_of_source)}")
    if args.dups == "keep":
        for c in dup_groups:
            for i in c[1:]:
                grp.union(i, c[0])
    group_of = {i: grp.find(i) for i in keep}
    sizes = Counter(group_of.values())
    plan = assign(set(group_of.values()), sizes, ratios, args.seed)
    biggest = max(sizes.values())
    if biggest > 0.3 * len(keep):
        print(f"!! один источник даёт {biggest} снимков из {len(keep)}: доли частей будут далеки от целевых. "
              f"Наберите снимки из большего числа источников")

    # 4. копирование и data.yaml
    stats = {s: {"images": 0, "negatives": 0, "boxes": [0] * len(names), "sources": set()} for s in SPLITS}
    side640 = []
    for i in keep:
        img, lab = items[i]
        split = plan[group_of[i]]
        copy_file(img, args.out / "images" / split / img.name)
        copy_file(lab, args.out / "labels" / split / f"{img.stem}.txt")
        st = stats[split]
        st["images"] += 1
        st["sources"].add(key_of(img.name))
        st["negatives"] += not labels[i]
        H, W = sizes_px[i]
        s = 640 / max(H, W)
        for c, cx, cy, w, h in labels[i]:
            st["boxes"][c] += 1
            side640.append(np.sqrt(w * W * s * h * H * s))
    yaml = ["# path не указан: Ultralytics берёт папку, где лежит этот файл", "train: images/train",
            "val: images/val", "test: images/test", "", "names:"] + [f"  {k}: {n}" for k, n in enumerate(names)]
    (args.out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    # 5. статистика и превью
    print(f"\n{'часть':<6}{'снимков':>9}{'доля':>7}{'источн.':>9}{'отриц.':>8}  " + "  ".join(f"{n[:10]:>10}" for n in names))
    for s in SPLITS:
        st = stats[s]
        print(f"{s:<6}{st['images']:>9}{st['images'] / len(keep):>7.0%}{len(st['sources']):>9}{st['negatives']:>8}  "
              + "  ".join(f"{b:>10}" for b in st["boxes"]))
    for s in ("val", "test"):
        missing = [n for n, b in zip(names, stats[s]["boxes"]) if b == 0]
        if missing:
            print(f"!! в {s} нет рамок классов {missing}: метрика по ним не посчитается")
    neg = sum(st["negatives"] for st in stats.values()) / len(keep)
    print(f"\nОтрицательных примеров {neg:.0%} (в ТЗ 10–15%)")
    totals = [sum(st["boxes"][k] for st in stats.values()) for k in range(len(names))]
    if min(totals) and max(totals) / min(totals) > 3:
        print(f"!! классы разбалансированы: самый частый в {max(totals) / min(totals):.1f} раза чаще редкого (в ТЗ не больше 3)")
    if side640:
        a = np.array(side640)
        print(f"Сторона рамки при imgsz 640: медиана {np.median(a):.0f} px, 10% рамок меньше {np.percentile(a, 10):.0f} px; "
              f"мельче 16 px: {np.mean(a < 16):.0%}, мельче 32 px: {np.mean(a < 32):.0%}")
        if np.mean(a < 16) > 0.1:
            print("!! много рамок мельче 16 px: попробуйте imgsz 1024 или нарезку снимков на тайлы")
    for s in SPLITS:
        p = preview(args.out, s, names)
        if p:
            print(f"Превью {s}: {p}")
    report = {s: {**{k: v for k, v in st.items() if k != "sources"}, "sources": len(st["sources"])} for s, st in stats.items()}
    report.update({"names": names, "duplicates_groups": len(dup_groups), "dropped_duplicates": len(items) - len(keep),
                   "unlabeled_skipped": len(unlabeled)})
    (args.out / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    # 6. архив
    if args.zip:
        z = shutil.make_archive(str(args.out), "zip", root_dir=args.out)
        print(f"\nАрхив для Kaggle: {z}")
    print(f"\nГотово: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
