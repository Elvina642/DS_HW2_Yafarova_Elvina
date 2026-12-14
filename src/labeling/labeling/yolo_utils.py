"""Общие функции скриптов разметки: поиск картинок, имена файлов с источником, чтение и запись меток YOLO."""
import hashlib
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np


def win_long(path):
    """Префикс \\\\?\\ на Windows, иначе np.fromfile/open не открывают пути длиннее ~260 символов.

    Путь должен быть каноническим, без '..': иначе Windows отвечает Invalid argument.
    """
    p = os.path.abspath(os.path.normpath(str(path)))
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def path_exists(path):
    try:
        return os.path.exists(win_long(path))
    except OSError:
        return False


def ensure_dir(path):
    os.makedirs(win_long(path), exist_ok=True)


def copy_file(src, dst):
    """Копирование с длинными путями Windows; shutil.copy2 их часто рвёт."""
    dst = Path(dst)
    ensure_dir(dst.parent)
    with open(win_long(src), "rb") as s, open(win_long(dst), "wb") as d:
        shutil.copyfileobj(s, d)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SOURCE_SEP = "__"  # имя файла в датасете: <источник>__<исходное имя>.jpg


def find_images(root):
    """Все картинки в папке и подпапках, в стабильном порядке."""
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)


def out_name(src_root, path):
    """Имя файла в датасете. Подпапки становятся источником: raw/video1/f_001.jpg -> video1__f_001.jpg.

    По источнику prepare_dataset.py делит на train/val/test, поэтому кадры одного видео
    или снимки одной съёмки не попадут в разные части.
    """
    rel = Path(path).relative_to(src_root)
    if len(rel.parts) == 1:
        return rel.name
    return SOURCE_SEP.join(rel.parts[:-1]) + SOURCE_SEP + rel.name


def source_of(name):
    """Источник по имени файла: часть до последнего '__'; без '__' источник это сам файл."""
    stem = Path(name).stem
    return stem.rsplit(SOURCE_SEP, 1)[0] if SOURCE_SEP in stem else stem


def source_of_smart(name):
    """Мельче источники для ровного 70/15/15: видео Day/Night, корзины Algeria, ролики rain.

    Имена пула: <семейство>__[<split>__]<исходный_файл>.jpg
    """
    stem = Path(name).stem
    parts = stem.split(SOURCE_SEP)
    if len(parts) < 2:
        return stem
    family = parts[0].lower()
    leaf = parts[-1]

    if family == "day_night" or family.startswith("day_night"):
        m = re.match(
            r"(PXL_\d+|IMG_\d+|20240214_\d+|16938136-[a-f0-9-]+)",
            leaf,
            flags=re.I,
        )
        if m:
            return f"day_night__{m.group(1)}"
        m = re.match(r"(.+?)(?:_mp4|_MOV|_mov)", leaf)
        if m:
            return f"day_night__{m.group(1)[:48]}"
        return f"day_night__{leaf[:32]}"

    if family == "algeria" or family.startswith("algeria"):
        # Стабильные корзины: кадры Roboflow не подряд как поездка, но блок целиком в одну часть
        h = int(hashlib.md5(leaf.encode("utf-8")).hexdigest(), 16) % 12
        return f"algeria__b{h:02d}"

    if "rain" in family:
        m = re.search(r"(vid\d+)", leaf, flags=re.I)
        if m:
            return f"rain__{m.group(1).lower()}"
        h = int(hashlib.md5(leaf.encode("utf-8")).hexdigest(), 16) % 6
        return f"rain__b{h:02d}"

    if family.startswith("extras"):
        return SOURCE_SEP.join(parts[:2]) if len(parts) >= 2 else family

    return source_of(name)


def cv_imread(path):
    """cv2.imread не открывает пути с кириллицей на Windows, поэтому читаем байты сами."""
    arr = np.fromfile(win_long(path), dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def cv_imwrite(path, img, quality=95):
    path = Path(path)
    ensure_dir(path.parent)
    ext = path.suffix.lower() if path.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext != ".png" else [])
    if not ok:
        raise IOError(f"не удалось закодировать {path}")
    buf.tofile(win_long(path))


def read_labels(path):
    """Строки 'class cx cy w h' -> список (cls, cx, cy, w, h). Пустой или отсутствующий файл -> []."""
    if not path_exists(path):
        return []
    rows = []
    with open(win_long(path), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5:
                rows.append((int(float(parts[0])), *map(float, parts[1:5])))
    return rows


def write_labels(path, rows):
    path = Path(path)
    ensure_dir(path.parent)
    text = "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows)
    with open(win_long(path), "w", encoding="utf-8") as f:
        f.write(text)


def xyxy_to_yolo(x1, y1, x2, y2, W, H):
    """Пиксельная рамка -> нормированные cx, cy, w, h; рамка обрезается по границам снимка."""
    x1, x2 = sorted((min(max(x1, 0), W), min(max(x2, 0), W)))
    y1, y2 = sorted((min(max(y1, 0), H), min(max(y2, 0), H)))
    return (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H


def yolo_to_xyxy(cx, cy, w, h, W, H):
    return (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H


def read_names(path):
    """Имена классов из classes.txt (по строке на класс) или из data.yaml (секция names)."""
    path = Path(path)
    if not path.exists():
        return None
    if path.suffix == ".txt":
        return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    names, inside = {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            inside = True
            rest = line.split(":", 1)[1].strip()
            if rest.startswith("["):  # names: [a, b, c]
                return [n.strip().strip("'\"") for n in rest.strip("[]").split(",") if n.strip()]
            continue
        if inside:
            if not line.startswith((" ", "\t")) or ":" not in line:
                break
            k, v = line.split(":", 1)
            names[int(k.strip())] = v.strip().strip("'\"")
    return [names[i] for i in sorted(names)] if names else None


def dhash(img, size=8):
    """64-битный разностный хеш: почти одинаковые снимки дают хеши с малым расстоянием Хэмминга."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)
