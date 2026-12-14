"""
Кадры из видео для разметки: один кадр раз в --every секунд, почти одинаковые соседние кадры пропускаются.

Использование:
  python extract_frames.py --video drives/ --out raw --every 1.0

Каждое видео пишется в свою подпапку raw/<имя видео>/t0012.0.jpg. label_tool.py превратит это
в имя <имя видео>__t0012.0.jpg, и prepare_dataset.py положит все кадры одного видео в одну часть
(train, val или test). Соседние кадры почти одинаковы, и если раскидать их по частям, mAP на тесте
окажется завышен.

Зависимости: pip install opencv-python numpy
"""
import argparse
from pathlib import Path

import cv2

from yolo_utils import cv_imwrite, dhash

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def frames(video, every, max_frames, min_change, max_side):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"!! не открылось: {video}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    idx, kept, last = 0, 0, None
    while max_frames is None or kept < max_frames:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            h = dhash(img)
            if last is None or bin(h ^ last).count("1") >= min_change:
                s = max_side / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
                yield idx / fps, img
                kept += 1
                last = h
        idx += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser(description="Кадры из видео для разметки")
    ap.add_argument("--video", type=Path, required=True, help="файл или папка с видео")
    ap.add_argument("--out", type=Path, required=True, help="папка для кадров, по подпапке на видео")
    ap.add_argument("--every", type=float, default=1.0, help="шаг в секундах (0,5–1 с для регистратора)")
    ap.add_argument("--max", type=int, default=None, help="не больше стольких кадров с одного видео")
    ap.add_argument("--min-change", type=int, default=4,
                    help="минимум отличающихся бит dHash от прошлого сохранённого кадра (0 сохраняет всё)")
    ap.add_argument("--max-side", type=int, default=1280, help="уменьшить кадр до этой длинной стороны")
    args = ap.parse_args()

    videos = [args.video] if args.video.is_file() else sorted(p for p in args.video.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"Не нашёл видео в {args.video}")
    total = 0
    for v in videos:
        n = 0
        for t, img in frames(v, args.every, args.max, args.min_change, args.max_side):
            cv_imwrite(args.out / v.stem / f"t{t:07.1f}.jpg", img)
            n += 1
        print(f"{v.name}: {n} кадров")
        total += n
    print(f"Всего {total} кадров в {args.out}. Дальше: python label_tool.py --src {args.out} --out pool --names ...")


if __name__ == "__main__":
    main()
