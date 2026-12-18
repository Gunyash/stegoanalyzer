"""Измерения на цветных изображениях без создания файлов со скрытыми данными."""
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

APP = Path(__file__).resolve().parents[1]
SEED = 65447
LIMIT = 5
SIDE = 2 * LIMIT + 1
CHANNELS = 8


def sources(folder):
    from Этап_5.select_rgb import read

    rows = read(folder / "источники.csv")
    composition = Counter((r["split"], r["group"]) for r in rows)
    if composition != {("train", "flowers"): 80, ("train", "dog"): 100,
                       ("val", "dog"): 50, ("test", "cat"): 80}:
        raise ValueError("Нарушен состав эксперимента")
    for field in ("id", "sha256"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError("Повтор исходника")
    by_category = {}
    for r in rows:
        if by_category.setdefault(r["category"], r["split"]) != r["split"]:
            raise ValueError("Категория попала в несколько частей")
        if not re.fullmatch(r"(?:P[0-9]{4}|F[0-9]{3})", r["id"]):
            raise ValueError("Неверный идентификатор фотографии")
    return rows


def variants(rgb, source):
    """Только псевдослучайные тестовые биты. Для пары способов позиции и биты общие."""
    yield "cover", 0, 0, 0, rgb
    flat = rgb.reshape(-1)
    for rate in (10, 25):
        key = hashlib.sha256(f"{SEED}:{source}:{rate}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key, "big"))
        length = flat.size * rate // 100
        selected = rng.choice(flat.size, size=length, replace=False)
        bits = rng.integers(2, size=length, dtype=np.uint8)
        changed = selected[(flat[selected] & 1) != bits]
        for method in ("lsb_replace", "lsb_match"):
            sample = flat.copy()
            if method == "lsb_replace":
                sample[changed] ^= 1
            else:
                original = flat[changed].astype(np.int16)
                move = rng.integers(2, size=changed.size, dtype=np.int16) * 2 - 1
                sample[changed] = original + np.where(original == 0, 1, np.where(original == 255, -1, move))
            if not np.array_equal(sample[selected] & 1, bits):
                raise ValueError("Нарушена разметка тестовых изменений")
            yield method, rate, length, len(changed), sample.reshape(rgb.shape)


def frequency(a, b):
    """Совместные частоты пар разностей. Граничные ячейки включают хвосты."""
    index = (np.clip(a, -LIMIT, LIMIT) + LIMIT) * SIDE + np.clip(b, -LIMIT, LIMIT) + LIMIT
    count = np.bincount(index.ravel(), minlength=SIDE * SIDE).reshape(SIDE, SIDE)
    return np.log1p(1e5 * count / index.size)


def features(rgb):
    """Восемь полей частот 11×11 обоих направлений по всему кадру."""
    r, g, b = np.moveaxis(rgb, 2, 0).astype(np.int16)
    u, v = r - g, b - g
    planes = []
    for axis in (0, 1):
        du, dv = np.diff(u, axis=axis), np.diff(v, axis=axis)
        if axis == 0:
            du, dv = du.T, dv.T
        for offset in (0, 1):
            planes.append(frequency(du[:, offset::2], dv[:, offset::2]))
        dg = np.diff(g, axis=axis)
        if axis == 0:
            dg = dg.T
        planes.append(frequency(dg[:, :-1], dg[:, 1:]))
        planes.append(frequency(np.diff(du, axis=1), np.diff(dv, axis=1)))
    return np.stack(planes).astype(np.float32)


def measure(folder, record, resize=False):
    """Общие для всех детекторов контроль и изменённые массивы RGB."""
    from io import BytesIO
    from steg_statistics import spatial
    sid = record["id"]
    data = (folder / (sid + ".jpg")).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Контрольная сумма {sid} изменилась")
    with Image.open(BytesIO(data), formats=("JPEG",)) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    if (w, h) != (int(record["width"]), int(record["height"])) or min(h, w) < 128:
        raise ValueError("Проверьте размеры оригинала")
    if resize:
        # Стресс-тест применяется только к исходнику тестовой пары до создания копий.
        if record["split"] != "test":
            raise ValueError("Режим изменения размера предназначен только для проверки")
        w, h = w * 4 // 5, h * 4 // 5
        if min(w, h) < 128:
            raise ValueError("Размер вне диапазона эксперимента")
        rgb = np.array(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS))
    rows, maps, patches = [], [], []
    for method, rate, length, changes, sample in variants(rgb, sid):
        # Единица наблюдения — массив пикселей, идентичный результату кодирования
        # и декодирования RGB PNG без потерь. Повторного сжатия в JPEG нет.
        img = Image.fromarray(sample)
        rs = None
        if record["split"] != "train":
            rs = next(m.score for m in spatial(img) if m.key == "rs")
            x, y = (w - 128) // 2, (h - 128) // 2
            patches.append(np.array(img.crop((x, y, x + 128, y + 128)).convert("L"))[None])
        maps.append(features(sample))
        rows.append(dict(source=sid, category=record["category"], split=record["split"],
                         width=w, height=h, method=method, rate=rate, bits=length, changed=changes,
                         rgb_sha256=hashlib.sha256(sample.tobytes()).hexdigest(), rs=rs))
    return rows, np.stack(maps), patches
