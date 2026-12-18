"""Статистики одного изображения. На вход поступают только его пиксели или байты JPEG."""
import math
from dataclasses import dataclass

import numpy as np

from jpeg_statistics import luminance_histogram

NAMES = {"chi2": "Хи-квадрат", "rs": "RS-анализ", "spa": "Анализ пар (SPA)",
         "hist": "Гистограмма пикселей (HCF)", "jpeg_ac": "Гистограмма AC яркости JPEG"}
YES = "Есть признаки вложения"
NO = "Признаки вложения не обнаружены"
SKIP = "Метод неприменим"


@dataclass
class Measure:
    key: str
    score: float | None = None
    estimate: float | None = None
    unit: str = ""
    reason: str = ""


def roots(a, b, c):
    if not a:
        return [-c/b] if b else []
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return []
    # Устойчивая формула для малого по модулю корня.
    q = -(b + math.copysign(math.sqrt(discriminant), b)) / 2
    return [q/a, c/q] if q else [0.0]


def rs_difference(groups, negative):
    changed = groups.copy()
    middle = groups[:, 1:3]
    changed[:, 1:3] = ((middle+1) ^ 1)-1 if negative else middle ^ 1
    change = np.abs(np.diff(changed, axis=1)).sum(axis=1) - np.abs(np.diff(groups, axis=1)).sum(axis=1)
    return int(np.sign(change).sum())


def payload(key, value, unit):
    if value is None or not math.isfinite(value) or value > 1:
        return Measure(key, reason="Уравнение не дало устойчивой оценки в допустимом диапазоне.")
    value = max(0., value)
    return Measure(key, value, value, unit)


def tiles(plane):
    # Ширина плитки кратна четырём: пары и группы не пересекают её границу.
    for y in range(0, plane.shape[0], 64):
        for x in range(0, plane.shape[1], 4096):
            yield plane[y:y+64, x:x+4096]


def spa(planes, unit):
    """SPA на непостоянных каналах. Непарный пиксель строки не учитывается."""
    x = z = w = pairs = 0
    for plane in planes:
        for strip in tiles(plane):
            paired = np.ascontiguousarray(strip[:, :strip.shape[1] // 2 * 2])
            left, right = paired[:, ::2], paired[:, 1::2]
            x += int(np.count_nonzero(((left < right) & ((right & 1) == 0)) |
                                      ((left > right) & ((right & 1) == 1))))
            z += int(np.count_nonzero(left == right))
            # Класс W — разные значения в одной паре уровней (2k, 2k+1).
            w += int(np.count_nonzero((left ^ right) == 1))
            pairs += left.size
    if pairs < 64:
        return Measure("spa", reason="Требуется минимум 64 горизонтальные пары.")
    solutions = roots((w + z) / 2, 2 * x - pairs, pairs - z - 2 * x)
    return payload("spa", min(solutions) if solutions else None, unit)


def spa_score(rgb):
    """Только численный показатель для RGB, без расчёта RS и гистограмм."""
    planes = (p for p in np.moveaxis(rgb, 2, 0) if p.max() != p.min())
    return spa(planes, "бит/компоненту").score


def spatial(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    unit = "бит/пиксель" if channels == 1 else "бит/компоненту"
    histograms = []
    d0 = d1 = dn0 = dn1 = 0
    groups_count = 0
    planes = []
    for channel, counts in enumerate(np.asarray(image.histogram()).reshape(channels, 256)):
        plane = arr[:, :, channel]
        if np.count_nonzero(counts) < 2:
            continue
        histograms.append(counts)
        planes.append(plane)
        for strip in tiles(plane):
            strip_width = strip.shape[1]
            g = strip[:, :strip_width//4*4].reshape(-1, 4).astype(np.int16)
            g1 = g ^ 1
            d0 += rs_difference(g, False)
            dn0 += rs_difference(g, True)
            d1 += rs_difference(g1, False)
            dn1 += rs_difference(g1, True)
            groups_count += len(g)
    if not histograms:
        return [Measure(k, reason="Все каналы постоянны.") for k in ("chi2","rs","spa","hist")]

    chi, degrees, centres = 0., 0, []
    for hist in histograms:
        even, odd = hist[::2], hist[1::2]
        expected = (even + odd) / 2
        valid = expected >= 5
        if valid.sum() >= 2:
            chi += float(np.sum((even[valid] - expected[valid])**2 / expected[valid]))
            degrees += int(valid.sum()) - 1
        spectrum = np.abs(np.fft.rfft(hist))[1:]  # положительные частоты, без постоянной компоненты
        if spectrum.sum() > 0:
            centres.append(float(np.dot(np.arange(1, 129), spectrum) / spectrum.sum()) / 128)
    chi_result = (Measure("chi2", 1/(1 + chi/degrees)) if degrees
                  else Measure("chi2", reason="Меньше двух пар уровней с ожидаемой частотой от пяти."))
    hcf = (Measure("hist", 1-float(np.mean(centres))) if centres and width*height >= 256
           else Measure("hist", reason="Недостаточно пикселей или спектр гистограммы вырожден."))
    rs_roots = roots(2*(d1+d0), dn0-dn1-d1-3*d0, d0-dn0)
    rs_x = min(rs_roots, key=abs) if rs_roots and groups_count >= 64 else None
    rs = payload("rs", rs_x/(rs_x-0.5) if rs_x is not None and abs(rs_x-0.5)>1e-12 else None, unit)
    if groups_count < 64:
        rs.reason = "Требуется минимум 64 горизонтальные группы из четырёх пикселей."
    return [chi_result, rs, spa(planes, unit), hcf]


def measures(image, stream):
    if image.format != "JPEG":
        return spatial(image)
    stream.seek(0)
    try:
        counts = np.asarray(luminance_histogram(stream.read()), dtype=float)
    except (ValueError, IndexError, KeyError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "Не удалось прочитать таблицы коэффициентов JPEG."
        return [Measure("jpeg_ac", reason=reason)]
    # Сравниваем частоту нечётного модуля с геометрическим средним соседних чётных
    # в одной и той же AC-позиции. Затем суммируем отклонения пригодных троек.
    left, odd, right = counts[1:, 2:15:2], counts[1:, 3:16:2], counts[1:, 4:17:2]
    valid = (left >= 3) & (right >= 3)
    if not np.any(valid):
        return [Measure("jpeg_ac", reason="Нет троек частот AC с достаточным числом наблюдений.")]
    predicted = np.sqrt(left[valid]*right[valid])
    mass = odd[valid].sum()+predicted.sum()
    return [Measure("jpeg_ac", float((odd[valid].sum()-predicted.sum()) / mass))]


def verdict(measure, thresholds):
    if measure.score is None:
        return SKIP
    return YES if measure.score >= thresholds[measure.key] else NO
