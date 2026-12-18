"""Оценка цветного BMP/PNG. Обучение не требуется для загрузки модели."""
import hashlib
import hmac
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from steg_statistics import spa_score
from Этап_5.rgb_data import CHANNELS as ORIGINAL_CHANNELS, SIDE, features, frequency

PATH = Path(__file__).resolve().parent / "RGB" / "rgb6.pt"
SHA256 = "1ce6ae35609751f162914871d6c3196e74ed47d9459706977a6a3ee8562b7871"
NAMES = ("Нейросеть RGB · этап 6", "Анализ пар (SPA) · этап 6", "Гибрид RGB · этап 6")
EXTRAS = 3
CHANNELS = ORIGINAL_CHANNELS + 4
MAP_LENGTH = CHANNELS * SIDE * SIDE
ORIGINAL_LENGTH = ORIGINAL_CHANNELS * SIDE * SIDE


def _colour_grid():
    """Эталонная решётка (R−G, B−G) для округлённого преобразования YCbCr."""
    cb = np.arange(-128, 128, dtype=np.int32)[None, :]
    cr = cb.T
    red = (91881 * cr + 32768) >> 16
    blue = (116130 * cb + 32768) >> 16
    green = (-22554 * cb - 46802 * cr + 32768) >> 16
    outside = np.ones((1024, 1024), dtype=bool)
    outside[red - green, blue - green] = False
    outside.flags.writeable = False
    return outside


_OUTSIDE = _colour_grid()


def colour_features(rgb):
    r, g, b = np.moveaxis(rgb, 2, 0).astype(np.int16)
    valid = (r > 0) & (r < 255) & (g > 0) & (g < 255) & (b > 0) & (b < 255)
    n = np.count_nonzero(valid)
    ratio = np.count_nonzero(_OUTSIDE[r - g, b - g] & valid) / n if n else 0.0
    return np.array((math.log1p(1e5 * ratio), ratio, n / r.size), dtype=np.float32)


def descriptor(rgb):
    """Базовые 8 карт, парные остатки на окрестности 3 × 3 и три общих показателя."""
    r, g, b = np.moveaxis(rgb, 2, 0).astype(np.int16)
    u, v = r - g, b - g

    def residuals(c):
        center = c[1:-1, 1:-1]
        horizontal = c[1:-1, 2:] + c[1:-1, :-2] - 2 * center
        vertical = c[2:, 1:-1] + c[:-2, 1:-1] - 2 * center
        diagonal = c[2:, 2:] + c[:-2, :-2] + c[2:, :-2] + c[:-2, 2:] - 4 * center
        return horizontal, vertical, horizontal + vertical, diagonal

    hu, vu, lu, du = residuals(u)
    hv, vv, lv, dv = residuals(v)
    spatial = np.stack((frequency(hu, vu), frequency(hv, vv),
                        frequency(lu, lv), frequency(du, dv))).astype(np.float32)
    return np.concatenate((features(rgb).ravel(), spatial.ravel(), colour_features(rgb)))


class Detector(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        n = MAP_LENGTH + EXTRAS
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))
        if architecture == "cnn":
            self.body = nn.Sequential(
                nn.Conv2d(CHANNELS, 12, 3, padding=1), nn.ReLU(),
                nn.Conv2d(12, 8, 3, padding=1), nn.ReLU(), nn.Flatten(),
            )
            width = 8 * SIDE * SIDE
        elif architecture == "mlp":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(n - EXTRAS, 96), nn.ReLU())
            width = 96
        else:
            raise ValueError("Неизвестная архитектура RGB.")
        self.head = nn.Sequential(nn.Linear(width + EXTRAS, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, values):
        values = ((values - self.center) / self.scale).clamp(-6, 6)
        maps = values[:, :-EXTRAS].reshape(-1, CHANNELS, SIDE, SIDE)
        hidden = torch.cat((self.body(maps), values[:, -EXTRAS:]), dim=1)
        return self.head(hidden).flatten()


class Model(NamedTuple):
    networks: tuple[Detector, ...]
    thresholds: tuple[float, float, float]
    weight: float


def _decode(raw, checksum):
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), checksum):
        raise ValueError("Контрольная сумма сети RGB этапа 6 не совпала.")
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1
            or not isinstance(obj.get("states"), list) or len(obj["states"]) != 3
            or obj.get("architecture") not in ("cnn", "mlp")):
        raise ValueError("Некорректная структура весов RGB.")
    thresholds, weight = obj.get("thresholds"), obj.get("weight")
    if (not isinstance(thresholds, tuple) or len(thresholds) != 3 or
            any(type(t) is not float or not 0 <= t <= 1 for t in (*thresholds, weight))
            or not 0 < weight < 1):
        raise ValueError("Некорректные пороги или вес гибрида RGB.")
    nets = []
    for state in obj["states"]:
        if not isinstance(state, dict):
            raise ValueError("Нет весов сети RGB.")
        net = Detector(obj["architecture"])
        net.load_state_dict(state, strict=True)
        if (net.scale <= 0).any() or not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("Недопустимые параметры сети RGB.")
        nets.append(net.eval())
    return Model(tuple(nets), thresholds, weight)


def load():
    if PATH.with_suffix(".pt.sha256").read_text(encoding="ascii").split() != [SHA256, PATH.name]:
        raise ValueError("Изменена контрольная сумма RGB.")
    return _decode(PATH.read_bytes(), SHA256)


def combine(nn_score, spa, weight):
    return nn_score if spa is None else (1 - weight) * nn_score + weight * spa


@torch.inference_mode()
def predict(model, image, data):
    """Формат проверяется до вызова. Входной массив остаётся в исходном разрешении."""
    if (image.format not in ("BMP", "PNG") or image.mode != "RGB"
            or min(image.size) < 128 or max(image.size) > 1024):
        raise ValueError("Для анализа RGB требуется цветной BMP или PNG со сторонами 128–1 024 пикселя.")
    rgb = np.asarray(image)
    values = descriptor(rgb)
    x = torch.from_numpy(values[None])
    nn_score = sum(float(net(x).sigmoid().item()) for net in model.networks) / len(model.networks)
    spa = spa_score(rgb)
    hybrid = combine(nn_score, spa, model.weight)
    if not math.isfinite(hybrid):
        raise ValueError("Не удалось получить конечную оценку RGB.")
    reasons = (
        "Проверено на RGB после декодирования JPEG. Другая обработка может менять результат.",
        "Оценка по горизонтальным парам." if spa is not None else "Нет устойчивого решения уравнения SPA.",
        "Объединены оценки сети и SPA." if spa is not None else "SPA недоступен, использована только сеть.",
    )
    return list(zip(NAMES, (nn_score, spa, hybrid), model.thresholds, reasons, strict=True))
