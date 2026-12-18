"""Распознавание изменений квантованных AC яркости в последовательном JPEG."""
import hashlib
import hmac
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from jpeg_statistics import luminance_histogram

PATH = Path(__file__).resolve().parent / "JPEG" / "model.pt"
SHA256 = "16e37fe74b231c12adc05204d76d82d9359df31295c08d94b100fac179b4f464"
NAMES = ("Сеть JPEG · коэффициенты ДКП", "Гистограмма AC яркости JPEG",
         "Гибрид JPEG · сеть и статистика")
MIN_AC = 64


def descriptors(counts):
    """Вход N×63×15. Ось 1 — AC в порядке zigzag, ось 2 — модули от 2 до 16."""
    h = np.asarray(counts, dtype=np.float64)
    if h.ndim != 3 or h.shape[1:] != (63, 15) or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError("Некорректная гистограмма AC.")
    # Статистический метод прежнего профиля, без объединения частот.
    a, b, c = h[:, :, :-2:2], h[:, :, 1::2], h[:, :, 2::2]
    valid = (a >= 3) & (c >= 3)
    observed = (b * valid).sum(axis=(1, 2))
    expected = (np.sqrt(a * c) * valid).sum(axis=(1, 2))
    mass = observed + expected
    statistic = np.divide(observed - expected, mass, out=np.full_like(mass, np.nan), where=mass > 0)
    # Семь полос частот и их сумма. При неизменных объёмах соседних пар
    # остаток показывает нарушение плавного спада гистограммы.
    groups = np.add.reduceat(h, (0, 2, 5, 9, 14, 20, 35), axis=1)
    pooled = np.concatenate((groups, groups.sum(axis=1, keepdims=True)), axis=1)
    left, middle, right = pooled[:, :, :-2:2], pooled[:, :, 1::2], pooled[:, :, 2::2]
    residual = (middle - np.sqrt(left * right)) / np.sqrt(1 + middle + (left + right) / 2)
    density = np.log1p(left + middle + right)
    inputs = np.concatenate((residual, density), axis=1).astype(np.float32)
    return inputs, statistic, h.sum(axis=(1, 2)) >= MIN_AC


class Detector(nn.Module):
    """Две архитектуры получают одни и те же признаки 16 × 7."""

    def __init__(self, architecture):
        super().__init__()
        self.register_buffer("center", torch.zeros(16, 7))
        self.register_buffer("scale", torch.ones(16, 7))
        if architecture == "mlp":
            self.layers = nn.Sequential(
                nn.Flatten(), nn.Linear(112, 64), nn.ReLU(),
                nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 1))
        elif architecture == "cnn":
            self.layers = nn.Sequential(
                nn.Conv1d(16, 24, 3, padding=1), nn.ReLU(),
                nn.Conv1d(24, 12, 3, padding=1), nn.ReLU(),
                nn.Flatten(), nn.Linear(84, 24), nn.ReLU(), nn.Linear(24, 1))
        else:
            raise ValueError("Неизвестная архитектура JPEG.")

    def forward(self, inputs):
        scaled = ((inputs - self.center) / self.scale).clamp(-6, 6)
        return self.layers(scaled).flatten()


class Model(NamedTuple):
    """Три сети, пороги принятия решения и параметры объединения оценок."""

    networks: tuple
    thresholds: tuple
    weight: float
    center: float
    scale: float


def _decode(raw, checksum):
    """Десериализация после проверки байтов и валидация параметров."""
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), checksum):
        raise ValueError("Контрольная сумма модели JPEG не совпала.")
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1
            or obj.get("architecture") not in ("mlp", "cnn")
            or not isinstance(obj.get("states"), list) or len(obj["states"]) != 3):
        raise ValueError("Некорректная структура модели JPEG.")
    thresholds = obj.get("thresholds")
    weight, center, scale = obj.get("weight"), obj.get("center"), obj.get("scale")
    if (not isinstance(thresholds, tuple) or len(thresholds) != 3 or
            any(type(t) is not float or not math.isfinite(t) for t in (*thresholds, weight, center, scale))
            or not 0 < weight < 1 or scale <= 0 or abs(center) > 1 or
            not -1 <= thresholds[1] <= 1 or not 0 <= thresholds[0] <= 1 or not 0 <= thresholds[2] <= 1):
        raise ValueError("Неверные пороги или нормировка модели JPEG.")
    networks = []
    for state in obj["states"]:
        if not isinstance(state, dict):
            raise ValueError("Отсутствуют веса модели JPEG.")
        net = Detector(obj["architecture"])
        net.load_state_dict(state, strict=True)
        if (net.scale <= 0).any() or not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("Неверные параметры сети JPEG.")
        networks.append(net.eval())
    return Model(tuple(networks), thresholds, weight, center, scale)


def load():
    """Прочитать комплектную модель с проверкой обеих контрольных сумм."""
    raw = PATH.read_bytes()
    if PATH.with_suffix(".pt.sha256").read_text(encoding="ascii").split() != [SHA256, PATH.name]:
        raise ValueError("Неверная контрольная сумма модели JPEG.")
    return _decode(raw, SHA256)


def combine(network, statistic, weight, center, scale):
    """Взвешенная сумма оценок или только сеть при нехватке подходящих троек."""
    normalized = 1 / (1 + np.exp(-np.clip((statistic - center) / scale, -30, 30)))
    return np.where(np.isfinite(statistic), (1 - weight) * network + weight * normalized, network)


@torch.inference_mode()
def predict(model, image, data):
    """Оценка одного JPEG без повторного сжатия или масштабирования кадра."""
    if (image.format != "JPEG" or image.mode not in ("RGB", "L")
            or min(image.size) < 128 or max(image.size) > 1024):
        raise ValueError("Требуется полутоновый или цветной JPEG со сторонами 128–1 024 пикселя.")
    try:
        counts = np.asarray(luminance_histogram(data))[None, 1:, 2:]
    except (KeyError, IndexError) as exc:
        raise ValueError("Не удалось разобрать таблицы последовательного JPEG.") from exc
    inputs, stat, enough = descriptors(counts)
    if not enough[0]:
        return [(name, None, threshold, "Недостаточно AC яркости с модулем от 2 до 16.")
                for name, threshold in zip(NAMES, model.thresholds, strict=True)]
    x = torch.from_numpy(inputs)
    network = sum(float(net(x).sigmoid().item()) for net in model.networks) / len(model.networks)
    statistical = float(stat[0]) if np.isfinite(stat[0]) else None
    hybrid = float(combine(network, stat[0], model.weight, model.center, model.scale))
    if not math.isfinite(hybrid):
        raise ValueError("Не удалось вычислить оценку JPEG.")
    notes = ("Оценка по AC яркости. Обучение на серых кадрах 192 × 192 с качеством 75, 85 и 95.",
             "Тройки соседних модулей AC." if statistical is not None else "Нет подходящих троек AC.",
             "Сеть и гистограмма AC." if statistical is not None else "Статистика недоступна, учтена только сеть.")
    return list(zip(NAMES, (network, statistical, hybrid), model.thresholds, notes, strict=True))
