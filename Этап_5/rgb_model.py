"""Экспериментальная свёрточная сеть для сравнения на цветных кадрах."""
import hashlib
import hmac
import io
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from Этап_5.rgb_data import CHANNELS, SIDE, features


class RGBDetector(nn.Module):
    """Свёртки в пространстве совместных частот. Стандартизация только по train."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, CHANNELS, SIDE, SIDE))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.body = nn.Sequential(
            nn.Conv2d(CHANNELS, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(12 * SIDE * SIDE, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, inputs):
        normalized = ((inputs - self.center) / self.scale).clamp(-6, 6)
        return self.body(normalized).flatten()


def load_rgb(path: Path):
    """Прочитать локальный результат обучения после проверки контрольной суммы."""
    raw = path.read_bytes()
    checksum = path.with_suffix(".pt.sha256").read_text(encoding="ascii").split()
    return _decode(raw, checksum[0] if checksum else "")


def _decode(raw, checksum):
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), checksum):
        raise ValueError("Контрольная сумма экспериментальной сети не совпала")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or type(state.get("version")) is not int
            or state["version"] != 1 or not isinstance(state.get("state"), dict)):
        raise ValueError("Неизвестный формат экспериментальной сети")
    thresholds = state.get("thresholds")
    if (not isinstance(thresholds, dict) or set(thresholds) != {"standard", "recalibrated", "rgb", "rs"}
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in thresholds.values())):
        raise ValueError("Некорректные пороги экспериментальной сети")
    net = RGBDetector()
    net.load_state_dict(state["state"])
    if any(not torch.isfinite(value).all() for value in net.state_dict().values()) or (net.scale <= 0).any():
        raise ValueError("Некорректные параметры экспериментальной сети")
    return net.eval(), thresholds


@torch.inference_mode()
def predict_rgb(net, image):
    """Оценка для одного декодированного изображения без сжатия с потерями."""
    if image.mode != "RGB" or min(image.size) < 128 or max(image.size) > 1024:
        raise ValueError("Экспериментальный режим изучен только на RGB со сторонами 128–1024")
    x = torch.from_numpy(features(np.asarray(image))).unsqueeze(0)
    value = net(x).sigmoid().item()
    if not math.isfinite(value):
        raise ValueError("Не удалось рассчитать оценку экспериментальной сети")
    return value
