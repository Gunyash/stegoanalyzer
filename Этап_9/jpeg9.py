"""Обученные модели JPEG с учётом активности блоков яркости."""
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
from Этап_6.jpeg6 import combine, descriptors
from .jpeg_features import features

PATH = Path(__file__).resolve().parent/"jpeg"/"model.pt"
SHA256 = "cb841cb7d2789f81aa7a6916ee3db020bce3186314ec52b7be8c27ca600ae3e0"
CHECKSUMS = {"full":SHA256, "no_context":"f16799cd3257c5f68188b46a16ac2c07780c09ea16e5b2495c5fccf16f75c1d4", "no_residual":"b3a5ea5add19e46cd47502f6f092b00ed8882795d4b60231f7734e242a865019"}
NAMES = ("Ансамбль JPEG · этап 9", "Гистограмма AC яркости JPEG",
         "Гибрид JPEG · активность и статистика")
ARCHS = ("cnn","mlp")


class Detector(nn.Module):
    """Абляции изменяют набор каналов и размер первого обучаемого слоя."""

    def __init__(self, architecture, variant):
        super().__init__()
        indices = {
            "full": list(range(64)),
            "no_context": list(range(8))+list(range(32,40)),
            "no_residual": list(range(32,64)),
        }[variant]
        self.register_buffer("columns", torch.tensor(indices), persistent=False)
        channels = len(indices)
        self.register_buffer("center", torch.zeros(channels,8))
        self.register_buffer("scale", torch.ones(channels,8))
        if architecture=="cnn":
            self.layers = nn.Sequential(
                nn.Conv1d(channels,24,3,padding=1), nn.ReLU(),
                nn.Conv1d(24,12,3,padding=1), nn.ReLU(), nn.Flatten(),
                nn.Linear(96,24), nn.ReLU(), nn.Linear(24,1))
        elif architecture=="mlp":
            self.layers = nn.Sequential(
                nn.Flatten(), nn.Linear(channels*8,48), nn.SiLU(),
                nn.Linear(48,16), nn.SiLU(), nn.Linear(16,1))
        else:
            raise ValueError("Неизвестная архитектура JPEG")

    def forward(self, x):
        selected = torch.index_select(x,1,self.columns)
        return self.layers(((selected-self.center)/self.scale).clamp(-6,6)).flatten()


class Model(NamedTuple):
    networks: tuple
    thresholds: tuple
    weight: float
    center: float
    scale: float


def _decode(raw, checksum):
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(),checksum):
        raise ValueError("Контрольная сумма модели JPEG этапа 9 не совпала.")
    obj = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if (not isinstance(obj,dict) or type(obj.get("version")) is not int or obj["version"]!=9
            or obj.get("architecture") not in ARCHS or obj.get("variant") not in tuple(CHECKSUMS)
            or not isinstance(obj.get("states"),list) or len(obj["states"])!=3):
        raise ValueError("Неверный формат модели JPEG этапа 9.")
    thresholds = obj.get("thresholds")
    weight,center,scale = (obj.get(k) for k in ("weight","center","scale"))
    if (not isinstance(thresholds,tuple) or len(thresholds)!=3
            or not all(type(t) is float and math.isfinite(t) for t in (*thresholds,weight,center,scale))
            or not 0<weight<1 or not -1<=center<=1 or scale<=0 or not -1<=thresholds[1]<=1
            or not 0<=thresholds[0]<=1 or not 0<=thresholds[2]<=1):
        raise ValueError("Ошибка порогов или нормировки JPEG этапа 9.")
    networks = []
    for state in obj["states"]:
        if not isinstance(state,dict):
            raise ValueError("Нет весов сети JPEG этапа 9.")
        net = Detector(obj["architecture"],obj["variant"])
        net.load_state_dict(state,strict=True)
        if (net.scale<=0).any() or not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("Некорректные параметры JPEG этапа 9.")
        networks.append(net.eval())
    return Model(tuple(networks),thresholds,weight,center,scale)


def load_variant(variant):
    if variant not in CHECKSUMS:
        raise ValueError("Неизвестный вариант детектора JPEG")
    path = PATH if variant=="full" else PATH.with_name(variant+".pt")
    checksum = CHECKSUMS[variant]
    if path.with_suffix(".pt.sha256").read_text(encoding="ascii").split()!=[checksum,path.name]:
        raise ValueError("Неверная контрольная сумма модели JPEG этапа 9.")
    return _decode(path.read_bytes(),checksum)


def load():
    return load_variant("full")


@torch.inference_mode()
def predict_many(models,image,data):
    """Один раз разобрать JPEG для всех вариантов, включая переобученные абляции."""
    if (image.format!="JPEG" or image.mode not in ("RGB","L")
            or min(image.size)<128 or max(image.size)>1024):
        raise ValueError("Нужен цветной или серый последовательный JPEG со сторонами 128–1 024 пикселя.")
    blocks = []
    try:
        h = np.asarray(luminance_histogram(data,blocks=blocks))[None,1:,2:]
    except (KeyError,IndexError) as exc:
        raise ValueError("Не удалось прочитать таблицы JPEG.") from exc
    _,stat,enough = descriptors(h)
    if not enough[0]:
        return [[(name,None,cut,"Недостаточно AC яркости с модулем от 2 до 16.")
                 for name,cut in zip(NAMES,model.thresholds,strict=True)] for model in models]
    tensor = torch.from_numpy(features(np.asarray(blocks,dtype=np.int16)))
    statistic = float(stat[0]) if np.isfinite(stat[0]) else None
    results = []
    for model in models:
        network = sum(float(net(tensor).sigmoid().item()) for net in model.networks)/len(model.networks)
        hybrid = float(combine(network,stat[0],model.weight,model.center,model.scale))
        if not math.isfinite(hybrid):
            raise ValueError("Нечисловая оценка JPEG.")
        notes = ("Обучение на серых JPEG 192 × 192 при качестве 75, 85 и 95.",
                 "Тройки соседних модулей AC." if statistic is not None else "Нет подходящих троек AC.",
                 "Сеть и гистограмма AC." if statistic is not None else "Статистика недоступна, учтена только сеть.")
        results.append(list(zip(NAMES,(network,statistic,hybrid),model.thresholds,notes,strict=True)))
    return results


def predict(model,image,data):
    return predict_many((model,),image,data)[0]
