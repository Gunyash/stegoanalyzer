"""Детектор RGB с учётом источников PNG и локальной чётности."""
import hashlib
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from Этап_6 import rgb6

PATH = Path(__file__).resolve().parent/"rgb"/"model.pt"
SHA256 = "2e98e3f659a68119824a1c0031f78a7ccf801a38d1010dff193d181e46605b6b"
LENGTH = rgb6.MAP_LENGTH + rgb6.EXTRAS
GROUPS = {"base":(0,rgb6.ORIGINAL_LENGTH), "spatial":(rgb6.ORIGINAL_LENGTH,rgb6.MAP_LENGTH),
          "colour":(rgb6.MAP_LENGTH,LENGTH), "parity":(LENGTH,LENGTH+48)}
NAMES = ("Ансамбль RGB · этап 9","Анализ пар (SPA) · этап 9","Гибрид RGB · этап 9")


def parity(rgb):
    """Отклонения яркости компоненты от среднего двух соседей, отдельно для чётных и нечётных."""
    v=rgb.astype(np.int16)
    features=[]
    for image in (v, v.transpose(1,0,2)):
        a,b,c=image[:,:-2],image[:,1:-1],image[:,2:]
        delta=(2*b-a-c).clip(-5,6)+5
        hist=np.bincount((delta+12*(b&1)).ravel(),minlength=24).reshape(2,12)
        # Баланс для каждой корзины, отдельно абсолютная частота.
        features.extend(((hist[1]-hist[0])/(hist.sum(0)+10)).tolist())
        features.extend(np.log1p(1e5*hist.sum(0)/b.size).tolist())
    return np.asarray(features,dtype=np.float32)


def descriptor(rgb):
    return np.concatenate((rgb6.descriptor(rgb),parity(rgb)))


class Net(nn.Module):
    def __init__(self,omit):
        super().__init__()
        if omit not in (*GROUPS,"full"):
            raise ValueError("Неизвестная абляция")
        self.omit=omit
        size=GROUPS["parity"][1]
        self.register_buffer("center",torch.zeros(size))
        self.register_buffer("scale",torch.ones(size))
        self.features=nn.Sequential(nn.Linear(size,96),nn.SiLU(),nn.Dropout(.15),
                                    nn.Linear(96,32),nn.SiLU())
        self.head=nn.Linear(32+rgb6.EXTRAS+48,1)

    def forward(self,x):
        x=((x-self.center)/self.scale).clamp(-8,8)
        if self.omit!="full":
            start,end=GROUPS[self.omit]
            x[:,start:end]=0
        return self.head(torch.cat((self.features(x),x[:,rgb6.MAP_LENGTH:]),1)).flatten()


class Model(NamedTuple):
    networks:tuple
    thresholds:tuple
    weight:float


def _decode(raw,checksum):
    if hashlib.sha256(raw).hexdigest()!=checksum:
        raise ValueError("Не совпала контрольная сумма весов RGB")
    obj=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if (not isinstance(obj,dict) or obj.get("version")!="rgb9"
            or not isinstance(obj.get("states"),list) or len(obj["states"])!=2
            or any(not isinstance(st,dict) for st in obj["states"])):
        raise ValueError("Формат модели RGB")
    limits=obj["thresholds"]
    if (not isinstance(limits,tuple) or len(limits)!=3 or
            any(type(x)!=float or not 0<=x<=1 for x in limits) or obj["weight"]!=.1):
        raise ValueError("Параметры модели RGB")
    nets=[]
    for state in obj["states"]:
        net=Net(obj["omit"])
        net.load_state_dict(state,strict=True)
        if (net.scale<=0).any() or not all(t.isfinite().all() for t in net.state_dict().values()):
            raise ValueError("Неисправные параметры RGB")
        nets.append(net.eval())
    return Model(tuple(nets),limits,.1)


def load():
    if PATH.with_suffix(".pt.sha256").read_text(encoding="ascii").split()!=[SHA256,PATH.name]:
        raise ValueError("Изменена контрольная сумма")
    return _decode(PATH.read_bytes(),SHA256)


@torch.inference_mode()
def evaluate(model,x,spa):
    score=sum(float(net(x).sigmoid().item()) for net in model.networks)/len(model.networks)
    hybrid=rgb6.combine(score,spa,model.weight)
    if not math.isfinite(hybrid):
        raise ValueError("Некорректная оценка RGB")
    notes=("Обучение с добавлением PNG из DIV2K. История обработки влияет на оценку.",
           "Пары соседних компонент." if spa is not None else "Нет устойчивого решения SPA.",
           "Ансамбль и анализ пар." if spa is not None else "SPA недоступен, использован ансамбль.")
    return list(zip(NAMES,(score,spa,hybrid),model.thresholds,notes,strict=True))


def predict(model,image,data):
    if (image.format not in ("PNG","BMP") or image.mode!="RGB" or
            min(image.size)<128 or max(image.size)>1024):
        raise ValueError("Требуется RGB с каждой стороной от 128 до 1024 пикселей")
    a=np.asarray(image)
    return evaluate(model,torch.from_numpy(descriptor(a)[None]),rgb6.spa_score(a))
