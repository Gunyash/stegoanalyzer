"""Свёрточная сеть и проверка одного изображения по сохранённой модели."""
import argparse
import hashlib
import hmac
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

APP = Path(__file__).resolve().parents[1]
from stegoanalyzer import inspect_file

DEFAULT_MODEL = Path(__file__).resolve().parent / "Результаты" / "model.pt"
SIDE = 128


def pixels(image):
    """Центральный участок яркости без масштабирования и интерполяции."""
    w, h = image.size
    dx, dy = min(w, SIDE), min(h, SIDE)
    x, y = (w - dx) // 2, (h - dy) // 2
    patch = image.crop((x, y, x + dx, y + dy)).convert("L")
    return torch.from_numpy(np.array(patch, dtype=np.uint8))[None]


def read_image(path):
    data = []
    row = inspect_file(path, lambda image, _: data.append(pixels(image)))
    if not data:
        raise ValueError(f"{path.name}: {row.status}. {row.reason}")
    return data[0]


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        # Горизонтальная, вертикальная и смешанная разности соседних пикселей.
        kernels = [[[0, 0, 0], [1, -2, 1], [0, 0, 0]],
                   [[0, 1, 0], [0, -2, 0], [0, 1, 0]],
                   [[1, -1, 0], [-1, 1, 0], [0, 0, 0]]]
        self.register_buffer("kernels", torch.tensor(kernels, dtype=torch.float32)[:, None])
        self.features = nn.Sequential(
            nn.Conv2d(4, 12, 3, stride=2, padding=1), nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, images):
        gray = images.float()
        padded = nn.functional.pad(gray, (1, 1, 1, 1), mode="replicate")
        residual = nn.functional.conv2d(padded, self.kernels).clamp(-8, 8) / 8
        parity = (images % 2).float() * 2 - 1
        features = self.features(torch.cat((residual, parity), dim=1))
        average = features.mean(dim=(2, 3))
        energy = features.square().mean(dim=(2, 3))
        return self.head(torch.cat((average, energy), dim=1)).flatten()


def load_model(path):
    # Проверяем и десериализуем одни и те же байты.
    digest_path = path.with_suffix(path.suffix + ".sha256")
    expected = digest_path.read_text(encoding="ascii").split()
    return _decode(path.read_bytes(), expected[0] if expected else "")


def _decode(raw, checksum):
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), checksum):
        raise ValueError("Контрольная сумма модели не совпадает. Проверка сетью пропущена.")
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or type(checkpoint.get("version")) is not int
            or checkpoint["version"] != 1 or checkpoint.get("side") != SIDE):
        raise ValueError("Неизвестная версия модели.")
    # Хеш подтверждает совпадение байтов. Тип и диапазон проверяются отдельно.
    threshold = checkpoint.get("threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Некорректный порог сети.")
    model = Detector()
    model.load_state_dict(checkpoint["weights"])
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("В модели есть неконечные параметры.")
    return model.eval(), float(threshold)


@torch.inference_mode()
def scores(model, images):
    # Одинаковый размер пакета для настройки порога и для одиночного запуска.
    return [model(image.unsqueeze(0)).sigmoid().item() for image in images]


def cpu_settings():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Путь к BMP, PNG или JPEG")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    cpu_settings()
    try:
        model, threshold = load_model(args.model)
        score = scores(model, [read_image(args.image)])[0]
        answer = "Есть признаки вложения" if score >= threshold else "Признаки вложения не обнаружены"
        print(f"{args.image.name} | {answer} | показатель {score:.9f} | порог {threshold:.9f}")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Ошибка: {error}\n")

