"""Обучение на train, выбор эпохи и порога на val. Тестовые изображения здесь не открываются."""
import argparse
import copy
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PIL
import torch
from torch.nn import functional as F

from Этап_4.network import APP, SIDE, Detector, cpu_settings, load_model, read_image, scores

DATASET = APP / "Этап_2" / "Набор"
SEED = 4261
EPOCHS = 24
BATCH = 32
LR = 0.002


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def manifest(folder):
    rows = read_csv(folder / "Разметка.csv")
    seen = {}
    expected = {"train": (80, 640), "val": (20, 160), "test": (20, 160)}
    if len({r["file"] for r in rows}) != len(rows) or len(rows) != 960:
        raise ValueError("Нужна разметка всех 960 разных файлов этапа 2.")
    for row in rows:
        split, source = row["split"], row["source_id"]
        if split not in expected or seen.setdefault(source, split) != split:
            raise ValueError("Неверная часть набора или пересечение исходников.")
        if Path(row["file"]).parts != (split, Path(row["file"]).name):
            raise ValueError("Путь файла не соответствует части.")
    for split, (sources, files) in expected.items():
        if sum(s == split for s in seen.values()) != sources or sum(r["split"] == split for r in rows) != files:
            raise ValueError("Состав части не совпал с этапом 2: " + split)
    return rows


def load_split(dataset, manifest_rows, split):
    rows = [r for r in manifest_rows if r["split"] == split]
    images = []
    for row in rows:
        path = dataset / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Контрольная сумма не совпала: " + row["file"])
        image = read_image(path)
        if tuple(image.shape) != (1, SIDE, SIDE):
            raise ValueError("Неожиданный размер файла этапа 2: " + row["file"])
        images.append(image)
    return rows, torch.stack(images)


def best_threshold(labels, values):
    levels = sorted(set(values))
    # Между соседними значениями порог устойчив к малой погрешности вычислений.
    candidates = [levels[0], *((a + b) / 2 for a, b in zip(levels, levels[1:])),
                  math.nextafter(levels[-1], math.inf)]
    positives = sum(labels)
    negatives = len(labels) - positives
    best = None
    for threshold in candidates:
        tp = sum(label == 1 and value >= threshold for label, value in zip(labels, values))
        fp = sum(label == 0 and value >= threshold for label, value in zip(labels, values))
        rank = (tp * negatives - fp * positives, -fp, threshold)
        if best is None or rank > best[0]:
            best = rank, threshold, tp, fp
    _, threshold, tp, fp = best
    ba = (tp / positives + (negatives - fp) / negatives) / 2
    return threshold, ba, tp, fp


def train(dataset, output):
    cpu_settings()
    torch.manual_seed(SEED)
    entries = manifest(dataset)
    train_rows, x = load_split(dataset, entries, "train")
    val_rows, vx = load_split(dataset, entries, "val")
    labels = torch.tensor([float(r["label"]) for r in train_rows])
    val_labels = [int(r["label"]) for r in val_rows]
    # Четыре группы имеют одинаковый суммарный вес в функции потерь.
    groups = [("JPEG" if r["format"] == "JPEG" else "BMP/PNG", r["label"]) for r in train_rows]
    counts = Counter(groups)
    weights = torch.tensor([len(x) / (len(counts) * counts[g]) for g in groups])
    model = Detector()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history, best = [], None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = 0.0
        for indices in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = F.binary_cross_entropy_with_logits(logits, labels[indices], weight=weights[indices])
            loss.backward()
            optimizer.step()
            losses += loss.item() * len(indices)
        model.eval()
        values = scores(model, vx)
        threshold, ba, tp, fp = best_threshold(val_labels, values)
        history.append(dict(epoch=epoch, train_loss=losses / len(x), val_balanced_accuracy=ba,
                            val_TP=tp, val_FN=sum(val_labels)-tp, val_FP=fp,
                            val_TN=len(vx)-sum(val_labels)-fp, threshold=threshold))
        # Равные результаты между эпохами: меньше FP, затем более ранняя эпоха.
        rank = (tp * (len(vx)-sum(val_labels)) - fp * sum(val_labels), -fp, -epoch)
        if best is None or rank > best[0]:
            best = rank, copy.deepcopy(model.state_dict()), threshold, epoch, values
        print(f"Эпоха {epoch:2d}/{EPOCHS}: loss={losses/len(x):.5f}, val BA={ba:.4f}, FP={fp}", flush=True)
    _, state, threshold, epoch, reference = best
    path = output / "model.pt"
    torch.save(dict(version=1, side=SIDE, weights=state, threshold=threshold, epoch=epoch), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".pt.sha256").write_text(f"{digest}  model.pt\n", encoding="ascii")
    loaded, restored_threshold = load_model(path)
    if threshold != restored_threshold or scores(loaded, vx) != reference:
        raise RuntimeError("Повторная загрузка изменила результат val.")
    write_csv(output / "Обучение.csv", history)
    write_csv(output / "Ответы_val.csv", [dict(file=r["file"], source_id=r["source_id"], truth=y,
              score=v, threshold=threshold, prediction=int(v >= threshold))
              for r, y, v in zip(val_rows, val_labels, reference)])
    config = dict(seed=SEED, batch_size=BATCH, epochs=EPOCHS, selected_epoch=epoch,
                  learning_rate=LR, optimizer="Adam", threshold=threshold,
                  selection="val balanced accuracy; fewer FP; earlier epoch", cpu_threads=torch.get_num_threads(),
                  train_groups={f"{fmt} label={label}": n for (fmt, label), n in counts.items()},
                  model_sha256=digest, val_reload_exact=len(reference),
                  manifest_sha256=hashlib.sha256((dataset / "Разметка.csv").read_bytes()).hexdigest(),
                  python=platform.python_version(), torch=str(torch.__version__), pillow=PIL.__version__,
                  numpy=np.__version__)
    (output / "Параметры.json").write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Выбрана эпоха {epoch}, порог {threshold:.9f}; загрузка всех {len(reference)} ответов val проверена.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Новая папка модели и результатов обучения")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Укажите новую папку результатов.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp) / "trained"
        result.mkdir()
        train(args.dataset, result)
        result.rename(args.output)

