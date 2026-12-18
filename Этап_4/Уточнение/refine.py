"""Настройка и проверка порогов и комбинированного детектора этапа 4."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
from Этап_4.network import APP, DEFAULT_MODEL, cpu_settings, load_model, pixels, scores
from Этап_4.train import DATASET, manifest, read_csv, write_csv
from stegoanalyzer import inspect_file
from steg_statistics import measures

KEYS = {"BMP/PNG": ("cnn", "chi2", "rs", "spa", "hist"), "JPEG": ("cnn", "jpeg_ac")}
VARIANTS = ("original", "thresholds", "hybrid", "stats_only")
MAX_FPR = 0.25
L2 = 0.05


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(model, path):
    raw = {}
    def analyze(image, stream):
        raw["cnn"] = scores(model, [pixels(image)])[0]
        for m in measures(image, stream):
            raw[m.key] = m.score
    info = inspect_file(path, analyze)
    if info.status != "Прочитан":
        raise ValueError(f"{path.name}: {info.status}. {info.reason}")
    return ("JPEG" if info.format == "JPEG" else "BMP/PNG"), raw


def observations(model, dataset, entries):
    result = []
    for entry in entries:
        path = dataset / entry["file"]
        if sha(path) != entry["sha256"]:
            raise ValueError("Контрольная сумма не совпала: " + entry["file"])
        domain, raw = observe(model, path)
        result.append((entry, domain, raw))
    return result


def vector(raw, keys):
    return [np.nan if raw[k] is None else raw[k] for k in keys]


def design(x, settings):
    missing = ~np.isfinite(x)
    z = np.clip((np.where(missing, settings["mean"], x) - settings["mean"]) / settings["scale"], -5, 5)
    return np.column_stack([np.ones(len(x)), z, missing.astype(float)])


def fit_head(samples, keys):
    x = np.array([vector(raw, keys) for _, _, raw in samples])
    y = np.array([int(e["label"]) for e, _, _ in samples])
    scale = np.nanstd(x, axis=0)
    head = dict(keys=keys, mean=np.nanmean(x, axis=0).tolist(), scale=np.maximum(scale, 1e-8).tolist())
    X = design(x, head)
    # Внутри каждого формата классы вносят одинаковый вклад в среднюю потерю.
    weights = np.where(y == 1, 0.5 / sum(y), 0.5 / sum(1-y))
    beta = np.zeros(X.shape[1])
    penalty = L2 * np.eye(len(beta))
    penalty[0, 0] = 0
    for _ in range(80):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -40, 40)))
        gradient = X.T @ (weights*(p-y)) + penalty @ beta
        hessian = (X.T * (weights * p * (1-p))) @ X + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    head["coefficients"] = beta.tolist()
    return head


def value(raw, head):
    x = np.array([vector(raw, head["keys"])])
    logit = float((design(x, head) @ head["coefficients"])[0])
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


def cutoff(y, values):
    levels = sorted(set(values))
    candidates = [levels[0], *((a+b)/2 for a, b in zip(levels, levels[1:])), math.nextafter(levels[-1], math.inf)]
    neg, pos = y.count(0), y.count(1)
    ranking = []
    for t in candidates:
        tp = sum(label == 1 and v >= t for label, v in zip(y, values))
        fp = sum(label == 0 and v >= t for label, v in zip(y, values))
        if fp <= MAX_FPR * neg:
            ranking.append((tp*neg-fp*pos, -fp, t))
    return max(ranking)[2]


def decision(raw, domain, variant, config):
    if variant == "original":
        return raw["cnn"], config["original_threshold"]
    rule = config["rules"][domain][variant]
    if variant in ("hybrid", "stats_only") and all(raw.get(k) is None for k in KEYS[domain][1:]):
        raise ValueError("Для этого изображения нет применимого статистического показателя.")
    v = value(raw, rule) if variant != "thresholds" else raw["cnn"]
    return v, rule["threshold"]


def assess(samples, config, split):
    rows = []
    for entry, domain, raw in samples:
        for variant in VARIANTS:
            val, threshold = decision(raw, domain, variant, config)
            truth = int(entry["label"])
            pred = int(val >= threshold)
            rows.append(dict(split=split, file=entry["file"], source=entry["source_id"], sample=entry["sample"],
                             cover=entry["cover"], domain=domain, method=entry["method"],
                             percent=int(entry["target_percent"]), truth=truth, variant=variant,
                             score=val, threshold=threshold, prediction=pred, outcome=("TN","FP","FN","TP")[2*truth+pred]))
    return rows


def metrics(rows):
    result = []
    def add(sample, variant, domain, method, percent):
        c = Counter(r["outcome"] for r in sample)
        n0, n1 = c["TN"]+c["FP"], c["TP"]+c["FN"]
        fpr, fnr = c["FP"]/n0, c["FN"]/n1
        result.append(dict(split=sample[0]["split"], variant=variant, domain=domain, method=method, percent=percent,
                           controls=n0, stego=n1, FP=c["FP"], FN=c["FN"], TP=c["TP"], TN=c["TN"],
                           FPR=fpr, FNR=fnr, balanced_accuracy=1-(fpr+fnr)/2))
    for variant in VARIANTS:
        batch = [r for r in rows if r["variant"] == variant]
        add(batch, variant, "all", "all", "")
        for domain in KEYS:
            members = [r for r in batch if r["domain"] == domain]
            add(members, variant, domain, "all", "")
            for method, rate in sorted({(r["method"],r["percent"]) for r in members if r["truth"]}):
                positives = [r for r in members if (r["method"],r["percent"]) == (method,rate)]
                covers = {r["cover"] for r in positives}
                add(positives + [r for r in members if r["sample"] in covers], variant, domain, method, rate)
    return result


def fit(output):
    model, original_threshold = load_model(DEFAULT_MODEL)
    data = manifest(DATASET)
    by_split = {s: observations(model, DATASET, [r for r in data if r["split"] == s]) for s in ("train","val")}
    config = dict(version=1, model_sha256=sha(DEFAULT_MODEL), original_threshold=original_threshold,
                  fpr_cap_on_val=MAX_FPR, l2=L2, rules={})
    for domain, keys in KEYS.items():
        training = [r for r in by_split["train"] if r[1] == domain]
        validation = [r for r in by_split["val"] if r[1] == domain]
        rules = {"thresholds": {}, "hybrid": fit_head(training, keys), "stats_only": fit_head(training, keys[1:])}
        for name, rule in rules.items():
            values = [raw["cnn"] if name == "thresholds" else value(raw, rule) for _,_,raw in validation]
            rule["threshold"] = cutoff([int(e["label"]) for e,_,_ in validation], values)
        config["rules"][domain] = rules
    rows = assess(by_split["val"], config, "val")
    summary = metrics(rows)
    def rank(name):
        groups = [r for r in summary if r["variant"] == name and r["domain"] != "all" and r["method"] == "all"]
        return sum(r["balanced_accuracy"] for r in groups), -sum(r["FP"] for r in groups), name=="thresholds"
    config["selected"] = max(("thresholds","hybrid"), key=rank)
    path = output / "Настройки.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    path.with_suffix(".json.sha256").write_text(sha(path)+"\n", encoding="ascii")
    write_csv(output / "Метрики_val.csv", summary)
    print("Выбран на val:", config["selected"])


def validate_config(cfg):
    """Проверить схему объединения оценок до обработки изображений."""
    def threshold(v):
        return type(v) in (int, float) and 0 <= v <= 1

    def vector_ok(values, length):
        return (isinstance(values, list) and len(values) == length
                and all(type(x) in (int, float) and -sys.float_info.max <= x <= sys.float_info.max
                        for x in values))

    if (not isinstance(cfg, dict) or type(cfg.get("version")) is not int or cfg["version"] != 1
            or not threshold(cfg.get("original_threshold"))
            or not isinstance(cfg.get("rules"), dict)
            or not isinstance(cfg.get("model_sha256"), str)
            or len(cfg["model_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in cfg["model_sha256"])):
        raise ValueError("Неверная структура настроек.")
    for domain, keys in KEYS.items():
        rules = cfg["rules"].get(domain)
        if not isinstance(rules, dict):
            raise ValueError("Не найдены правила для " + domain)
        for name in ("thresholds", "hybrid", "stats_only"):
            rule = rules.get(name)
            if not isinstance(rule, dict) or not threshold(rule.get("threshold")):
                raise ValueError("Недопустимый порог в настройках.")
            if name == "thresholds":
                continue
            required = list(keys if name == "hybrid" else keys[1:])
            n = len(required)
            if (rule.get("keys") != required or not vector_ok(rule.get("mean"), n)
                    or not vector_ok(rule.get("scale"), n) or min(rule["scale"]) <= 0
                    or not vector_ok(rule.get("coefficients"), 2*n+1)):
                raise ValueError("Недопустимые параметры объединения оценок.")


def load_config(path, *, verify_model=True, expected_sha256=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Контрольная сумма настроек не соответствует выпуску.")
    if path.with_suffix(".json.sha256").read_text(encoding="ascii").strip() != digest:
        raise ValueError("Контрольная сумма настроек не совпадает.")
    cfg = json.loads(data)
    validate_config(cfg)
    if verify_model and cfg["model_sha256"] != sha(DEFAULT_MODEL):
        raise ValueError("Настройки относятся к другой версии модели.")
    return cfg


def evaluate(output, fresh, config):
    model, _ = load_model(DEFAULT_MODEL)
    rows = []
    summary = []
    old = manifest(DATASET)
    new = read_csv(fresh / "Разметка.csv")
    if ({r["source_id"] for r in old} & {r["source_id"] for r in new}
        or {r["sha256"] for r in old} & {r["sha256"] for r in new}
        or len(new) != 320 or len({r["source_id"] for r in new}) != 40):
        raise ValueError("Проверьте состав дополнительной выборки.")
    for split, ds, data in (("test",DATASET,old), ("extra40",fresh,new)):
        trial = assess(observations(model, ds, [r for r in data if r["split"]=="test"]), config, split)
        rows.extend(trial)
        summary.extend(metrics(trial))
    write_csv(output / "Сравнение.csv", summary)
    write_csv(output / "Решения.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("fit").add_argument("output", type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("fresh", type=Path)
    ev.add_argument("output", type=Path)
    predict = sub.add_parser("predict")
    predict.add_argument("image", type=Path)
    for p in (ev, predict):
        p.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "Калибровка" / "Настройки.json")
    args = ap.parse_args()
    cpu_settings()
    try:
        if args.command == "predict":
            config = load_config(args.config)
            model, _ = load_model(DEFAULT_MODEL)
            domain, raw = observe(model, args.image)
            v, t = decision(raw, domain, config["selected"], config)
            print(f"{args.image.name} | {config['selected']} | {v:.8f} | порог {t:.8f} | "
                  + ("Есть признаки вложения" if v>=t else "Признаки вложения не обнаружены"))
        else:
            if args.output.exists():
                ap.error("Укажите новую папку.")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as tmp:
                out = Path(tmp) / "results"
                out.mkdir()
                if args.command == "fit":
                    fit(out)
                else:
                    evaluate(out, args.fresh, load_config(args.config))
                out.rename(args.output)
    except (OSError, RuntimeError, ValueError) as error:
        ap.exit(2, f"Ошибка: {error}\n")

