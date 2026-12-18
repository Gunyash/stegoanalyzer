"""Единый расчёт для командной строки и страницы Streamlit."""
import csv
import hashlib
import io
import pickle
from threading import Lock
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from stegoanalyzer import MAX_BYTES, STATS_COLUMNS, excel_filename, inspect_file, load_thresholds, report_stream
from steg_statistics import NAMES, NO, SKIP, YES, measures, verdict
from profiles import PROFILE_NAMES, comparison_thresholds

APP = Path(__file__).resolve().parent
STAGE = APP / "Этап_4"
MODEL_SHA = "6fe325e0e2acdacc3397656822ba065d7cea7a863916f8ba30f531fd108906af"
MODEL = STAGE / "Результаты" / "model.pt"
SETTINGS_SHA256 = "ade9d7459bf747ff12b1f746d3b9472d248c20ba9986e8dfab5cdb1839044b69"
SETTINGS = STAGE / "Уточнение" / "Калибровка" / "Настройки.json"
CNN = "Свёрточная сеть"
STATS = "Только статистические показатели"
JOINT = "Совместная оценка"
DECISIONS = (YES, NO)
LOAD_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, RuntimeError, pickle.UnpicklingError)


# По одной проверенной версии каждого детектора на процесс. Сеансы,
# изображения, данные отчётов и ошибки загрузки сюда не попадают.
_models = {}
_load_lock = Lock()


def cached_model(path, decode, checksum=None, *, named=False):
    """Проверить текущие байты и вернуть модель с хешем этих же байтов."""
    signature = path.with_suffix(path.suffix + ".sha256").read_text(encoding="ascii").split()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (not signature or signature[0] != digest or
            (named and signature != [digest, path.name]) or
            (checksum is not None and checksum != digest)):
        raise ValueError("Контрольная сумма модели не совпадает. Проверка сетью пропущена.")
    # Два первых параллельных обращения не должны собрать две копии сети.
    # Сама обработка изображения уже выполняется за пределами блокировки.
    with _load_lock:
        entry = _models.get(decode)
        if entry is None or entry[1] != digest:
            entry = decode(raw, digest), digest
            _models[decode] = entry
        return entry


def resource_reason(error, role):
    if isinstance(error, FileNotFoundError):
        return f"{role}: отсутствует файл {Path(error.filename).name}."
    if isinstance(error, ValueError) and "сумм" in str(error):
        return str(error)
    return f"{role}: файл недоступен или имеет неверный формат."


class Analyzer:
    def __init__(self, model_path=MODEL, settings_path=SETTINGS, profile="program"):
        if profile not in PROFILE_NAMES:
            raise ValueError("Неизвестный профиль порогов.")
        self.profile = profile
        if profile in ("advanced", "research"):
            from advanced_service import AdvancedEngine
            if profile == "research":
                from Этап_9.loader import load_detector
                self.advanced = AdvancedEngine(load_detector, jpeg_size=(192, 192))
            else:
                self.advanced = AdvancedEngine()
            return
        if profile == "rgb":
            from rgb_service import RGBEngine
            self.rgb = RGBEngine(model_path)
            return
        self.comparison = None
        self.model = self.config = self.thresholds = None
        self.model_reason = self.config_reason = self.link_reason = self.stats_reason = ""
        if profile == "val10":
            self.comparison, reference_model = comparison_thresholds()
        else:
            try:
                self.thresholds = load_thresholds()
            except LOAD_ERRORS as err:
                self.stats_reason = resource_reason(err, "Пороги статистических методов")
        try:
            from Этап_4.network import _decode, cpu_settings
            if self.comparison is None:
                from Этап_4.Уточнение.refine import load_config
        except ImportError as err:
            self.model_reason = self.config_reason = f"Недоступен модуль {err.name}. Установите зависимости программы."
            return
        cpu_settings()
        try:
            (self.model, self.threshold), fingerprint = cached_model(
                model_path, _decode, MODEL_SHA if model_path == MODEL else None
            )
            if self.comparison and fingerprint != reference_model:
                self.model = None
                self.model_reason = "Пороги сравнения рассчитаны для другой модели."
        except LOAD_ERRORS as err:
            self.model = None
            self.model_reason = resource_reason(err, "Модель")
        if self.comparison:
            return
        try:
            self.config = load_config(settings_path, verify_model=False, expected_sha256=SETTINGS_SHA256)
            if self.model is not None and self.config["model_sha256"] != fingerprint:
                self.link_reason = "Настройки совместной оценки рассчитаны для другой модели."
        except LOAD_ERRORS as err:
            self.config = None
            self.config_reason = resource_reason(err, "Настройки")

    def analyze(self, path, name=None):
        name = name if name is not None else path.name
        if self.profile in ("advanced", "research"):
            return self.advanced.analyze(path, name)
        if self.profile == "rgb":
            return self.rgb.analyze(path, name)
        found = []
        cnn_score = None
        cnn_reason = self.model_reason
        def calculate(image, stream):
            nonlocal cnn_score, cnn_reason
            found.extend(measures(image, stream))
            if self.model is not None:
                from Этап_4.network import pixels, scores
                try:
                    cnn_score = scores(self.model, [pixels(image)])[0]
                except (ValueError, RuntimeError):
                    cnn_reason = "Сеть не смогла обработать это изображение."
        info = inspect_file(path, calculate)
        def row(method, answer, score=None, threshold=None, reason="", estimate=None, unit=""):
            return dict(zip(STATS_COLUMNS, (excel_filename(name), method, answer, info.format, info.width, info.height,
                                            reason, score, threshold, estimate, unit), strict=True))
        if info.status != "Прочитан":
            return [row("Проверка чтения", info.status, reason=info.reason)]
        rows = []
        domain = "JPEG" if info.format == "JPEG" else "BMP/PNG"
        thresholds = self.comparison[domain] if self.comparison else self.thresholds
        raw = {m.key: m.score for m in found}
        for m in found:
            t = thresholds[m.key] if thresholds else None
            answer = verdict(m, thresholds) if thresholds else SKIP
            rows.append(row(NAMES[m.key], answer, m.score, t, m.reason or self.stats_reason, m.estimate, m.unit))
        raw["cnn"] = cnn_score
        if cnn_score is None:
            rows.append(row(CNN, SKIP, reason=cnn_reason))
        else:
            cutoff = thresholds["cnn"] if self.comparison else self.threshold
            rows.append(row(CNN, YES if cnn_score >= cutoff else NO, cnn_score, cutoff))
        if self.comparison:
            return rows
        for key, title in (("stats_only", STATS), ("hybrid", JOINT)):
            reason = self.config_reason
            if key == "hybrid":
                reason = reason or cnn_reason or self.link_reason
            if reason:
                rows.append(row(title, SKIP, reason=reason))
                continue
            from Этап_4.Уточнение.refine import decision
            try:
                v, t = decision(raw, domain, key, self.config)
                rows.append(row(title, YES if v >= t else NO, v, t))
            except ValueError as err:
                rows.append(row(title, SKIP, reason=str(err)))
            except (KeyError, IndexError, TypeError):
                rows.append(row(title, SKIP, reason="Неверная структура настроек."))
        return rows


def analyze_upload(name, data, analyzer=None):
    filename = PureWindowsPath(name).name
    if len(data) > MAX_BYTES:
        values = (excel_filename(filename), "Проверка чтения", "Пропущен", "", None, None,
                  "Размер файла превышает 64 МиБ.", None, None, None, "")
        return [dict(zip(STATS_COLUMNS, values, strict=True))]
    with TemporaryDirectory() as tmp:
        # Имя посетителя используется только при выводе. Декодеру передаётся расширение.
        suffix = PureWindowsPath(filename).suffix.lower()
        path = Path(tmp) / ("upload" + (suffix if suffix in (".bmp",".png",".jpg",".jpeg") else ".other"))
        path.write_bytes(data)
        return (analyzer or Analyzer()).analyze(path, name=filename)


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, STATS_COLUMNS, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def full_report(files, output, profile="program"):
    engine = Analyzer(profile=profile)
    print(f"Режим анализа | {PROFILE_NAMES[profile]}")
    errors = 0
    with report_stream(output) as handle:
        writer = csv.DictWriter(handle, STATS_COLUMNS, delimiter=";")
        writer.writeheader()
        for path in files:
            rows = engine.analyze(path)
            errors += any(r["Результат"] not in DECISIONS for r in rows)
            writer.writerows(rows)
            for r in rows:
                detail = r["Результат"]
                if r["Причина"]:
                    detail += ". " + r["Причина"]
                print(f"{r['Файл']} | {r['Метод']} | {detail}")
    print(f"Файлов: {len(files)}. С ошибкой или пропуском метода: {errors}.")
    print(f"Отчёт: {output.absolute()}")
    return int(errors > 0)

