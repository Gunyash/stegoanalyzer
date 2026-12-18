"""Профили этапов 6 и 9. Отдельные детекторы для RGB и коэффициентов яркости JPEG."""
from math import isfinite
from numbers import Real

from analysis_service import LOAD_ERRORS, cached_model
from steg_statistics import NO, SKIP, YES
from stegoanalyzer import STATS_COLUMNS, excel_filename, inspect_file


def _load(domain):
    """Проблема с ресурсами одного формата не препятствует проверке другого."""
    from Этап_4.network import cpu_settings
    if domain == "JPEG":
        from Этап_6 import jpeg6 as detector
    else:
        from Этап_6 import rgb6 as detector
    cpu_settings()
    model, _ = cached_model(detector.PATH, detector._decode, detector.SHA256, named=True)
    return detector.predict, model


def _checked(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Недопустимый числовой результат детектора.")
    return float(value)


class AdvancedEngine:
    def __init__(self, loader=None, *, jpeg_size=None):
        self.jpeg_size = jpeg_size
        self.loader = loader or _load
        self.detectors = {}

    def analyze(self, path, name):
        answers = []
        reason = ""

        def calculate(image, stream):
            nonlocal reason
            if min(image.size) < 128 or max(image.size) > 1024:
                reason = "Для гибрида каждая сторона должна быть от 128 до 1 024 пикселей."
                return
            domain = "JPEG" if image.format == "JPEG" else "RGB"
            if domain == "RGB" and image.mode != "RGB":
                reason = "Нужен цветной BMP или PNG. Для монохромного файла выберите «Штатные пороги»."
                return
            if domain == "JPEG" and image.info.get("progressive"):
                reason = "Прогрессивный JPEG не поддерживается. Для гибрида нужен последовательный JPEG."
                return
            # Предел относится к пользовательскому решению. В испытаниях размер варьируется.
            if domain == "JPEG" and self.jpeg_size and image.size != self.jpeg_size:
                width, height = self.jpeg_size
                reason = (f"Для JPEG на этапе 9 требуется {width} × {height} пикселей. "
                          "При другом размере возможны частые ложные тревоги. "
                          "Для исходного файла выберите «Гибрид по формату».")
                return
            if domain not in self.detectors:
                try:
                    self.detectors[domain] = self.loader(domain)
                except (ImportError, *LOAD_ERRORS):
                    reason = (f"Модель {domain} отсутствует, повреждена или недоступна. "
                              "Проверьте комплект программы и зависимости.")
                    return
            predict, model = self.detectors[domain]
            stream.seek(0)
            data = stream.read()
            try:
                raw = predict(model, image, data)
                if len(raw) != 3:
                    raise ValueError("Получен неполный набор оценок.")
                # Сначала проверяем все три строки, затем добавляем их в отчёт.
                rows = []
                for method, score, threshold, note in raw:
                    threshold = _checked(threshold)
                    if score is None:
                        answer = SKIP
                        note = note or "Недостаточно данных для вывода."
                    else:
                        score = _checked(score)
                        answer = YES if score >= threshold else NO
                    rows.append((method, answer, note, score, threshold))
                answers.extend(rows)
            except ValueError as exc:
                reason = str(exc) or "Расчёт неприменим к этому изображению."
            except (ArithmeticError, TypeError, LookupError, RuntimeError):
                reason = f"Детектор {domain} не смог обработать этот файл."

        info = inspect_file(path, calculate)
        if info.status != "Прочитан":
            answers = [("Проверка чтения", info.status, info.reason, None, None)]
        elif not answers:
            answers = [("Проверка режима", "Пропущен", reason, None, None)]
        return [
            dict(zip(STATS_COLUMNS, (excel_filename(name), method, answer, info.format, info.width,
                                     info.height, note, score, threshold, None, ""), strict=True))
            for method, answer, note, score, threshold in answers
        ]
