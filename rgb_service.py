"""Протокол независимого опыта на цветных кадрах. Совместной оценки в нём нет."""
from pathlib import Path

from steg_statistics import spatial, NAMES, SKIP, YES, NO
from stegoanalyzer import inspect_file, excel_filename, STATS_COLUMNS

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "Этап_5"
RGB_MODEL = EXPERIMENT / "Обучение/rgb.pt"
RGB_SHA = "03e333ed6908f0894de5dd4c1e67acb532516ecdbf03392c4eba916f6404b992"
RGB_NAME = "Свёрточная сеть RGB · весь кадр"
# Фиксированные пороги для независимой работы RS и исходной сети при недоступности RGB.
THRESHOLDS = {"rgb": 0.012493111193180086, "rs": 0.18206075013463288, "recalibrated": 0.5039747953414918}


class RGBEngine:
    """Отказ одной сети не отключает остальные методы."""

    def __init__(self, old_path, rgb_path=None):
        from analysis_service import LOAD_ERRORS, MODEL_SHA, cached_model
        self.old = self.new = None
        self.old_error = self.new_error = ""
        try:
            from Этап_4.network import _decode, cpu_settings
            cpu_settings()
            (self.old, _), _ = cached_model(old_path, _decode, MODEL_SHA)
        except (ImportError, *LOAD_ERRORS):
            self.old_error = "Исходная сеть или её зависимости недоступны либо не прошли проверку."
        try:
            from Этап_5.rgb_model import _decode as decode_rgb
            (model, levels), _ = cached_model(rgb_path or RGB_MODEL, decode_rgb, RGB_SHA)
            if not all(levels.get(k)==v for k,v in THRESHOLDS.items()):
                raise ValueError("Пороги не совпали с протоколом")
            self.new = model
        except (ImportError, *LOAD_ERRORS):
            self.new_error = "Сеть RGB или её зависимости недоступны либо не прошли проверку."

    def analyze(self, path, name):
        from analysis_service import CNN
        data = []
        def calculate(image, stream):
            if image.format not in ("PNG","BMP") or image.mode!="RGB" or not (128<=min(image.size) and max(image.size)<=1024):
                return
            rs = next(m for m in spatial(image) if m.key=="rs")
            new = old = None
            new_error, old_error = self.new_error, self.old_error
            if self.new is not None:
                from Этап_5.rgb_model import predict_rgb
                try:
                    new = predict_rgb(self.new, image)
                except (ValueError, RuntimeError):
                    new_error = "Ошибка расчёта полнокадровой сети."
            if self.old is not None:
                from Этап_4.network import pixels, scores
                try:
                    old = scores(self.old,[pixels(image)])[0]
                except (ValueError, RuntimeError):
                    old_error = "Ошибка расчёта исходной сети."
            data.extend([(RGB_NAME,new,"rgb",new_error,None,""),
                         (NAMES["rs"],rs.score,"rs",rs.reason,rs.estimate,rs.unit),
                         (CNN,old,"recalibrated",old_error,None,"")])
        info = inspect_file(path,calculate)
        def row(method, answer, reason, value=None, threshold=None, estimate=None, unit=""):
            return dict(zip(STATS_COLUMNS, (excel_filename(name),method,answer,info.format,info.width,
                        info.height,reason,value,threshold,estimate,unit),strict=True))
        if info.status!="Прочитан":
            return [row("Проверка чтения",info.status,info.reason)]
        if not data:
            return [row("Проверка чтения","Пропущен","Режим RGB требует цветной BMP или PNG со сторонами от 128 до 1 024 пикселей. Для других файлов выберите штатные пороги.")]
        result = []
        for method,value,key,reason,estimate,unit in data:
            t=THRESHOLDS[key]
            answer = SKIP if value is None else YES if value>=t else NO
            result.append(row(method,answer,reason,value,t,estimate,unit))
        return result
