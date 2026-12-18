"""Пороговые решения для прямого сопоставления с главой 3 записки."""
import hashlib
import json
from pathlib import Path

PROFILE_FILE = Path(__file__).resolve().parent / "Этап_4/Прямое_сравнение/Результаты/Пороги_сравнения.json"
PROFILE_SHA = "49b7aa2707f251c4778e3d2463bfa459da15a93af9daf01273ced14fcc80d903"
PROFILE_NAMES = {"program": "Штатные пороги", "val10": "Сравнение методов", "rgb": "Цветной кадр RGB",
                 "advanced": "Гибрид по формату", "research": "Новые модели · этап 9"}
RESEARCH_HELP = ("Цветные BMP и однокадровые PNG со сторонами 128–1 024 пикселя проверяет полносвязная сеть. "
                 "Свёрточная сеть принимает только последовательные JPEG 192 × 192. "
                 "На больших JPEG она часто ошибается. Для других размеров выберите «Гибрид по формату».")
ADVANCED_FOLDER = Path(__file__).resolve().parent / "Демонстрация_6/Кадры"
ADVANCED_DEMOS = {"rgb": ADVANCED_FOLDER / "RGB.png", "modified": ADVANCED_FOLDER / "RGB_10.png", "jpeg": ADVANCED_FOLDER / "JPEG.jpg"}
ADVANCED_HELP = ("Свёрточные сети для цветных BMP, однокадровых PNG и последовательных JPEG. Каждая сторона от 128 до 1 024 пикселей. "
                 "На внешней проверке RGB гибрид отметил 114 из 123 контрольных фрагментов. "
                 "Учитывайте историю обработки. Малые изменения JPEG легко пропустить.")
RGB_DEMO = Path(__file__).resolve().parent / "Этап_5/Показ/P0008.png"
RGB_HELP = ("Эксперимент для цветных BMP и PNG, каждая сторона от 128 до 1 024 пикселей. "
            "Проверялись кадры, полученные из JPEG без изменения размеров. "
            "После уменьшения до 80 % сеть RGB отметила все 80 чистых изображений. "
            "Если история обработки неизвестна, её ответ ненадёжен.")
EXPLANATION = ("Для каждого метода допускалось до 2 ложных тревог на 20 чистых файлах настройки. "
               "На других изображениях доля тревог может превысить 10 %. "
               "Объединённые оценки в этот опыт не входят.")


def comparison_thresholds(path=None):
    """Читаем именно тот снимок настроек, с которым получены таблицы 7 и 8."""
    try:
        raw = (path or PROFILE_FILE).read_bytes()
    except OSError as exc:
        raise ValueError("Нет файла порогов сравнения. Восстановите комплект программы.") from exc
    if hashlib.sha256(raw).hexdigest() != PROFILE_SHA:
        raise ValueError("Контрольная сумма порогов сравнения не совпадает.")
    data = json.loads(raw.decode("utf-8-sig"))
    return {domain: {key: values["val10"] for key, values in methods.items()}
            for domain, methods in data["thresholds"].items()}, data["model_sha256"]
