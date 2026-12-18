"""Проверка чтения и статистический анализ BMP, PNG и JPEG."""

import argparse
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
import hashlib
import hmac
import csv
import json
import os
import stat
import struct
import sys
import warnings
from dataclasses import astuple, dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, UnidentifiedImageError


FORMATS = {".bmp": "BMP", ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 25_000_000
COLUMNS = ("Файл", "Метод", "Результат", "Формат", "Ширина", "Высота", "Причина")
STATS_COLUMNS = (*COLUMNS, "Показатель", "Порог", "Оценка доли", "Единица")
# Эталон выпуска. Проверяем ровно те байты, которые затем разбираем.
THRESHOLDS_SHA256 = "cff4c9afa23c1bc4a83ed9aa27b1a5cabd662e6fe18acff031531023097291a7"
THRESHOLDS = Path(__file__).resolve().parent / "Этап_3" / "Результаты" / "Пороги.json"


@dataclass
class Result:
    filename: str
    method: str = "Проверка чтения"
    status: str = "Прочитан"
    format: str = ""
    width: int | None = None
    height: int | None = None
    reason: str = ""

    def fail(self, status: str, reason: str):
        self.status = status
        self.reason = reason
        return self


def supported_variant(image, header: bytes) -> bool:
    # Pillow может преобразовать глубину цвета при открытии PNG и BMP.
    # Поэтому проверяем также глубину исходных данных в заголовке файла.
    if image.mode not in {"L", "RGB"}:
        return False
    if image.format == "PNG":
        return header[24:25] == b"\x08" and header[25:26] in (b"\x00", b"\x02")
    if image.format == "BMP":
        dib_size = int.from_bytes(header[14:18], "little")
        offset = 24 if dib_size == 12 else 28
        depth = int.from_bytes(header[offset:offset + 2], "little")
        return (depth, image.mode) in {(8, "L"), (24, "RGB")}
    return image.bits == 8  # Точность отсчётов JPEG из заголовка кадра.


def inspect_file(path: Path, on_image=None) -> Result:
    row = Result(path.name)
    try:
        if path.is_symlink():
            return row.fail("Пропущен", "Символическая ссылка.")
        expected = FORMATS.get(path.suffix.lower())
        if not expected:
            return row.fail("Пропущен", "Неподдерживаемое расширение файла.")
        with path.open("rb") as stream, warnings.catch_warnings():
            if os.fstat(stream.fileno()).st_size > MAX_BYTES:
                return row.fail("Пропущен", "Размер файла превышает 64 МиБ.")
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            header = stream.read(32)
            stream.seek(0)
            with Image.open(stream, formats=("BMP", "PNG", "JPEG")) as image:
                row.format = image.format or ""
                row.width, row.height = image.size
                if row.format != expected:
                    return row.fail("Пропущен", "Формат содержимого не соответствует расширению.")
                if row.width * row.height > MAX_PIXELS:
                    return row.fail("Пропущен", "Размер изображения превышает 25 млн пикселей.")
                if expected == "PNG" and getattr(image, "n_frames", 1) != 1:
                    return row.fail("Пропущен", "Многокадровый PNG (APNG). Поддерживаются только однокадровые PNG.")
                if not supported_variant(image, header):
                    return row.fail("Пропущен", "Требуется 8 бит на канал, серый или RGB без альфа-канала.")
                image.verify()
            # verify() проверяет структуру. Загрузка также обнаруживает обрыв данных пикселей.
            stream.seek(0)
            with Image.open(stream, formats=(expected,)) as image:
                image.load()
                if on_image is not None:
                    on_image(image, stream)
        return row
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return row.fail("Пропущен", "Размер изображения превышает 25 млн пикселей.")
    except PermissionError:
        return row.fail("Ошибка чтения", "Нет доступа к файлу.")
    except FileNotFoundError:
        return row.fail("Ошибка чтения", "Файл недоступен по указанному пути.")
    except UnidentifiedImageError:
        return row.fail("Ошибка чтения", "Не удалось распознать файл как BMP, PNG или JPEG.")
    except (OSError, SyntaxError, ValueError, EOFError, OverflowError, IndexError, struct.error):
        return row.fail("Ошибка чтения", "Данные изображения повреждены или не поддерживаются декодером.")


def input_files(source: Path) -> list[Path]:
    if source.is_symlink():
        return [source]
    mode = source.stat().st_mode
    if stat.S_ISREG(mode):
        return [source]
    if not stat.S_ISDIR(mode):
        raise ValueError("Укажите файл или папку с изображениями.")
    with os.scandir(source) as entries:
        files = [Path(entry.path) for entry in entries
                 if entry.is_symlink() or entry.is_file(follow_symlinks=False)]
    return sorted(files, key=lambda p: (p.name.casefold(), p.name))


def report_path(source: Path, output: Path | None) -> Path:
    input_dir = source if not source.is_symlink() and source.is_dir() else source.parent
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = input_dir / "Результаты" / f"отчёт_{stamp}.csv"
    if output.suffix.lower() != ".csv":
        raise ValueError("Имя отчёта должно оканчиваться на .csv.")
    if output.parent.resolve() == input_dir.resolve():
        raise ValueError("Выберите для отчёта отдельную папку, например «Результаты».")
    return output


def excel_filename(name: str) -> str:
    # Имена, похожие на формулу, должны открываться в табличном редакторе как текст.
    if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
        return "'" + name
    return name


def measure_file(path):
    from steg_statistics import measures
    found = []
    row = inspect_file(path, lambda image, stream: found.extend(measures(image, stream)))
    return row, found


def load_thresholds():
    from steg_statistics import NAMES
    raw = THRESHOLDS.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), THRESHOLDS_SHA256):
        raise ValueError("Контрольная сумма штатных порогов не совпала. Восстановите файл Пороги.json из комплекта.")
    config = json.loads(raw.decode("utf-8"))
    thresholds = config.get("thresholds") if isinstance(config, dict) else None
    if (not isinstance(thresholds, dict) or set(thresholds) != set(NAMES)
            or not all(type(v) in (int, float) and -sys.float_info.max <= v <= sys.float_info.max
                       for v in thresholds.values())):
        raise ValueError("Файл порогов не соответствует набору методов.")
    return thresholds


@contextmanager
def report_stream(output: Path):
    """Публикуем закрытый CSV целиком, без замены уже существующего пути."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(f"Файл отчёта уже существует. Выберите другое имя: {output}")
    handle = NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                dir=output.parent, suffix=".tmp", delete=False)
    staging = Path(handle.name)
    try:
        with handle:
            yield handle
            handle.flush()
        if os.name == "nt":
            os.rename(staging, output)  # Windows запрещает замену.
            staging = None
        else:
            os.link(staging, output)  # На POSIX rename мог бы затереть чужой файл.
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def write_report(files: list[Path], output: Path, thresholds=None) -> int:
    if thresholds is not None:
        from steg_statistics import NAMES, verdict
    errors = 0
    with report_stream(output) as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(COLUMNS if thresholds is None else STATS_COLUMNS)
        for path in files:
            if thresholds is not None:
                row, found = measure_file(path)
                if not found:
                    writer.writerow((excel_filename(row.filename), *astuple(row)[1:], "", "", "", ""))
                    print(f"{row.filename}: {row.status}. {row.reason}")
                for m in found:
                    answer = verdict(m, thresholds)
                    writer.writerow((excel_filename(row.filename), NAMES[m.key], answer, row.format,
                                     row.width, row.height, m.reason, m.score, thresholds[m.key],
                                     m.estimate, m.unit))
                    print(f"{row.filename} | {NAMES[m.key]}: {answer}" + (f". {m.reason}" if m.reason else ""))
                errors += int(not found or any(m.score is None for m in found))
                continue
            row = inspect_file(path)
            writer.writerow((excel_filename(row.filename), *astuple(row)[1:]))
            print(f"{row.filename}: {row.status}" + (f". {row.reason}" if row.reason else ""))
            if row.status != "Прочитан":
                errors += 1
    if thresholds is None:
        print(f"Файлов: {len(files)}. Прочитано: {len(files) - errors}. Ошибок и пропусков: {errors}.")
    else:
        print(f"Файлов: {len(files)}. С ошибкой чтения или пропуском метода: {errors}.")
    print(f"Отчёт: {output.absolute()}")
    return 1 if errors else 0


def main() -> int:
    from profiles import PROFILE_NAMES
    parser = argparse.ArgumentParser(description="Проверка чтения изображений и запись отчёта CSV.")
    parser.add_argument("source", metavar="ФАЙЛ_ИЛИ_ПАПКА", type=Path, help="Входной файл или папка")
    parser.add_argument("-o", "--output", metavar="ОТЧЁТ.csv", type=Path, help="Новый CSV в папке результатов")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stats", action="store_true", help="Применить статистические методы и записать их ответы")
    modes.add_argument("--all", action="store_true", help="Статистика, сеть и совместная оценка, как на странице программы")
    parser.add_argument("--profile", choices=tuple(PROFILE_NAMES), default="program",
                        help="При --all выбрать режим. " + ", ".join(
                            f"{key} — {name}" for key, name in PROFILE_NAMES.items()))
    args = parser.parse_args()
    if not args.all and args.profile != "program":
        parser.error(f"Профиль {args.profile} доступен только с --all.")
    try:
        files = input_files(args.source)
        output = report_path(args.source, args.output)
        if args.all:
            from analysis_service import full_report
            if args.profile != "program" and args.output is None:
                output = output.with_name(args.profile + "_" + output.name)
            return full_report(files, output, profile=args.profile)
        return write_report(files, output, load_thresholds() if args.stats else None)
    except ModuleNotFoundError as exc:
        print(f"Отсутствует модуль {exc.name}. Установите зависимости из requirements.txt.", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

