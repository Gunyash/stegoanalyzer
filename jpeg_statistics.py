"""Частоты модулей AC в блоках яркости последовательного JPEG, в порядке zigzag."""
import re

from Этап_2.jpeg_coefficients import Bits, read_tables


def decode_block(bits, dc, ac, hist, blocks=None):
    block = None
    if blocks is not None and hist is not None:
        block = [0]*63
        blocks.append(block)
    bits.read(bits.symbol(dc))  # DC не участвует в гистограмме.
    k = 1
    while k < 64:
        value = bits.symbol(ac)
        if value == 0:
            return
        if value == 240:
            k += 16
            if k > 64:
                raise ValueError("Серия нулей вышла за границу блока JPEG.")
            continue
        skip, size = divmod(value, 16)
        k += skip
        if not size or k >= 64 or size > 10:
            raise ValueError("Некорректный AC в блоке JPEG.")
        amplitude = abs(bits.signed(size))
        if block is not None:
            block[k-1] = amplitude
        if hist is not None and 2 <= amplitude <= 16:
            hist[k][amplitude] += 1
        k += 1


def luminance_histogram(data, *, blocks=None):
    """Вернуть 64 × 17 счётчиков. В blocks при запросе добавить по 63 модуля AC каждого блока Y."""
    pos = 2
    tables = {}
    frame = {}
    restart = 0
    transform = None
    while pos < len(data):
        if data[pos] != 255:
            raise ValueError("Некорректный маркер JPEG.")
        while data[pos] == 255:
            pos += 1
        marker = data[pos]
        length = int.from_bytes(data[pos+1:pos+3], "big")
        if length < 2 or pos + 1 + length > len(data):
            raise ValueError("Некорректная длина сегмента JPEG.")
        segment = data[pos+3:pos+1+length]
        pos += 1 + length
        if marker == 0xC2:
            raise ValueError("Прогрессивный JPEG: анализ коэффициентов поддерживает baseline JPEG.")
        if marker == 0xEE and segment.startswith(b"Adobe") and len(segment) >= 12:
            transform = segment[11]
        elif marker == 0xC4:
            read_tables(segment, tables)
        elif marker == 0xDD:
            restart = int.from_bytes(segment, "big")
        elif marker == 0xC0:
            height = int.from_bytes(segment[1:3], "big")
            width = int.from_bytes(segment[3:5], "big")
            components = segment[5]
            if segment[0] != 8 or components not in (1, 3):
                raise ValueError("Требуется 8-битный baseline JPEG в L или YCbCr.")
            for n in range(components):
                channel, factors, _ = segment[6+3*n:9+3*n]
                h, v = divmod(factors, 16)
                if not (1 <= h <= 4 and 1 <= v <= 4):
                    raise ValueError("Некорректная схема субдискретизации JPEG.")
                frame[channel] = (h, v)
        elif marker == 0xDA:
            if not frame or segment[0] != len(frame) or segment[-3:] != bytes((0,63,0)):
                raise ValueError("Требуется один совместный последовательный скан baseline JPEG.")
            if len(frame) == 3 and (transform == 0 or (set(frame) != {1,2,3} and transform != 1)):
                raise ValueError("В JPEG не определён отдельный канал яркости Y.")
            luma = 1 if 1 in frame else next(iter(frame))
            scan = []
            for n in range(segment[0]):
                component, sel = segment[1+2*n:3+2*n]
                h, v = frame[component]
                if len(frame) == 1:
                    h = v = 1
                scan.append((component, h, v, tables[sel//16], tables[16+(sel%16)]))
            break
    else:
        raise ValueError("Не найден последовательный скан JPEG.")

    def ceil_div(x, y):
        return (x + y - 1) // y

    max_h = max(c[1] for c in scan)
    max_v = max(c[2] for c in scan)
    cols = ceil_div(width, 8*max_h)
    count = cols * ceil_div(height, 8*max_v)
    hist = [[0]*17 for _ in range(64)]
    start, mcu, restart_index = pos, 0, 0
    for match in re.compile(rb"\xff+([\x01-\xfe])").finditer(data, pos):
        marker = match[1][0]
        final = marker == 0xD9
        if not final and (not restart or marker != 0xD0 + restart_index % 8):
            raise ValueError("Структура скана JPEG не поддерживается.")
        bits = Bits(data[start:match.start()].replace(b"\xff\x00", b"\xff"))
        end = count if final else mcu + restart
        if end > count or (final and restart and end-mcu > restart):
            raise ValueError("Неверное число интервалов рестарта JPEG.")
        for index in range(mcu, end):
            row, col = divmod(index, cols)
            for component, h, v, dc, ac in scan:
                for y in range(v):
                    for x in range(h):
                        # При нечётном размере MCU могут содержать добавочные блоки.
                        real = (col*h+x)*8*max_h < width*h and (row*v+y)*8*max_v < height*v
                        decode_block(bits, dc, ac, hist if component == luma and real else None, blocks)
        if not 0 <= len(bits.data)*8 - bits.pos < 8:
            raise ValueError("Лишние данные в скане JPEG.")
        if final:
            return hist
        mcu, start = end, match.end()
        restart_index += 1
    raise ValueError("В JPEG не найден конец скана.")
