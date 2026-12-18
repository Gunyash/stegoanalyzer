"""Разбор однокомпонентного baseline JPEG учебного набора.

Сохраняем координаты амплитуд в энтропийном потоке. Для коэффициентов
с модулем >= 2 замена младшего бита модуля сохраняет категорию Хаффмана.
"""
from dataclasses import dataclass


class Bits:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, count):
        value = 0
        for _ in range(count):
            byte, bit = divmod(self.pos, 8)
            value = (value << 1) | ((self.data[byte] >> (7 - bit)) & 1)
            self.pos += 1
        return value

    def symbol(self, table):
        code = 0
        for length in range(1, 17):
            code = (code << 1) | self.read(1)
            symbol = table.get((length, code))
            if symbol is not None:
                return symbol
        raise ValueError("Некорректный код Хаффмана.")

    def signed(self, size):
        if not size:
            return 0
        value = self.read(size)
        return value if value >= (1 << (size - 1)) else value - (1 << size) + 1


def read_tables(data, tables):
    cursor = 0
    while cursor < len(data):
        key = data[cursor]
        lengths = data[cursor + 1:cursor + 17]
        cursor += 17
        table = {}
        code = 0
        for length, count in enumerate(lengths, 1):
            for _ in range(count):
                table[length, code] = data[cursor]
                cursor += 1
                code += 1
            code <<= 1
        tables[key] = table


@dataclass
class Scan:
    header: bytes
    stream: bytes
    coefficients: list[int]   # последовательно по блокам, 64 позиции в порядке zigzag
    eligible: list[tuple[int, int]]   # индекс коэффициента и позиция последнего бита амплитуды
    nonzero_ac: int

    def edited(self, toggles):
        result = bytearray(self.stream)
        for i in toggles:
            byte, bit = divmod(self.eligible[i][1], 8)
            result[byte] ^= 1 << (7 - bit)
        return self.header + bytes(result).replace(b"\xff", b"\xff\x00") + b"\xff\xd9"


def read_scan(data):
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("Ожидается полный JPEG.")
    pos = 2
    tables = {}
    nblocks = 0
    while pos < len(data):
        if data[pos] != 255:
            raise ValueError("Повреждён заголовок JPEG.")
        marker = data[pos + 1]
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        if length < 2:
            raise ValueError("Некорректная длина сегмента.")
        segment = data[pos + 4:pos + 2 + length]
        pos += 2 + length
        if marker == 0xC4:
            read_tables(segment, tables)
        elif marker == 0xC0:
            if segment[0] != 8 or segment[5] != 1 or segment[7] != 0x11:
                raise ValueError("Требуется однокомпонентный JPEG, 8 бит.")
            height = int.from_bytes(segment[1:3], "big")
            width = int.from_bytes(segment[3:5], "big")
            nblocks = ((width + 7) // 8) * ((height + 7) // 8)
        elif marker == 0xDD:
            raise ValueError("Маркеры рестарта в создаваемых эталонах не используются.")
        elif marker == 0xDA:
            if not nblocks or segment[0] != 1 or segment[3:] != bytes((0, 63, 0)):
                raise ValueError("Требуется один последовательный скан.")
            selectors = segment[2]
            break
    else:
        raise ValueError("Нет данных скана.")
    stream = data[pos:-2].replace(b"\xff\x00", b"\xff")
    bits = Bits(stream)
    dc_table = tables[selectors >> 4]
    ac_table = tables[0x10 | (selectors & 15)]
    coefficients = [0] * (64 * nblocks)
    eligible = []
    nonzero = 0
    dc = 0
    for block in range(nblocks):
        start = 64 * block
        dc += bits.signed(bits.symbol(dc_table))
        coefficients[start] = dc
        freq = 1
        while freq < 64:
            symbol = bits.symbol(ac_table)
            if symbol == 0:
                break
            if symbol == 0xF0:
                freq += 16
                continue
            skip, size = divmod(symbol, 16)
            freq += skip
            if not size or freq >= 64:
                raise ValueError("Некорректная позиция коэффициента.")
            coefficients[start + freq] = bits.signed(size)
            if size >= 2:
                eligible.append((start + freq, bits.pos - 1))
            nonzero += 1
            freq += 1
    if len(stream) * 8 - bits.pos not in range(8):
        raise ValueError("Лишние данные в скане.")
    return Scan(data[:pos], stream, coefficients, eligible, nonzero)
