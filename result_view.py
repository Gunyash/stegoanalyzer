"""Общий фрагмент страниц с результатами проверки файла."""
import base64
from html import escape

from analysis_service import CNN, STATS, JOINT
from steg_statistics import YES, NO
from profiles import PROFILE_NAMES, ADVANCED_DEMOS

STYLE = """
.steg-result{font:16px/1.45 "Segoe UI",Arial,sans-serif;color:#152a39;background:#fff;padding:10px 2px 2px;
  --edge:#cbd7db;--muted:#425967}
.steg-result *{box-sizing:border-box}
.steg-result h2{font-size:24px;margin:0 0 2px;font-weight:650;color:#152a39}
.steg-result .file{margin:0 0 16px;color:var(--muted);overflow-wrap:anywhere}
.steg-result .sample{display:flex;align-items:center;gap:16px;margin-bottom:16px}
.steg-result .sample img{width:104px;max-width:26%;height:auto;border-radius:4px}
.steg-result .sample .file{margin:2px 0 5px}
.steg-result .sample small{font-size:14px;color:#355958}
.steg-result table{width:100%;border-collapse:collapse;background:#fff;color:#152a39;font-size:15px}
.steg-result td,.steg-result th{padding:9px 10px;text-align:left;border-bottom:1px solid var(--edge);vertical-align:top}
.steg-result thead th{font-size:13px;color:var(--muted);font-weight:600;border-top:1px solid var(--edge)}
.steg-result .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.steg-result .flag{font-weight:600}
.steg-result .yes{color:#8b3d14}.steg-result .no{color:#19614d}.steg-result .na{color:#755116}
.steg-result small{display:block;font-size:13px;color:var(--muted);margin-top:3px}
.steg-result .summary{background:#f2f6f6}
.steg-result .guide{margin:12px 0 0;padding:11px 14px;border-left:3px solid #22675b;background:#f3f8f7;font-size:14px}
.steg-result .guide p{margin:3px 0;color:#26434a}
.steg-result .scroll{overflow-x:auto}
.steg-result .error{border-left:4px solid #aa6424;background:#f9f1e7;padding:14px 16px}
.steg-result .pair{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-bottom:14px}
.steg-result .case{background:#f3f7f7;border:1px solid var(--edge);padding:14px 18px;border-radius:10px}
.steg-result .case strong{display:block;margin:6px 0;font-size:19px}
.steg-result .case b{font-size:14px;letter-spacing:.03em}
.steg-result .case em{font-style:normal;font-variant-numeric:tabular-nums}
.steg-result .decision{padding:9px 13px;background:#f3f7f7;border-radius:6px;margin-bottom:10px}
.steg-result .decision span{display:inline-block;color:#405864;font-size:14px;margin-left:8px}
@media(max-width:650px){.steg-result .pair{grid-template-columns:1fr;gap:7px}
.steg-result .decision span{display:block;margin:3px 0}.steg-result .case strong{font-size:16px}
.steg-result .scroll tbody,.steg-result .scroll table{display:block}
.steg-result .scroll thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
.steg-result .scroll tr{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--edge);padding:8px}
.steg-result .scroll td{border:0;padding:3px;text-align:left;white-space:normal;overflow-wrap:anywhere}
.steg-result .scroll td:nth-child(-n+2){grid-column:1/-1}
.steg-result .scroll td:before{content:attr(data-label);display:block;font-size:12px;color:#425967}}
@media(max-width:620px){.steg-result table{font-size:13px}.steg-result td,.steg-result th{padding:7px 5px}}
"""


def number(v):
    return "–" if v is None or v == "" else f"{float(v):.6f}".replace(".", ",")


def guidance(rows, profile):
    """Поясняем ограничения отдельных ответов, не вводя дополнительного детектора."""
    first = rows[0]
    answers = {r["Результат"] for r in rows}
    if YES in answers and NO in answers:
        summary = "Методы расходятся. Сопоставьте каждый показатель с его порогом. Голосование по строкам не предусмотрено."
    elif YES in answers:
        summary = "Есть основание для дополнительной проверки. Срабатывание само по себе не доказывает наличие сообщения."
    elif NO in answers:
        summary = "Сработавших методов нет. Отрицательный результат не исключает вложения."
    else:
        summary = "Нет численных решений. Причины приведены в таблице."
    notes = [summary]
    cnn = next((r for r in rows if r["Метод"] == CNN and r["Результат"] in (YES, NO)), None)
    if cnn:
        w, h = first["Ширина"], first["Высота"]
        if w > 128 or h > 128:
            x, y = min(w, 128), min(h, 128)
            percent = f"{100*x*y/(w*h):.3f}".replace(".", ",")
            notes.append(f"Исходная сеть проверила центр {x} × {y} пикселей ({percent} % площади). "
                         "За пределами этого участка её ответ неприменим.")
        if profile == "program":
            notes.append("При штатном пороге сеть отметила 1 042 из 1 600 чистых файлов учебной выборки. "
                         "Её показатель не является вероятностью вложения.")
    if profile == "rgb":
        notes.append("Первая строка относится ко всему кадру. Для RS и исходной сети использованы пороги цветного опыта.")
    if profile in ("advanced", "research"):
        if rows[-1]["Результат"] in (YES, NO):
            notes.append("Первая строка показывает итог режима. "
                         "У каждого метода свой порог. Значения не показывают вероятность или длину вложения.")
        if profile == "research":
            notes.append("Используются веса этапа 9. Для сопоставления повторите проверку в режиме «Гибрид по формату».")
        if first["Формат"] == "JPEG":
            notes.append("Сеть обучалась на серых JPEG 192 × 192. Отдельно проверены цветные кадры 4:2:0. "
                         "При малой доле изменений возможны пропуски.")
        else:
            notes.append("Результат зависит от происхождения RGB. Масштабирование и повторное сжатие "
                         "могут изменить решение. Уточните историю обработки снимка.")
    if any(r.get("Оценка доли") is not None for r in rows):
        notes.append("Оценки доли рассчитаны в предположении замены младшего бита. По ним нельзя точно определить длину сообщения.")
    return '<div class="guide">' + "".join("<p>" + escape(t) + "</p>" for t in notes) + "</div>"


def markup(rows, profile="program", *, example=None):
    first = rows[0]
    details = [str(first["Файл"])]
    if first["Формат"]:
        details.append(str(first["Формат"]))
    if first["Ширина"] and first["Высота"]:
        details.append(f"{first['Ширина']} × {first['Высота']} пикселей")
    details.append(PROFILE_NAMES[profile])
    heading = '<h2>Результаты проверки</h2><p class="file">' + escape(" · ".join(details)) + "</p>"
    # Только встроенные кадры. Загруженные файлы в HTML не включаем.
    if profile in ("advanced", "research") and example and first["Формат"] in ("PNG", "JPEG"):
        mime = first["Формат"].lower()
        pixels = base64.b64encode(example).decode("ascii")
        caption = ("Учебное вложение. Замена младшего бита, доля записи 10 % цветовых компонент"
                   if first["Файл"] == "RGB_10.png" else "Контрольный снимок без учебного вложения")
        heading = (f'<div class="sample"><img src="data:image/{mime};base64,{pixels}" '
                   'alt="Учебный снимок собаки"><div>' + heading +
                   f'<small>{caption}</small></div></div>')
    title = '<section class="steg-result">' + heading
    if first["Метод"] in ("Проверка чтения", "Проверка режима"):
        return f'<style>{STYLE}</style>{title}<div class="error"><b>{escape(first["Результат"])}</b><br>{escape(first["Причина"])}</div></section>'
    if profile in ("advanced", "research") and rows[-1]["Результат"] in (YES, NO):
        title += '<div class="decision">' + verdict(rows[-1]) + '</div>'
    body = []
    # В отчёте этапа 6 третья строка — гибрид. В интерфейсе выводим её первой.
    grouped = {rows[-1]["Метод"]} if profile in ("advanced", "research") else {STATS, JOINT}
    for r in sorted(rows, key=lambda row: row["Метод"] not in grouped):
        method = r["Метод"]
        state = r["Результат"]
        status = "yes" if state == YES else "no" if state == NO else "na"
        note = ""
        if r["Причина"]:
            note = "<small>"+escape(r["Причина"])+"</small>"
        if r["Оценка доли"] is not None:
            note += "<small>Оценка доли: "+number(r["Оценка доли"])+" "+escape(r["Единица"])+"</small>"
        style = ' class="summary"' if method in grouped else ""
        body.append(f'<tr{style}><td>{escape(method)}</td><td><span class="flag {status}">{escape(state)}</span>{note}</td>'
                    f'<td class="num" data-label="Показатель">{number(r["Показатель"])}</td><td class="num" data-label="Порог">{number(r["Порог"])}</td></tr>')
    head = '<div class="scroll"><table><thead><tr><th>Метод</th><th>Решение</th><th class="num">Показатель</th><th class="num">Порог</th></tr></thead><tbody>'
    return (f'<style>{STYLE}</style>'+title+head+"".join(body)+"</tbody></table></div>"
            +guidance(rows, profile)+"</section>")



def verdict(row):
    state = row["Результат"]
    css = "yes" if state == YES else "no"
    delta = row["Показатель"] - row["Порог"]
    distance = ("выше порога на " if delta > 0 else "ниже порога на ") + number(abs(delta))
    if abs(delta) < 0.0000005:
        distance = "равен порогу" if not delta else ("чуть выше порога" if delta > 0 else "чуть ниже порога")
    return (f'<strong class="{css}">{escape(state)}</strong>'
            f'<span>Гибрид · {number(row["Показатель"])} · {distance}</span>')


def compare_examples(analyzer):
    """Сравнение доступно только для двух встроенных снимков N3342."""
    rows, cards = [], []
    for key, label in (("rgb","Контроль"), ("modified","Запись в 10 % компонент")):
        group = analyzer.analyze(ADVANCED_DEMOS[key])
        if len(group) != 3 or group[-1]["Результат"] not in (YES,NO):
            raise ValueError("Сравнение недоступно. Проверьте каждый пример отдельно.")
        rows.extend(group)
        cards.append(f'<div class="case"><b>{label} · {escape(group[0]["Файл"])}</b>'
                     + verdict(group[-1]) + '</div>')
    if rows[2]["Порог"] != rows[5]["Порог"]:
        raise ValueError("Различаются пороги гибрида.")
    body = []
    for i in (2,0,1):
        a,b = rows[i],rows[3+i]
        def cell(row):
            return (f'{number(row["Показатель"])}'
                    f'<small>{escape(row["Результат"])}</small>')
        body.append(f'<tr><td>{escape(a["Метод"])}</td>'
                    f'<td data-label="Порог">{number(a["Порог"])}</td>'
                    f'<td data-label="Контроль">{cell(a)}</td>'
                    f'<td data-label="Запись 10 %">{cell(b)}</td></tr>')
    profile_label = escape(PROFILE_NAMES[analyzer.profile])
    html = (f'<style>{STYLE}</style><section class="steg-result"><h2>Результаты сравнения RGB</h2>'
            f'<p class="file">Одна сцена N3342 · {profile_label} · Замена младшего бита</p>'
            '<div class="pair">' + "".join(cards) + '</div>'
            '<div class="scroll"><table><thead><tr><th>Метод</th><th>Порог</th>'
            '<th>Контроль</th><th>Запись 10 %</th></tr></thead><tbody>'
            + "".join(body) + '</tbody></table></div>'
            '<div class="guide">Сравнивайте значения внутри одной строки. Решение принимается при достижении порога. '
            'Доля записи известна из условия опыта. По оценке гибрида нельзя определить длину сообщения.</div></section>')
    return rows, html
