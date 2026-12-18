"""Автономная страница для показа в Windows. Стандартный сервер слушает только 127.0.0.1."""
import argparse
import base64
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from analysis_service import APP, Analyzer, analyze_upload, csv_bytes
from profiles import RESEARCH_HELP, ADVANCED_DEMOS, ADVANCED_HELP, EXPLANATION, PROFILE_NAMES, RGB_DEMO, RGB_HELP
from result_view import compare_examples, markup
from stegoanalyzer import MAX_BYTES

DEMO = APP / "Этап_4/Расширенная_проверка/Выборка/Набор/test/4229895c7974d510.jpg"
PAGE = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Стегоанализатор</title><style>
*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#132d3a;font:16px/1.42 'Segoe UI',Arial,sans-serif}
main{max-width:1080px;margin:18px auto;padding:0 22px 30px}
header,.bar,.line,.actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.bar{justify-content:space-between}header{margin-bottom:14px}
header span{font-size:14px;color:#315766}header span:before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:#16705d;margin-right:7px}
h1{margin:0;font-size:29px;letter-spacing:-.65px}p{margin:0;color:#405566}
fieldset,#out:not(:empty){min-width:0;margin:0;padding:17px 22px;border:1px solid #cedbe0;border-radius:12px;background:white}
label{font-weight:600}select,input,button,a{font:inherit;max-width:100%}
select,button,a,input::file-selector-button{background:white;border:1px solid #adc1c8;border-radius:6px;padding:8px 12px;color:#1b4653}
button,a,input::file-selector-button{font:600 14px 'Segoe UI',Arial,sans-serif;cursor:pointer;text-decoration:none}
button:hover,a:hover,input::file-selector-button:hover{background:#e6f3f2;border-color:#236b65}
:focus-visible{outline:3px solid #1078ad;outline-offset:3px}
button:disabled{opacity:.55;cursor:default}#run,#pair,#save{background:#155e58;color:white;border-color:#155e58}
#run:hover,#pair:hover,#save:hover{background:#104c47}#guide{color:#345a66;font-size:14px}
[hidden]{display:none!important}#help,#advancedhelp,#rgbhelp{font-size:14px;margin:10px 0}
#examplebar{border-top:1px solid #dde6eb;padding-top:12px;margin-top:12px}
input{font-size:14px;flex:1;min-width:160px}input::file-selector-button{margin-right:9px}
.actions{margin-top:12px}#status{overflow-wrap:anywhere;color:#385661}
.bar{margin:10px 0}#out .steg-result{padding-top:0}
#status{flex:1 1 260px}#status.notice{background:#fff6df;border-left:4px solid #a65b12;padding:9px 12px;color:#663b10}
#retry{background:#155e58;color:#fff}#retry:disabled{opacity:.7}#cancel{color:#884020}
@media(max-width:700px){main{margin:10px auto;padding:0 9px}fieldset,#out:not(:empty){padding:13px}h1{font-size:24px}
header{gap:2px}header span,#guide{font-size:13px}label[for=image]{width:100%}
#examplebar{display:grid;grid-template-columns:1fr 1fr;gap:6px}#examplebar button{padding:9px 4px;height:100%}
#examplebar label{grid-column:1/-1}#examplebar button:only-of-type{grid-column:1/-1}}
</style><main><header><h1>Стегоанализатор</h1><span>Локальная проверка · BMP, PNG, JPEG</span></header>
<fieldset id="controls"><div class="line"><label for="profile">Режим анализа</label>
<select id="profile">PROFILE_OPTIONS</select><span id="guide">Для показа выберите «Гибрид по формату» → «Сравнить два RGB»</span></div>
<p id="help" hidden>PROFILE_HELP</p><p id="rgbhelp" hidden style="color:#864318">RGB_HELP</p>
<p id="advancedhelp" hidden></p><span hidden id="oldhelp">ADVANCED_HELP</span><span hidden id="researchhelp">RESEARCH_HELP</span>
<div id="examplebar" class="line"><label for="demo">Учебные примеры</label>
<button id="pair" hidden>Сравнить два RGB</button><button id="demo">Открыть учебный пример</button>
<button id="modified" hidden>RGB с вложением 10 %</button><button id="jpegdemo" hidden>Пример JPEG</button></div>
<div class="actions"><label for="image">Свой файл до 64 МиБ · PNG без анимации</label>
<input type="file" id="image" accept=".bmp,.png,.jpg,.jpeg"><button id="run" disabled>Проверить файл</button></div>
</fieldset><div class="bar"><div role="status" id="status"></div>
<button id="cancel" type="button" hidden>Отменить ожидание</button>
<button id="retry" type="button" hidden>Повторить проверку</button>
<a id="save" download="результат_проверки.csv" hidden>Скачать CSV</a></div>
<div id="out"></div></main>
<script>
const el=id=>document.getElementById(id);
const WAIT_MS=75000;
let active=null, previous=null, cooldown=null, availableAt=0;

function reset(){
 clearTimeout(cooldown);
 previous=null;
 el("retry").hidden=true;
 el("out").replaceChildren();
 el("save").hidden=true;
 el("save").removeAttribute("href");
 el("status").textContent="";
 el("status").className="";
}
function finish(job){
 if(active!==job)return;
 clearTimeout(job.deadline);
 clearTimeout(job.hint);
 active=null;
 el("controls").disabled=false;
 el("cancel").hidden=true;
 el("out").removeAttribute("aria-busy");
}
function updateRetry(){
 if(!previous)return;
 const remaining=Math.ceil((availableAt-Date.now())/1000);
 el("retry").disabled=remaining>0;
 el("retry").textContent=remaining>0?"Повтор через "+remaining+" с":"Повторить проверку";
 if(remaining>0)cooldown=setTimeout(updateRetry,250);
}
function failed(job,message,canRetry=true,delay=0){
 if(active!==job)return;
 finish(job);
 reset();
 el("status").className="notice";
 el("status").textContent=message;
 if(canRetry){
   previous=job.input;
   availableAt=Math.max(availableAt,Date.now()+delay);
   el("retry").hidden=false;
   updateRetry();
 }
}
function stop(job,timeout){
 if(active!==job)return;
 job.controller.abort();
 failed(job,(timeout?"За 75 с ответа нет.":"Ожидание отменено.")+
   " Расчёт на компьютере может продолжаться. При необходимости повторите проверку.");
}
function retryDelay(header){
 if(!header)return 0;
 const seconds=Number(header);
 const ms=Number.isFinite(seconds)?seconds*1000:Date.parse(header)-Date.now();
 return Number.isFinite(ms)?Math.max(0,ms):0;
}
el("cancel").onclick=()=>{if(active)stop(active,false);};
el("retry").onclick=()=>{if(previous)analyze(previous);};
el("image").onchange=()=>{reset();el("run").disabled=!el("image").files.length;};
function updateProfile(){
 reset();const profile=el("profile").value;
 const paired=["advanced","research"].includes(profile);
 el("advancedhelp").textContent=profile==="research"?el("researchhelp").textContent:el("oldhelp").textContent;
 el("pair").hidden=!paired;el("guide").hidden=profile!=="program";
 el("help").hidden=profile!=="val10";
 el("rgbhelp").hidden=profile!=="rgb";
 el("advancedhelp").hidden=el("modified").hidden=el("jpegdemo").hidden=!paired;
 el("demo").textContent=paired?"Пример RGB":"Открыть учебный пример";
}
el("profile").onchange=updateProfile;updateProfile();
async function analyze(input){
 if(active)return;
 const {demo,file,profile}=input;
 reset();
 if(!demo&&!file)return;
 if(!demo&&file.size>64*1024*1024){el("status").textContent="Размер файла превышает 64 МиБ.";return;}
 const job={input,controller:new AbortController()};
 active=job;
 if(Date.now()<availableAt){
   failed(job,"Сервер занят. Дождитесь разрешённого времени повтора.");
   return;
 }
 el("controls").disabled=true;
 el("cancel").hidden=false;
 el("out").setAttribute("aria-busy","true");
 el("status").textContent="Идёт проверка. Ожидаем ответ локального сервера…";
 job.hint=setTimeout(()=>{
   if(active===job)el("status").textContent="Ожидаем ответ. Первый запуск модели или проверка крупного файла могут занять время.";
 },5000);
 job.deadline=setTimeout(()=>stop(job,true),WAIT_MS);
 let received=false;
 try{
   const path=(demo?"/demo?example="+demo+"&":"/check?name="+encodeURIComponent(file.name)+"&")+"profile="+profile;
   const reply=await fetch(path,{method:"POST",body:demo?null:file,signal:job.controller.signal,
                              headers:{"Content-Type":"application/octet-stream"}});
   if(active!==job)return;
   received=true;
   if(!reply.ok){
     const reason=(await reply.text()).trim();
     if(reply.status===503){
       const delay=retryDelay(reply.headers.get("Retry-After"));
       failed(job,reason?"Места анализа заняты (503). "+reason:
          "Все соединения заняты (503). Подождите и повторите проверку.",true,delay);
     }else if(reply.status===408){
       failed(job,"Истекло время передачи файла (408). Попробуйте отправить файл ещё раз.");
     }else if(reply.status>=500){
       failed(job,"Сервер не завершил анализ ("+reply.status+"). "+(reason||"Повторите проверку."));
     }else{
       failed(job,"Запрос отклонён ("+reply.status+"). "+(reason||"Проверьте файл и режим."),false);
     }
     return;
   }
   const data=await reply.json();
   if(active!==job)return;
   if(!data||typeof data.html!=="string"||!data.html.trim()||typeof data.csv!=="string"||
      !data.csv||!Number.isInteger(data.rows)||data.rows<1||!atob(data.csv))throw new Error();
   el("out").innerHTML=data.html;
   el("save").download="результат_"+profile+".csv";
   el("save").href="data:text/csv;base64,"+data.csv;
   el("save").hidden=false;
   el("status").textContent=(demo==="pair"?"Сравнение готово · 2 файла":"Проверка завершена")+" · строк CSV "+data.rows;
   finish(job);
 }catch(err){
   failed(job,received?"Не удалось прочитать ответ сервера. Повторите проверку.":
     "Нет связи с локальным сервером. Проверьте, что окно программы открыто. Если сервер остановлен, снова запустите START.cmd и откройте новую страницу.");
 }
}
function begin(demo){
 analyze({demo,file:demo?null:el("image").files[0],profile:el("profile").value});
}
el("pair").onclick=()=>begin("pair");el("run").onclick=()=>begin(false);el("demo").onclick=()=>begin("rgb");el("modified").onclick=()=>begin("modified");el("jpegdemo").onclick=()=>begin("jpeg");</script></html>"""
PAGE = (PAGE.replace("PROFILE_OPTIONS", "".join(
    f'<option value="{key}">{escape(label)}</option>' for key, label in PROFILE_NAMES.items()))
    .replace("PROFILE_HELP", escape(EXPLANATION)).replace("RGB_HELP", escape(RGB_HELP))
    .replace("ADVANCED_HELP", escape(ADVANCED_HELP)).replace("RESEARCH_HELP", escape(RESEARCH_HELP)))


def configure_runtime():
    # Выполняется перед первым ленивым импортом PyTorch в процессе сервера.
    # Освобождаем процессор в ожидании работы, сохраняя явную настройку пользователя.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


MAX_CONNECTIONS = 8
MAX_ANALYSES = 2
QUEUE_TIMEOUT = 30


class ThreadingHTTPServer(_ThreadingHTTPServer):
    """Не создаём больше восьми потоков для соединений с локальной страницей."""

    # Очередь ОС для новых соединений, включая следующую волну клиентов.
    # Число рабочих потоков и мест анализа по-прежнему ограничено отдельно.
    request_queue_size = 2 * MAX_CONNECTIONS

    def __init__(self, *args, **kwargs):
        self.clients = BoundedSemaphore(MAX_CONNECTIONS)
        # Повторно используем потоки, чтобы библиотеки вычислений не держали
        # отдельные рабочие группы после каждого короткого HTTP-запроса.
        self.workers = ThreadPoolExecutor(MAX_CONNECTIONS, thread_name_prefix="stego-http")
        super().__init__(*args, **kwargs)

    def server_close(self):
        super().server_close()
        self.workers.shutdown()

    def process_request(self, request, client_address):
        if not self.clients.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\n\r\n")
                # Дать клиенту прочитать 503 до закрытия сокета с непрочитанным
                # запросом. Одна порция, без разбора файла и без нового потока.
                request.shutdown(socket.SHUT_WR)
                request.settimeout(0.05)
                request.recv(65536)
            except (ConnectionError, TimeoutError):
                return
            finally:
                self.shutdown_request(request)
            return
        try:
            self.workers.submit(self.process_request_thread, request, client_address)
        except Exception:
            self.clients.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.clients.release()


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    slots = BoundedSemaphore(MAX_ANALYSES)

    def reply(self, status, mime, content):
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            # Пользователь мог отменить ожидание, пока выполнялся расчёт.
            self.close_connection = True

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        else:
            self.send_error(404)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin") != origin or self.headers.get("Host") != urlsplit(origin).netloc:
            self.send_error(403)
            return
        route = urlsplit(self.path)
        if route.path not in ("/check", "/demo"):
            self.send_error(404)
            return
        params = parse_qs(route.query)
        profile = params.get("profile", ["program"])[0]
        if profile not in PROFILE_NAMES:
            self.reply(400, "text/plain; charset=utf-8", "Неизвестный режим.".encode())
            return
        if ("Transfer-Encoding" in self.headers or
                (hasattr(self.headers, "get_all") and len(self.headers.get_all("Content-Length", [])) > 1)):
            self.reply(400, "text/plain; charset=utf-8", "Нужна однозначная длина запроса.".encode())
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = -1
        if size < 0 or size > MAX_BYTES:
            self.reply(413, "text/plain; charset=utf-8", "Недопустимый размер файла.".encode())
            return
        # Место резервируется до чтения тела запроса и загрузки модели.
        if not self.slots.acquire(timeout=QUEUE_TIMEOUT):
            self.reply(503, "text/plain; charset=utf-8", "Сервер занят. Повторите проверку.".encode())
            return
        try:
            self.analyze_request(route, params, profile, size)
        finally:
            self.slots.release()

    def analyze_request(self, route, params, profile, size):
        try:
            if route.path == "/demo":
                if params.get("example") == ["pair"]:
                    if profile not in ("advanced", "research"):
                        raise ValueError("Выберите гибрид по формату или новые модели.")
                    rows, html = compare_examples(Analyzer(profile=profile))
                    result = dict(rows=len(rows),html=html,csv=base64.b64encode(csv_bytes(rows)).decode("ascii"))
                    self.reply(200, "application/json; charset=utf-8", json.dumps(result,ensure_ascii=False).encode())
                    return
                example = RGB_DEMO if profile == "rgb" else DEMO
                if profile in ("advanced", "research"):
                    example = ADVANCED_DEMOS.get(params.get("example", ["rgb"])[0])
                    if example is None:
                        self.reply(400, "text/plain; charset=utf-8", "Неизвестный пример.".encode())
                        return
                name, data = example.name, example.read_bytes()
            else:
                name = params.get("name", [""])[0]
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("Файл получен не полностью.")
            rows = analyze_upload(name, data, Analyzer(profile=profile))
            preview = data if route.path == "/demo" and profile in ("advanced", "research") else None
            result = dict(rows=len(rows),html=markup(rows, profile, example=preview),
                          csv=base64.b64encode(csv_bytes(rows)).decode("ascii"))
            self.reply(200, "application/json; charset=utf-8", json.dumps(result,ensure_ascii=False).encode())
        except ValueError as err:
            self.reply(400, "text/plain; charset=utf-8", str(err).encode("utf-8"))
        except TimeoutError:
            self.reply(408, "text/plain; charset=utf-8", "Загрузка прервана по тайм-ауту.".encode())
        except OSError:
            self.reply(500, "text/plain; charset=utf-8", "Не удалось прочитать файл или создать временную копию.".encode())


if __name__ == "__main__":
    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--open", action="store_true", help="Открыть страницу в браузере")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

