"""Small browser UI for the class screen share. It is an MCP client, like demo.py.

Run:  python ui.py            (full manual, TF-IDF)
      python ui.py --dense --sample
The page calls the same two MCP tools on server.py: search_handbook and ask_handbook.
"""
import argparse
import asyncio
import json
import os
import sys
import threading
import time
import webbrowser
from concurrent.futures import Future
from functools import lru_cache
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Each button (search / ask) -> the name of the MCP tool it calls. INFO holds what the
# server reported at startup; the page shows it in the dark top bar.
TOOLS = {"search": "search_handbook", "ask": "ask_handbook"}
INFO = {}


# cover_png() -> render page 1 of the manual as a picture for the 'Knowledge source'

# panel. Decoration only; lru_cache keeps it in memory so the PDF is rendered once. 
@lru_cache(maxsize=1)
def cover_png():
    """Page 1 of the manual, shown only as a picture of the source document. Retrieval never uses it."""
    import pymupdf
    from manual import MANUAL
    with pymupdf.open(MANUAL) as doc:
        return doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("png")

# PAGE -> the whole web page (HTML, CSS and JavaScript) as one string. The browser runs
# it.
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jeep Manual RAG</title>
<style>
:root{--bg:#f5f2ea;--card:#fffdf8;--ink:#1c2632;--mute:#5a6575;--line:#e2dbcb;--teal:#0f766e;--teal-bg:#e1f3f0;
--indigo:#4338ca;--indigo-bg:#eae9fb;--ok:#166534;--ok-bg:#e2f4e7;--warn:#a8540a;--warn-bg:#fcefd6;--bad:#9f1239;--bad-bg:#fce6eb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,sans-serif;font-size:17px;line-height:1.6}
.wrap{max-width:980px;margin:0 auto;padding:0 20px}
header{background:var(--ink);color:#fff;padding:14px 0}
header .wrap{display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;justify-content:space-between}
header h1{font-size:21px;margin:0;font-weight:700}
.conn{display:flex;flex-wrap:wrap;gap:6px;font-size:13.5px}
.conn span{border:1px solid rgba(255,255,255,.35);border-radius:999px;padding:1px 10px;white-space:nowrap}
.conn .dot::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:#f0b429;margin-right:6px}
.conn .dot.on::before{background:#4ade80}
main{padding:26px 0 70px}
form{display:flex;flex-wrap:wrap;gap:10px}
input[type=text]{flex:1 1 380px;font:inherit;font-size:19px;padding:12px 16px;border:2px solid var(--line);border-radius:12px;background:#fff;color:var(--ink)}
input[type=text]:focus{outline:none;border-color:var(--indigo)}
button{font:inherit;cursor:pointer}
.go{border:0;border-radius:12px;padding:12px 22px;font-weight:700;font-size:17px;color:#fff}
.go.search{background:var(--teal)} .go.ask{background:var(--indigo)}
.go:disabled{opacity:.5;cursor:wait}
.go small{display:block;font-weight:400;font-size:12px;opacity:.9}
.ex{display:flex;flex-wrap:wrap;gap:7px;margin:12px 0 0;font-size:14px;align-items:center;color:var(--mute)}
.ex button{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:3px 12px;font-size:14px;color:var(--ink)}
.trace{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:26px 0 12px;font-size:14px}
.step{border-radius:8px;padding:3px 10px;background:#ece6d8;font-weight:600}
.step.mcp{background:var(--indigo-bg);color:var(--indigo)} .step.ret{background:var(--teal-bg);color:var(--teal)}
.step.llm{background:var(--warn-bg);color:var(--warn)} .step.skip{background:transparent;border:1px dashed var(--mute);color:var(--mute);font-weight:400}
.arrow{color:var(--mute)} .time{margin-left:auto;color:var(--mute)}
.answer{background:var(--card);border:2px solid var(--indigo);border-radius:16px;padding:18px 22px;margin-bottom:20px}
.answer.warn{border-color:var(--warn)} .answer.bad{border-color:var(--bad)}
.badge{display:inline-block;border-radius:8px;padding:2px 11px;font-size:13px;font-weight:800;letter-spacing:.04em;background:var(--ok-bg);color:var(--ok)}
.warn .badge{background:var(--warn-bg);color:var(--warn)} .bad .badge{background:var(--bad-bg);color:var(--bad)}
.answer p{font-size:22px;line-height:1.45;margin:10px 0 0}
.cites{margin-top:12px;font-size:14.5px;color:var(--mute)}
.cite{display:inline-block;font-family:Consolas,Menlo,monospace;background:var(--indigo-bg);color:var(--indigo);border-radius:6px;padding:1px 8px;margin-left:6px;font-weight:700;font-size:14px}
h2{font-size:16px;margin:0 0 10px;color:var(--mute);font-weight:700}
.p{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px;margin-bottom:10px}
.p.cited{border:2px solid var(--indigo)}
.phead{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px}
.rank{width:26px;height:26px;border-radius:50%;background:var(--ink);color:#fff;display:grid;place-items:center;font-weight:700;font-size:14px;flex:none}
.pid{font-family:Consolas,Menlo,monospace;font-weight:700;font-size:16px}
.where{color:var(--mute);font-size:14.5px}
.tag{font-size:12px;font-weight:800;background:var(--indigo);color:#fff;border-radius:6px;padding:1px 8px}
.sim{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:14.5px;font-variant-numeric:tabular-nums}
.bar{width:140px;height:10px;border-radius:5px;background:#e9e3d5;overflow:hidden}
.bar i{display:block;height:100%;background:var(--teal)}
.text{margin:10px 0 0;font-size:15.5px;color:#2b3745;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.p.open .text{display:block}
.more{border:0;background:none;color:var(--indigo);font-size:14px;padding:4px 0 0;font-weight:600}
.note{color:var(--mute);font-size:15px}
.err{background:var(--bad-bg);color:var(--bad);border-radius:12px;padding:12px 16px}
.src{display:flex;gap:18px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;margin-bottom:20px}
.src img{width:240px;max-width:42%;border-radius:10px;display:block}
.src b{font-size:13px;letter-spacing:.05em;text-transform:uppercase;color:var(--teal)}
.src p{margin:2px 0 0;font-size:19px;font-weight:700;line-height:1.3}
.src span{display:block;font-size:15px;font-weight:400;color:var(--mute);margin-top:4px}
.spin{display:inline-block;width:16px;height:16px;border:3px solid var(--line);border-top-color:var(--indigo);border-radius:50%;animation:r 1s linear infinite;vertical-align:-3px;margin-right:8px}
@keyframes r{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.spin{animation:none}}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Jeep Gladiator 2023 manual &middot; RAG over MCP</h1>
  <div class="conn" id="conn"><span class="dot">connecting&hellip;</span></div>
</div></header>
<main class="wrap">
  <section class="src">
    <img src="/cover.png" alt="Cover of the 2023 Gladiator owner's manual" onerror="this.remove()">
    <div><b>Knowledge source</b>
      <p>2023 Jeep Gladiator owner's manual<span>Every answer is built from passages of this PDF, and nothing else.</span></p></div>
  </section>
  <form id="f">
    <input type="text" id="q" placeholder="Ask about the Jeep manual&hellip;" autocomplete="off" maxlength="300" aria-label="Question">
    <button class="go search" type="button" data-mode="search">Search<small>passages only</small></button>
    <button class="go ask" type="submit" data-mode="ask">Ask<small>passages + answer</small></button>
  </form>
  <div class="ex">Try:
    <button type="button">How do I activate Uconnect voice recognition?</button>
    <button type="button">How should I charge the wireless speaker?</button>
    <button type="button">What is the capital of France?</button>
  </div>
  <div id="out"></div>
</main>
<script>
(function(){
  var $ = function(id){ return document.getElementById(id); };
  // el(): helper that creates one HTML element with a class and text.
  function el(tag, cls, text){ var e = document.createElement(tag); if(cls) e.className = cls; if(text != null) e.textContent = text; return e; }
  var out = $('out'), q = $('q'), busy = false;

  // On load: ask the server for the MCP connection info and fill the dark top bar.
  fetch('/api/info').then(function(r){ return r.json(); }).then(function(i){
    var c = $('conn'); c.textContent = '';
    c.appendChild(el('span', 'dot on', 'MCP connected'));
    c.appendChild(el('span', '', 'tools: ' + i.tools.join(', ')));
    c.appendChild(el('span', '', i.scope));
    c.appendChild(el('span', '', 'retriever: ' + i.retriever));
    c.appendChild(el('span', '', 'model: ' + i.model));
  }).catch(function(){ $('conn').firstChild.textContent = 'not connected'; });

  Array.prototype.forEach.call(document.querySelectorAll('.ex button'), function(b){
    b.addEventListener('click', function(){ q.value = b.textContent; q.focus(); });
  });

  // trace(): the one-line summary of what happened (tool called, passages found, model used, time).
  function trace(mode, data, secs){
    var t = el('div', 'trace');
    function add(cls, text){ if(t.childNodes.length) t.appendChild(el('span', 'arrow', '→')); t.appendChild(el('span', 'step ' + cls, text)); }
    var n = (data.passages || []).length;
    add('mcp', 'MCP tool: ' + (mode === 'ask' ? 'ask_handbook' : 'search_handbook'));
    add('ret', n + (n === 1 ? ' passage' : ' passages') + ' retrieved');
    if(mode === 'search') add('skip', 'no language model');
    else if(!n) add('skip', 'model not called');
    else if(data.status === 'generated') { add('llm', 'model answered'); add('', 'citations checked'); }
    else if(data.status === 'insufficient_evidence') add('llm', 'model found no supporting passage');
    else add('skip', 'no model answer');
    t.appendChild(el('span', 'time', secs.toFixed(1) + ' s'));
    return t;
  }

  // passage(): draw one passage card: rank, ID, page and column, similarity bar, text, CITED tag.
  function passage(p, i, cited){
    var card = el('div', 'p' + (cited ? ' cited' : '')), head = el('div', 'phead');
    head.appendChild(el('span', 'rank', String(i + 1)));
    head.appendChild(el('span', 'pid', p.id));
    head.appendChild(el('span', 'where', p.section));
    if(cited) head.appendChild(el('span', 'tag', 'CITED'));
    var sim = el('span', 'sim'), bar = el('span', 'bar'), fill = el('i');
    fill.style.width = Math.max(0, Math.min(1, p.score)) * 100 + '%';
    bar.appendChild(fill); sim.appendChild(el('span', '', 'similarity')); sim.appendChild(bar); sim.appendChild(el('b', '', p.score.toFixed(3)));
    head.appendChild(sim); card.appendChild(head);
    card.appendChild(el('p', 'text', p.text));
    var more = el('button', 'more', 'Show full passage'); more.type = 'button';
    more.addEventListener('click', function(){ var o = card.classList.toggle('open'); more.textContent = o ? 'Show less' : 'Show full passage'; });
    card.appendChild(more);
    return card;
  }

  // render(): show a result: the trace line, the answer with its status badge, then the passage cards.
  function render(mode, data, secs){
    out.textContent = '';
    if(data.error){ out.appendChild(el('div', 'trace')); out.appendChild(el('div', 'err', data.error)); return; }
    out.appendChild(trace(mode, data, secs));
    var sources = data.sources || [];
    if(mode === 'ask'){
      var kind = data.status === 'generated' ? '' : (data.status === 'insufficient_evidence' ? ' warn' : ' bad');
      var a = el('div', 'answer' + kind);
      a.appendChild(el('span', 'badge', data.status.replace(/_/g, ' ').toUpperCase()));
      a.appendChild(el('p', '', data.answer));
      if(sources.length){
        var c = el('div', 'cites', 'Cited passages:');
        sources.forEach(function(s){ c.appendChild(el('span', 'cite', s)); });
        a.appendChild(c);
      }
      out.appendChild(a);
    }
    var ps = data.passages || [];
    out.appendChild(el('h2', '', ps.length ? (mode === 'ask' ? 'Evidence given to the model' : 'Retrieved passages') : 'No passage in the manual passed the similarity cutoff.'));
    ps.forEach(function(p, i){ out.appendChild(passage(p, i, sources.indexOf(p.id) >= 0)); });
    if(ps.length) out.appendChild(el('p', 'note', 'Check an answer by opening the PDF page named on the cited passage.'));
  }

  // run(): called by the buttons. Sends the question and the mode to /api/query, then calls render().
  function run(mode){
    var question = q.value.trim();
    if(busy || !question) { q.focus(); return; }
    busy = true;
    Array.prototype.forEach.call(document.querySelectorAll('.go'), function(b){ b.disabled = true; });
    out.textContent = '';
    var w = el('p', 'note'); w.appendChild(el('span', 'spin'));
    w.appendChild(document.createTextNode('Calling ' + (mode === 'ask' ? 'ask_handbook' : 'search_handbook') + ' over MCP… the first call builds the index' + (mode === 'ask' ? ' and loads the model.' : '.')));
    out.appendChild(el('div', 'trace')); out.appendChild(w);
    var t0 = performance.now();
    fetch('/api/query', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode: mode, question: question})})
      .then(function(r){ return r.json(); })
      .then(function(d){ render(mode, d, (performance.now() - t0) / 1000); })
      .catch(function(e){ render(mode, {error: 'The UI server did not answer: ' + e.message}, 0); })
      .then(function(){ busy = false; Array.prototype.forEach.call(document.querySelectorAll('.go'), function(b){ b.disabled = false; }); });
  }
  $('f').addEventListener('submit', function(e){ e.preventDefault(); run('ask'); });
  document.querySelector('.go.search').addEventListener('click', function(){ run('search'); });
})();
</script>
</body>
</html>
"""


# ==============================================================================
# class Handler  ->  the small local web server behind the page
# ------------------------------------------------------------------------------
# DOES: serves the page and passes each question on to the MCP session.
# KEY : no RAG logic here. It is only the link between the browser and the MCP
#       client.
# ==============================================================================
class Handler(BaseHTTPRequestHandler):

    # acts as a reception desk for the app it has different functions 
    loop = None
    queue = None

    # log_message() -> silence the default request log so the terminal stays clean.
    def log_message(self, *args):
        pass

    # reply() -> send one HTTP response (JSON by default) with the right headers.
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # do_GET() -> what the browser can FETCH: the page ('/'), the connection info for the top
    # bar ('/api/info') and the cover picture ('/cover.png').
    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.encode(), "text/html")
        elif self.path == "/api/info":
            self.reply(200, INFO)
        elif self.path == "/cover.png":
            try:
                self.reply(200, cover_png(), "image/png")
            except Exception:  # the picture is decoration; the app works without it
                self.reply(404, {"error": "No cover image"})
        elif self.path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
        else:
            self.reply(404, {"error": "Not found"})

    # do_POST() -> runs when the user clicks SEARCH or ASK.
    def do_POST(self):
        # Only this one address accepts questions.
        if self.path != "/api/query":
            return self.reply(404, {"error": "Not found"})
        try:
            # Read the request: the mode ('search' or 'ask') and the question. Reject anything else.
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)))
            mode, question = body["mode"], body["question"].strip()
            if mode not in TOOLS or not question:
                raise ValueError
        except (ValueError, KeyError, AttributeError, TypeError):
            return self.reply(400, {"error": "Send a mode ('search' or 'ask') and a question."})
        # The MCP session lives on the asyncio loop in the main thread; hand the call over and wait.
        answer = Future()
        self.loop.call_soon_threadsafe(self.queue.put_nowait, (mode, question, answer))
        # Wait here until main() has the MCP result, then send it to the browser.
        self.reply(200, answer.result())


# ==============================================================================
# main()  ->  the MCP CLIENT for the browser UI
# ------------------------------------------------------------------------------
# DOES: starts server.py, connects over MCP, discovers the tools, then calls a
#       tool for every click.
# KEY : the same idea as demo.py. Only the screen is different.
# ==============================================================================
async def main(dense, sample, web, open_browser):
    # Same server launch as demo.py: one MCP server process, reached over stdio.
    script = Path(__file__).resolve().with_name("server.py")
    model = os.environ.get("RAG_MODEL", "qwen2.5:1.5b")
    params = StdioServerParameters(command=sys.executable, args=[str(script)],
                                   env={"RAG_SAMPLE": "1" if sample else "0",
                                        "RAG_RETRIEVER": "dense" if dense else "lexical",
                                        "RAG_MODEL": model})
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=720)) as session:
            # MCP handshake, then KEY LINE: list_tools() asks the server which tools it offers.
            await session.initialize()
            tools = await session.list_tools()
            # Remember what the server said, so the page can show it in the top bar.
            INFO.update(tools=[t.name for t in tools.tools], model=model,
                        scope="4 demo pages" if sample else "full manual body",
                        retriever="MiniLM" if dense else "TF-IDF")
            # Give the web server a way to hand questions to this loop, then start it and open the
            # browser.
            Handler.loop, Handler.queue = asyncio.get_running_loop(), asyncio.Queue()
            threading.Thread(target=web.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{web.server_port}"
            print("MCP connected |", INFO["scope"], "|", INFO["retriever"], "|", ", ".join(INFO["tools"]))
            print(f"UI ready at {url}  (Ctrl+C to stop)", flush=True)
            if open_browser:
                webbrowser.open(url)
            while True:
                # Wait for the next click from the page.
                mode, question, answer = await Handler.queue.get()
                started = time.perf_counter()
                try:
                    # KEY LINE - THE MCP CALL: run search_handbook or ask_handbook on the server.
                    result = await session.call_tool(TOOLS[mode], {"question": question})
                    if result.isError:
                        data = {"error": "Tool error: " + result.content[0].text}
                    else:
                        data = result.structuredContent or json.loads(result.content[0].text)
                except Exception as exc:  # keep the page alive and show what went wrong
                    data = {"error": f"MCP call failed: {exc}"}
                data["seconds"] = round(time.perf_counter() - started, 2)
                # Hand the result back to the waiting web request.
                answer.set_result(data)


# Read the options (--sample, --dense, --port, --no-browser), reserve the port, then run
# main().
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Browser UI for the Jeep manual MCP tools")
    parser.add_argument("--sample", action="store_true", help="Use four demo pages for a fast first run")
    parser.add_argument("--dense", action="store_true", help="Search with local MiniLM embeddings")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()
    try:
        web = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Port {args.port} is busy. Try: python ui.py --port {args.port + 1}")
    try:
        asyncio.run(main(args.dense, args.sample, web, not args.no_browser))
    except KeyboardInterrupt:
        print("Stopped.")
