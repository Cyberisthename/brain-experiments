#!/usr/bin/env python3
"""JARVIS-2 local web launcher (does NOT touch chat_rag/web or the production CAD default).
  nice -n 19 python3 /workspace/jarvis/jarvis1_integration/web_server.py   ->  http://127.0.0.1:8099
POST /api/chat {"session": "<id or empty>", "message": "..."} -> {"session", "reply", "diagnostics"}"""
import json, os, sys, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/workspace/jarvis/jarvis2_conversation")
sys.path.insert(0, "/workspace/jarvis/jarvis1_integration")
from n12.live import JarvisN12 as Jarvis
from jarvis2.core import trace_dict
from jarvis1.state import ConversationState

PORT = int(os.environ.get("JARVIS2_PORT", "8099"))
J = Jarvis(shadow_n11=True)
SESS, LOCK = {}, threading.Lock()
PAGE = """<!doctype html><meta charset=utf-8><title>JARVIS-2 + N12</title><style>body{font:15px system-ui;max-width:760px;margin:2em auto}#log div{margin:.4em 0}.u{color:#333}.j{color:#0a5}.d{color:#888;font-size:12px;white-space:pre-wrap}</style>
<h3>JARVIS-2 + NEURON-12 (learns what you tell it, keeps it labelled as user-taught/unverified; N11 shadow)</h3><div id=log></div><form id=f><input id=m style="width:80%" autofocus placeholder="ask anything"><button>send</button> <label><input type=checkbox id=dbg>diagnostics</label></form>
<script>let s='';f.onsubmit=async e=>{e.preventDefault();const t=m.value;if(!t)return;m.value='';log.innerHTML+=`<div class=u>you: ${t}</div>`;
const r=await (await fetch('/api/chat',{method:'POST',body:JSON.stringify({session:s,message:t})})).json();s=r.session;log.innerHTML+=`<div class=j>jarvis: ${r.reply}</div>`;
if(dbg.checked)log.innerHTML+=`<div class=d>${JSON.stringify(r.diagnostics,null,1)}</div>`;window.scrollTo(0,1e9)}</script>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, json.dumps(J.diag))
        self._send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404, "{}")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with LOCK:
                st = SESS.get(body.get("session")) or ConversationState()
                SESS[st.session_id] = st
                J.state = st
                t = J.chat(str(body.get("message", ""))[:500])
            d = trace_dict(t)
            diag = {"intent": t.intent, "status": t.status, "decided_by": t.decided_by, "latency_ms": round(t.latency_ms, 1),
                    "modules": [(c["module"], round(c["latency_ms"], 1), c["ok"]) for c in d["calls"]], "corrections": t.corrections,
                    "context": t.resolution_notes, "n11_shadow": t.shadow_n11}
            self._send(200, json.dumps({"session": st.session_id, "reply": t.response, "diagnostics": diag}, default=str))
        except Exception as e:
            self._send(200, json.dumps({"session": "", "reply": "Sorry, something went wrong on my side.", "diagnostics": {"error": str(e)}}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"JARVIS-2+N12 web on http://127.0.0.1:{PORT}  (load {J.diag['total_load_ms']/1000:.1f}s, errors={J.diag['load_errors'] or 'none'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
