"""Local single-file web helper for fast, verified hand-labeling of eval/gold_labels.jsonl.

Usage:
  .venv\\Scripts\\python.exe scripts\\label_eval_helper.py
  # Opens http://127.0.0.1:8765 in your browser.
  # Validates every entry live against scripts/02_verify_labels.py before saving.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "eval" / "eval_unlabeled.jsonl"
SANITY_PATH = ROOT / "eval" / "boilerplate_sanity.jsonl"
GOLD_PATH = ROOT / "eval" / "gold_labels.jsonl"


def _load_verifier() -> Any:
    spec = importlib.util.spec_from_file_location("verify_labels", ROOT / "scripts" / "02_verify_labels.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_labels"] = mod
    spec.loader.exec_module(mod)
    return mod


VERIFIER = _load_verifier()


def load_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in (EVAL_PATH, SANITY_PATH):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(json.loads(line))
    return items


def load_gold() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if GOLD_PATH.exists():
        for line in GOLD_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[f"{r['rfc_number']}::{r['pn']}"] = r
    return out


def save_gold(gold_map: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> None:
    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Write in canonical item order for clean diffs
    ordered = []
    for it in items:
        k = f"{it['rfc_number']}::{it['pn']}"
        if k in gold_map:
            ordered.append(gold_map[k])
    tmp = GOLD_PATH.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8")
    tmp.replace(GOLD_PATH)


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NormSpec-4B Gold Labeler</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 20px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
  .pill { background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; font-size: 13px; }
  .pill.eval { border-color: #38bdf8; color: #7dd3fc; }
  .pill.sanity { border-color: #f59e0b; color: #fcd34d; }
  .pill.saved { border-color: #22c55e; color: #86efac; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  .para { font-size: 16px; line-height: 1.65; background: #0b1220; padding: 14px; border-radius: 8px; user-select: text; white-space: pre-wrap; }
  .kw-up { background: #854d0e; color: #fef08a; padding: 1px 4px; border-radius: 4px; font-weight: 700; }
  .kw-lo { background: #1e3a5f; color: #93c5fd; padding: 1px 4px; border-radius: 4px; }
  button { background: #2563eb; color: #fff; border: 0; padding: 7px 13px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600; }
  button:hover { background: #1d4ed8; }
  button.sec { background: #334155; }
  button.sec:hover { background: #475569; }
  button.ok { background: #16a34a; }
  button.ok:hover { background: #15803d; }
  button.warn { background: #b45309; }
  textarea, input, select { width: 100%; box-sizing: border-box; background: #0b1220; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 8px; font-family: ui-monospace, Consolas, monospace; font-size: 13px; }
  .clause { border: 1px solid #334155; border-radius: 8px; padding: 10px; margin-bottom: 10px; background: #0f172a; }
  .row { display: grid; grid-template-columns: 110px 1fr auto; gap: 8px; align-items: center; margin-bottom: 6px; }
  .err { background: #450a0a; border: 1px solid #ef4444; color: #fecaca; padding: 10px; border-radius: 6px; margin-top: 8px; white-space: pre-wrap; font-size: 13px; }
  .good { background: #052e16; border: 1px solid #22c55e; color: #bbf7d0; padding: 10px; border-radius: 6px; margin-top: 8px; font-size: 13px; }
  .muted { color: #94a3b8; font-size: 12px; }
</style>
</head>
<body>
<div class="bar">
  <strong style="font-size:18px;">NormSpec-4B Gold Labeler</strong>
  <span id="prog" class="pill">0 / 0</span>
  <button class="sec" onclick="go(idx-1)">Prev</button>
  <button class="sec" onclick="go(idx+1)">Next</button>
  <button class="sec" onclick="goNextUnlabeled()">Next Unlabeled</button>
  <input id="jump" type="number" min="1" style="width:72px" onchange="go(parseInt(this.value,10)-1)">
  <span class="muted">Shortcuts: Ctrl+Enter = Validate & Save & Next | Select text in paragraph, then click "Use sel"</span>
</div>

<div class="card">
  <div class="bar" id="meta"></div>
  <div id="secTitle" class="muted" style="margin-bottom:8px;"></div>
  <div id="para" class="para"></div>
</div>

<div class="card">
  <div class="bar">
    <button class="ok" onclick="saveEmpty()">Set [] (Non-Normative) & Next</button>
    <button onclick="addClause()">+ Add Clause</button>
    <button class="sec" onclick="validateOnly()">Validate</button>
    <button class="ok" onclick="saveAndNext()">Validate & Save & Next (Ctrl+Enter)</button>
  </div>
  <div id="clauses"></div>
  <div style="margin-top:10px;">
    <div class="muted" style="margin-bottom:4px;">Raw JSON (synced with form above — you can also edit directly):</div>
    <textarea id="raw" rows="6" oninput="syncFromRaw()"></textarea>
  </div>
  <div id="status"></div>
</div>

<script>
const MODS = ["MUST","MUST NOT","REQUIRED","SHALL","SHALL NOT","SHOULD","SHOULD NOT","RECOMMENDED","NOT RECOMMENDED","MAY","OPTIONAL"];
let items = [], gold = {}, idx = 0, clauses = [];

function esc(s){ return s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function highlight(t){
  let h = esc(t);
  h = h.replace(/\b(MUST NOT|MUST|REQUIRED|SHALL NOT|SHALL|SHOULD NOT|SHOULD|NOT RECOMMENDED|RECOMMENDED|MAY|OPTIONAL)\b/g, '<span class="kw-up">$1</span>');
  h = h.replace(/\b(must|shall|should|may|required|recommended|optional)\b/g, '<span class="kw-lo">$1</span>');
  return h;
}
function keyOf(it){ return `${it.rfc_number}::${it.pn}`; }

async function boot(){
  const r = await fetch('/api/state');
  const d = await r.json();
  items = d.items; gold = d.gold;
  const firstUn = items.findIndex(it => !(keyOf(it) in gold));
  go(firstUn >= 0 ? firstUn : 0);
}

function updateProg(){
  const n = Object.keys(gold).length;
  const evalN = items.filter(it => it.split === 'eval' && (keyOf(it) in gold)).length;
  document.getElementById('prog').textContent = `Labeled: ${n}/${items.length} (eval: ${evalN}/120)`;
}

function go(i){
  if(!items.length) return;
  idx = Math.max(0, Math.min(items.length - 1, i));
  document.getElementById('jump').value = idx + 1;
  const it = items[idx];
  const k = keyOf(it);
  const saved = k in gold;
  updateProg();
  document.getElementById('meta').innerHTML = `
    <span class="pill">#${idx+1} / ${items.length}</span>
    <span class="pill ${it.split==='eval'?'eval':'sanity'}">${it.split}</span>
    <span class="pill">RFC ${it.rfc_number} | ${it.pn}</span>
    <span class="pill">bucket: ${it.bucket}</span>
    ${saved ? '<span class="pill saved">SAVED</span>' : ''}
  `;
  document.getElementById('secTitle').textContent = 'Section: ' + (it.section_title || '(none)');
  document.getElementById('para').innerHTML = highlight(it.text);
  document.getElementById('status').innerHTML = '';
  if(saved){
    try { clauses = JSON.parse(gold[k].completion); } catch { clauses = []; }
  } else {
    clauses = [];
  }
  renderClauses();
  syncToRaw();
}

function goNextUnlabeled(){
  for(let step=1; step<=items.length; step++){
    const j = (idx + step) % items.length;
    if(!(keyOf(items[j]) in gold)){ go(j); return; }
  }
  document.getElementById('status').innerHTML = '<div class="good">All items are labeled!</div>';
}

function addClause(){
  clauses.push({quote:"", modality:"MUST", actor:null, condition:null, action:""});
  renderClauses(); syncToRaw();
}
function delClause(ci){ clauses.splice(ci,1); renderClauses(); syncToRaw(); }
function useSel(ci, field){
  const sel = window.getSelection().toString().replace(/\s+/g,' ').trim();
  if(!sel) return;
  clauses[ci][field] = sel;
  renderClauses(); syncToRaw();
}

function renderClauses(){
  const box = document.getElementById('clauses');
  if(!clauses.length){ box.innerHTML = '<div class="muted">No clauses (will save as []). Click "+ Add Clause" for normative paragraphs.</div>'; return; }
  box.innerHTML = clauses.map((c, ci) => `
    <div class="clause">
      <div class="bar" style="margin-bottom:6px;">
        <strong>Clause #${ci+1}</strong>
        <button class="sec" style="margin-left:auto" onclick="delClause(${ci})">Remove</button>
      </div>
      <div class="row">
        <label>modality</label>
        <select onchange="clauses[${ci}].modality=this.value;syncToRaw()">
          ${MODS.map(m => `<option value="${m}" ${c.modality===m?'selected':''}>${m}</option>`).join('')}
        </select>
        <span></span>
      </div>
      ${['quote','actor','condition','action'].map(f => `
        <div class="row">
          <label>${f}</label>
          <input value="${esc(c[f] ?? '')}" placeholder="${(f==='actor'||f==='condition')?'(leave empty for null)':'required verbatim substring'}"
            oninput="clauses[${ci}].${f}=(this.value===''&&('${f}'==='actor'||'${f}'==='condition'))?null:this.value;syncToRaw()">
          <button class="sec" onclick="useSel(${ci},'${f}')">Use sel</button>
        </div>
      `).join('')}
    </div>
  `).join('');
}

function syncToRaw(){
  document.getElementById('raw').value = JSON.stringify(clauses);
}
function syncFromRaw(){
  try {
    const v = JSON.parse(document.getElementById('raw').value);
    if(Array.isArray(v)){ clauses = v; renderClauses(); }
  } catch {}
}

async function postApi(path, body){
  const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  return await r.json();
}

async function validateOnly(){
  const it = items[idx];
  const res = await postApi('/api/validate', {text: it.text, completion: document.getElementById('raw').value});
  document.getElementById('status').innerHTML = res.ok
    ? `<div class="good">VALID (${res.objects.length} clauses)</div>`
    : `<div class="err">ERRORS:\n${res.errors.join('\n')}</div>`;
  return res;
}

async function saveAndNext(){
  const it = items[idx];
  const res = await postApi('/api/save', {rfc_number: it.rfc_number, pn: it.pn, completion: document.getElementById('raw').value});
  if(!res.ok){
    document.getElementById('status').innerHTML = `<div class="err">NOT SAVED:\n${res.errors.join('\n')}</div>`;
    return;
  }
  gold[keyOf(it)] = res.record;
  updateProg();
  goNextUnlabeled();
}

async function saveEmpty(){
  clauses = []; renderClauses(); syncToRaw();
  await saveAndNext();
}

document.addEventListener('keydown', e => {
  if(e.ctrlKey && e.key === 'Enter'){ e.preventDefault(); saveAndNext(); }
});
boot();
</script>
</body>
</html>
"""


def make_handler(items: list[dict[str, Any]], gold_map: dict[str, dict[str, Any]]) -> type[BaseHTTPRequestHandler]:
    by_key = {f"{it['rfc_number']}::{it['pn']}": it for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                payload = json.dumps({"items": items, "gold": gold_map}, ensure_ascii=False).encode("utf-8")
                self._send(200, payload)
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/api/validate":
                v = VERIFIER.verify(data["text"], data["completion"])
                self._send(200, json.dumps({"ok": v.ok, "errors": v.errors, "objects": v.objects}).encode("utf-8"))
            elif self.path == "/api/save":
                k = f"{data['rfc_number']}::{data['pn']}"
                it = by_key[k]
                v = VERIFIER.verify(it["text"], data["completion"])
                if not v.ok:
                    self._send(200, json.dumps({"ok": False, "errors": v.errors}).encode("utf-8"))
                    return
                clean = json.dumps(v.objects, ensure_ascii=False, separators=(",", ":"))
                rec = {
                    "rfc_number": it["rfc_number"],
                    "pn": it["pn"],
                    "section_title": it["section_title"],
                    "text": it["text"],
                    "bucket": it["bucket"],
                    "split": it["split"],
                    "completion": clean,
                }
                gold_map[k] = rec
                save_gold(gold_map, items)
                self._send(200, json.dumps({"ok": True, "record": rec}).encode("utf-8"))
            else:
                self._send(404, b'{"error":"not found"}')

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    items = load_items()
    gold_map = load_gold()
    print(f"Loaded {len(items)} items ({len(gold_map)} already labeled in {GOLD_PATH})")
    srv = HTTPServer(("127.0.0.1", args.port), make_handler(items, gold_map))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Serving NormSpec-4B Gold Labeler at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
