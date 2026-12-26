"""A local page for a person to check the handwriting answer key against the pictures.

    python scripts/check_key.py --name "Your Name"      # then open http://127.0.0.1:8123

Shows each frame beside its key, formulas drawn as formulas, lines the two drafts disagree on marked.
Fix what is wrong and press "Correct as shown" (Ctrl+Enter). Each press saves to eval/keys/hand_key.json
at once, with your name in `checked_by`, so you can stop at any point. Frames nobody has checked stay
marked as unchecked in every table. Reader output is never shown here: the key must not be nudged by it.
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY, LEC, VENDOR = ROOT / "eval" / "keys" / "hand_key.json", ROOT / "data" / "lectures", ROOT / "web" / "vendor"
PAGE = r"""<!doctype html><meta charset=utf-8><title>Check the handwriting key</title>
<link rel=stylesheet href=/vendor/katex/katex.min.css><script src=/vendor/katex/katex.min.js></script>
<style>
body{font:17px/1.5 Georgia,serif;margin:0;background:#F6F3EA;color:#1B1B18}
header{position:sticky;top:0;background:#F6F3EA;padding:12px 20px;border-bottom:1px solid #D9D4C5;display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:20px;padding:16px 20px}
@media(max-width:900px){main{grid-template-columns:1fr}}
img{width:100%;border:1px solid #D9D4C5} textarea{width:100%;box-sizing:border-box;font:14px/1.45 monospace;padding:8px}
.l{padding:3px 6px;border-bottom:1px solid #D9D4C5;overflow-x:auto}.d{background:#FFE94A}
button{font:inherit;padding:8px 14px;border:1px solid #1B1B18;background:#1B1B18;color:#F6F3EA;cursor:pointer}
button.q{background:none;color:inherit}label{display:block;margin:12px 0 4px;color:#5E5B52}
</style><header><b>Check the handwriting key</b><span id=n></span><span id=w></span><button id=ok>Correct as shown (Ctrl+Enter)</button> <button class=q id=prev>Back</button> <button class=q id=next>Skip</button></header>
<main><div><img id=i><p>Yellow = the two drafts differ here, so look closely. Leave <code>[hidden]</code> where a hand,
person or the edge covers the writing. Copy the lecturer's own mistakes as they are.</p></div>
<div><div id=v></div><label>Lines, one per written line (mathematics between $ signs)</label><textarea id=t rows=11></textarea>
<label>Labels inside drawings, one per line</label><textarea id=b rows=4></textarea></div></main>
<script>
let F=[],at=0;const $=x=>document.getElementById(x),sq=s=>s.replace(/\s|\\(left|right|d(?=frac))/g,'');
// Text with $...$ parts drawn by KaTeX; anything KaTeX cannot draw is shown as typed.
function draw(el,s){el.textContent='';s.split(/(\$[^$]+\$)/).forEach(p=>{const e=document.createElement('span');
 if(/^\$.+\$$/.test(p)){try{katex.render(p.slice(1,-1).replace(/\[hidden\]/g,'\\text{[hidden]}'),e,{throwOnError:true})}catch(_){e.textContent=p}}
 else e.textContent=p;el.append(e)})}
function view(){const other=new Set(F[at].other.map(sq));$('v').textContent='';
 for(const s of [...$('t').value.split('\n'),...$('b').value.split('\n')].filter(x=>x.trim())){
  const e=document.createElement('div');e.className='l'+(other.has(sq(s))?'':' d');draw(e,s);$('v').append(e)}}
function show(){const f=F[at];$('i').src='/frame/'+f.lec+'/'+f.file;$('t').value=f.lines.join('\n');$('b').value=f.labels.join('\n');
 $('w').textContent=f.lec+' #'+f.idx+(f.checked_by?' — checked by '+f.checked_by:' — not checked');
 $('n').textContent=F.filter(x=>x.checked_by).length+' of '+F.length+' checked';view()}
const go=d=>{at=(at+d+F.length)%F.length;show()};
$('t').oninput=$('b').oninput=view;$('next').onclick=()=>go(1);$('prev').onclick=()=>go(-1);
$('ok').onclick=async()=>{const f=F[at],L=x=>$(x).value.split('\n').map(s=>s.trim()).filter(Boolean);
 const r=await fetch('/save',{method:'POST',body:JSON.stringify({sha:f.image_sha256,lines:L('t'),labels:L('b')})});
 if(!r.ok){alert('Not saved: '+await r.text());return}Object.assign(f,await r.json());go(1)};
onkeydown=e=>{if(e.ctrlKey&&e.key=='Enter')$('ok').click()};
fetch('/key').then(r=>r.json()).then(x=>{F=x;at=Math.max(0,F.findIndex(f=>!f.checked_by));show()});
</script>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="saved in checked_by")
    ap.add_argument("--port", type=int, default=8123)
    a = ap.parse_args()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.send(PAGE.encode(), "text/html; charset=utf-8")
            if path == "/key":  # least agreed first: that is where a person's time matters most
                rows = sorted(json.loads(KEY.read_text())["frames"], key=lambda f: f["agreement"])
                out = []
                for f in rows:
                    second = list(f["drafts"].values())[1]
                    out.append({k: f[k] for k in ("lec", "idx", "file", "image_sha256", "lines", "labels", "checked_by")}
                               | {"other": second["lines"] + second["labels"]})
                return self.send(json.dumps(out).encode(), "application/json")
            for prefix, base in (("/frame/", LEC), ("/vendor/", VENDOR)):
                if path.startswith(prefix):
                    f = (base / path[len(prefix):]).resolve()
                    if base.resolve() in f.parents and f.is_file():  # never outside the two folders
                        kind = {".jpg": "image/jpeg", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}
                        return self.send(f.read_bytes(), kind.get(f.suffix, "application/octet-stream"))
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            new = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            d = json.loads(KEY.read_text())
            f = next((f for f in d["frames"] if f["image_sha256"] == new["sha"]), None)
            if self.path != "/save" or f is None:
                return self.send(b"unknown frame", "text/plain", 400)
            f.update(lines=new["lines"], labels=new["labels"], checked_by=a.name)
            tmp = KEY.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1))
            tmp.replace(KEY)
            self.send(json.dumps({k: f[k] for k in ("lines", "labels", "checked_by")}).encode(), "application/json")

    print(f"Open http://127.0.0.1:{a.port}  (Ctrl+C to stop; every frame is saved as you go)")
    try:
        ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
    except KeyboardInterrupt:
        sys.exit()


if __name__ == "__main__":
    main()
