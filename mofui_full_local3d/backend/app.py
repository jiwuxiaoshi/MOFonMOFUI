
import os, sys, json, time, threading, subprocess, shutil, uuid, csv, glob, hashlib
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
CACHE = BASE / "cache"
OUTPUT = BASE / "outputs"
SCRIPTS = BASE / "backend" / "scripts"
FRONTEND = BASE / "frontend"

for p in [DATA, CACHE, OUTPUT]:
    p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MOF UI")

app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

TASK = {
    "id": None,
    "status": "idle",
    "created_at": None,
    "params": {},
    "progress": {"done": 0, "total": 0, "eta": None, "current": ""},
    "log_path": None,
    "result_csv": None,
    "errors_csv": None,
}

def sha1_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def find_candidates(root_dir: Path) -> List[str]:
    paths = [str(p) for p in root_dir.rglob("*.cif")]
    seen = set()
    uniq = []
    for p in paths:
        pp = Path(p)
        try:
            sig = (pp.stat().st_size, sha1_file(pp))
        except Exception:
            sig = (pp.stat().st_size, p)
        if sig not in seen:
            seen.add(sig)
            uniq.append(p)
    return uniq

@app.get("/", response_class=HTMLResponse)
def home():
    return (FRONTEND / "index.html").read_text(encoding="utf-8")

class StartParams(BaseModel):
    base_cif: str
    candidates_dir: str
    max_index: int = 1
    min_slab: float = 10.0
    max_coeff: int = 2
    max_det: int = 3
    strain: float = 0.03
    angle: float = 5.0
    jobs: int = 4
    topk_per_cand: int = 50

@app.post("/api/scan")
def api_scan(params: StartParams):
    base_cif = Path(params.base_cif).expanduser().resolve()
    candidates_dir = Path(params.candidates_dir).expanduser().resolve()
    if not base_cif.exists():
        return JSONResponse({"ok": False, "error": f"Base CIF not found: {base_cif}"}, status_code=400)
    if not candidates_dir.exists():
        return JSONResponse({"ok": False, "error": f"Candidates dir not found: {candidates_dir}"}, status_code=400)
    cands = find_candidates(candidates_dir)
    if not cands:
        return {"ok": False, "error": "No .cif found under directory."}
    task_id = uuid.uuid4().hex[:8]
    out_csv = OUTPUT / f"matches_{task_id}.csv"
    err_csv = OUTPUT / f"errors_{task_id}.csv"
    log_path = OUTPUT / f"task_{task_id}.log"
    cache_target = CACHE / f"target_{sha1_file(base_cif)}_{params.max_index}_{params.min_slab}.json"
    TASK.update({
        "id": task_id,
        "status": "running",
        "created_at": time.time(),
        "params": params.dict(),
        "progress": {"done": 0, "total": len(cands), "eta": None, "current": ""},
        "log_path": str(log_path),
        "result_csv": str(out_csv),
        "errors_csv": str(err_csv),
    })
    def runner():
        with open(log_path, "w", encoding="utf-8") as LOG:
            print(f"[task] id={task_id}", file=LOG, flush=True)
            batch = SCRIPTS / "mof_batch_matcher.py"
            if not cache_target.exists():
                print("[task] building target cache...", file=LOG, flush=True)
                cmd = [sys.executable, str(batch), "--target", str(base_cif),
                       "--save-target-cache", str(cache_target),
                       "--max-index", str(params.max_index),
                       "--min-slab", str(params.min_slab),
                       "--out", str(out_csv)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                LOG.write(proc.stdout); LOG.write(proc.stderr); LOG.flush()
            print("[task] running batch matching...", file=LOG, flush=True)
            cmd = [sys.executable, str(batch),
                   "--load-target-cache", str(cache_target),
                   "--candidates-glob", str(candidates_dir / "**/*.cif"),
                   "--jobs", str(params.jobs),
                   "--topk-per-cand", str(params.topk_per_cand),
                   "--max-coeff", str(params.max_coeff),
                   "--max-det", str(params.max_det),
                   "--strain", str(params.strain),
                   "--angle", str(params.angle),
                   "--out", str(out_csv)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            done = 0
            total = len(cands)
            last_size = 0
            while True:
                line = proc.stdout.readline()
                if not line and proc.poll() is not None:
                    break
                if line:
                    LOG.write(line); LOG.flush()
                try:
                    sz = os.path.getsize(out_csv)
                    if sz != last_size:
                        with open(out_csv, "r", encoding="utf-8") as f:
                            n = sum(1 for _ in f)
                        done = max(0, n - 1)
                        last_size = sz
                except Exception:
                    pass
                TASK["progress"] = {"done": done, "total": total, "eta": None, "current": ""}
            code = proc.wait()
            TASK["status"] = "finished" if code == 0 else "error"
            print(f"[task] done with code {code}", file=LOG, flush=True)
    threading.Thread(target=runner, daemon=True).start()
    return {"ok": True, "task_id": task_id, "total": TASK["progress"]["total"]}

@app.get("/api/status")
def api_status():
    return {"id": TASK["id"], "status": TASK["status"], "progress": TASK["progress"],
            "result_csv": TASK["result_csv"], "log_path": TASK["log_path"]}

@app.get("/api/results")
def api_results(page: int = 1, page_size: int = 50, sort: str = "score", order: str = "asc"):
    csv_path = TASK["result_csv"]
    if not csv_path or not os.path.exists(csv_path):
        return {"ok": True, "rows": [], "total": 0}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f); rows = list(reader)
    if not rows: return {"ok": True, "rows": [], "total": 0}
    num_fields = {"eps1","eps2","theta_deg","area_ratio","score"}
    for r in rows:
        for k in num_fields:
            if k in r and r[k] != "":
                try: r[k] = float(r[k])
                except Exception: pass
    reverse = (order == "desc")
    if sort in rows[0]:
        rows.sort(key=lambda x: (x.get(sort, 0) if isinstance(x.get(sort), (int, float)) else str(x.get(sort))), reverse=reverse)
    total = len(rows); start = (page-1)*page_size; end = start+page_size
    return {"ok": True, "rows": rows[start:end], "total": total}

class BuildReq(BaseModel):
    row: Dict[str, Any]
    gap: float = 2.5
    ase_relax: str = "none"
    ase_steps: int = 100

@app.post("/api/build-interface")
def api_build_interface(req: BuildReq):
    row = req.row
    target_cif = Path(TASK["params"]["base_cif"]).resolve()
    candidate_path = Path(row["candidate"]).resolve()
    outdir = OUTPUT / f"iface_{uuid.uuid4().hex[:6]}"
    outdir.mkdir(parents=True, exist_ok=True)
    script = SCRIPTS / "mof_interface_builder.py"
    cmd = [sys.executable, str(script),
           "--target", str(target_cif),
           "--candidates", str(candidate_path),
           "--max-index", "1",
           "--min-slab", str(TASK["params"]["min_slab"]),
           "--gap", str(req.gap),
           "--outdir", str(outdir),
           "--topk", "1",
           "--ase-relax", str(req.ase_relax),
           "--ase-steps", str(req.ase_steps),
           "--viewer"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    cif_paths = list(outdir.glob("iface_*.cif"))
    index_html = outdir / "index.html"
    return {"ok": proc.returncode == 0,
            "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:],
            "cifs": [str(p) for p in cif_paths],
            "viewer": str(index_html) if index_html.exists() else ""}

@app.get("/api/download/csv")
def api_download_csv():
    csv_path = TASK["result_csv"]
    if not csv_path or not os.path.exists(csv_path):
        return JSONResponse({"ok": False, "error": "No CSV yet"}, status_code=404)
    return FileResponse(csv_path, filename=os.path.basename(csv_path))

@app.get("/api/log")
def api_log():
    log_path = TASK["log_path"]
    if not log_path or not os.path.exists(log_path):
        return {"ok": True, "log": ""}
    with open(log_path, "r", encoding="utf-8") as f:
        content = f.read()
    return {"ok": True, "log": content[-4000:]}
