
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
mof_batch_matcher.py  (Enhanced)
--------------------------------
High-throughput surface matcher for MOF-on-MOF (or crystal-on-crystal).

✅ Features
- Precompute & cache target surfaces (2D in-plane basis vectors) once, reuse later
- Parallel scan a large candidate directory (glob) or list file
- Integer supercell search:
  * mode "diag": U,V = diag(m,n) (fast; default)
  * mode "shear": U,V = [[m,k],[0,n]] with |k|<=kmax (adds mild shear; controlled)
- Filters: per-axis strain, in-plane angle delta; keep Top-K per candidate
- Stream CSV output (append-safe); separate errors.csv
- Dedup & guardrails: skip huge files, optional hash dedup
- Chunked execution + resumable state file (processed set), with retries
- Verbose progress logs (stdout) for UI tailing

Dependencies: numpy, pymatgen, (optional spglib for symmetry)
"""

import os, sys, json, math, csv, glob, traceback, hashlib, time
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from pymatgen.core.structure import Structure
from pymatgen.core.surface import SlabGenerator, get_symmetrically_distinct_miller_indices

# ----------------------------- Helpers -----------------------------

def vlen(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))

def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    cu = vlen(u); cv = vlen(v)
    if cu == 0 or cv == 0:
        return 0.0
    cosang = float(np.dot(u, v) / (cu * cv))
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))

def basis_area(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(a, b)))

@dataclass
class Surface2D:
    hkl: Tuple[int, int, int]
    a_vec: Tuple[float, float, float]
    b_vec: Tuple[float, float, float]
    label: str

def slab_2dcell(struct: Structure, hkl: Tuple[int,int,int], min_slab: float = 10.0, vac: float = 15.0) -> Optional[Surface2D]:
    """Build a slab and return its in-plane basis vectors (3D) for the 2D cell."""
    try:
        sg = SlabGenerator(structure=struct, miller_index=hkl, min_slab_size=min_slab, min_vacuum_size=vac, center_slab=True, in_unit_planes=True)
        slab = sg.get_slabs()[0]
        lat = np.array(slab.lattice.matrix, dtype=float)
        a_vec, b_vec = lat[0], lat[1]  # 3D vectors lying in the surface plane
        lbl = f"({hkl[0]}{hkl[1]}{hkl[2]})"
        return Surface2D(hkl=hkl, a_vec=tuple(a_vec.tolist()), b_vec=tuple(b_vec.tolist()), label=lbl)
    except Exception:
        return None

def compute_surfaces(struct_path: str, max_index: int, min_slab: float, vac: float = 15.0) -> List[Surface2D]:
    s = Structure.from_file(struct_path)
    hkls = get_symmetrically_distinct_miller_indices(s, max_index=max_index)
    out: List[Surface2D] = []
    for hkl in hkls:
        sd = slab_2dcell(s, tuple(hkl), min_slab=min_slab, vac=vac)
        if sd:
            out.append(sd)
    return out

def surface_cache_save(cache_path: str, surfaces: List[Surface2D]):
    data = [asdict(s) for s in surfaces]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def surface_cache_load(cache_path: str) -> List[Surface2D]:
    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [Surface2D(**d) for d in data]

# Apply an integer 2x2 transform to a 2D basis [a,b] (as columns): B' = B * M
def transform_basis(a: np.ndarray, b: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    B = np.column_stack([a, b])  # 3x2
    Bp = B @ M  # 3x2
    return Bp[:,0], Bp[:,1]

@dataclass
class Match:
    target: str
    candidate: str
    surf_target: str
    surf_candidate: str
    U: List[List[int]]
    V: List[List[int]]
    eps1: float
    eps2: float
    theta_deg: float
    area_ratio: float
    score: float

def enum_M(mode: str, max_coeff: int, max_det: int, shear_kmax: int):
    rng = range(-max_coeff, max_coeff+1)
    if mode == "diag":
        for m in range(1, max_coeff+1):
            for n in range(1, max_coeff+1):
                if m*n <= 0 or m*n > max_det:  # positive area scaling and det limit
                    continue
                yield np.array([[m,0],[0,n]], dtype=int)
    elif mode == "shear":
        for m in range(1, max_coeff+1):
            for n in range(1, max_coeff+1):
                if m*n <= 0 or m*n > max_det:
                    continue
                for k in range(-shear_kmax, shear_kmax+1):
                    yield np.array([[m,k],[0,n]], dtype=int)
    else:
        raise ValueError("Unknown mode for affine enum")

def cell_metrics(a: np.ndarray, b: np.ndarray):
    """Return lengths and angle gamma for a 2D cell with basis a,b."""
    al = vlen(a); bl = vlen(b); gam = angle_between(a,b)
    return al, bl, gam

def try_match_cells(ts: Surface2D, cs: Surface2D, *, mode: str, max_coeff: int, max_det: int, shear_kmax: int, strain_tol: float, angle_tol_deg: float) -> Optional[Tuple[List[List[int]], List[List[int]], float, float, float, float]]:
    a_t = np.array(ts.a_vec, dtype=float); b_t = np.array(ts.b_vec, dtype=float)
    a_c = np.array(cs.a_vec, dtype=float); b_c = np.array(cs.b_vec, dtype=float)

    # quick angle prefilter on original gammas
    _, _, gam_t = cell_metrics(a_t, b_t)
    _, _, gam_c = cell_metrics(a_c, b_c)
    dtheta0 = abs(gam_t - gam_c)
    if dtheta0 > 90: dtheta0 = 180 - dtheta0
    if dtheta0 > max(angle_tol_deg*2, angle_tol_deg + 2.0):  # a bit wider for transform search
        return None

    best = None
    best_score = 1e9
    for U in enum_M(mode, max_coeff, max_det, shear_kmax):
        atp, btp = transform_basis(a_t, b_t, U)
        At, Bt, gt = cell_metrics(atp, btp)
        for V in enum_M(mode, max_coeff, max_det, shear_kmax):
            acp, bcp = transform_basis(a_c, b_c, V)
            Ac, Bc, gc = cell_metrics(acp, bcp)

            dtheta = abs(gt - gc)
            if dtheta > 90: dtheta = 180 - dtheta
            if dtheta > angle_tol_deg:
                continue

            eps1 = abs(At - Ac) / max(At, 1e-9)
            eps2 = abs(Bt - Bc) / max(Bt, 1e-9)
            if eps1 > strain_tol or eps2 > strain_tol:
                continue

            area_t = basis_area(atp, btp)
            area_c = basis_area(acp, bcp)
            if area_t <= 0 or area_c <= 0:
                continue
            area_ratio = area_c / area_t
            score = eps1*eps1 + eps2*eps2 + 0.1*(dtheta/max(angle_tol_deg,1e-6))**2

            if score < best_score:
                best_score = score
                best = (U.astype(int).tolist(), V.astype(int).tolist(), eps1, eps2, dtheta, area_ratio)

    return best

def match_candidate(cand_path: str, target_surfs: List[Surface2D], params: Dict[str, Any]) -> List[Match]:
    try:
        cand_surfs = compute_surfaces(cand_path, params["max_index"], params["min_slab"], params["vac"])
    except Exception as e:
        raise RuntimeError(f"candidate parse failed: {e}")
    rows: List[Match] = []
    for ts in target_surfs:
        for cs in cand_surfs:
            m = try_match_cells(ts, cs,
                                mode=params["affine_mode"],
                                max_coeff=params["max_coeff"], max_det=params["max_det"], shear_kmax=params["shear_kmax"],
                                strain_tol=params["strain"], angle_tol_deg=params["angle"])
            if m:
                U, V, eps1, eps2, dtheta, area_ratio = m
                score = eps1*eps1 + eps2*eps2 + 0.1*(dtheta/max(params["angle"],1e-6))**2
                rows.append(Match(
                    target=params["target_name"],
                    candidate=cand_path,
                    surf_target=f"surface{ts.label}",
                    surf_candidate=f"surface{cs.label}",
                    U=U, V=V,
                    eps1=eps1, eps2=eps2, theta_deg=dtheta, area_ratio=area_ratio,
                    score=score
                ))
    rows.sort(key=lambda r: r.score)
    return rows[: params["topk_per_cand"]]

# ----------------------------- IO & Exec -----------------------------

def sha1_file(path: str, block=1<<20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b: break
            h.update(b)
    return h.hexdigest()

def load_or_compute_target(args):
    if args.load_target_cache:
        target_surfs = surface_cache_load(args.load_target_cache)
        target_name = f"cache:{os.path.basename(args.load_target_cache)}"
        print(f"[cache] loaded target surfaces: {len(target_surfs)}", flush=True)
    else:
        if not args.target or not os.path.exists(args.target):
            print("ERROR: --target missing or not found", file=sys.stderr)
            sys.exit(2)
        target_surfs = compute_surfaces(args.target, args.max_index, args.min_slab, vac=args.vac)
        target_name = os.path.abspath(args.target)
        print(f"[cache] computed target surfaces: {len(target_surfs)}", flush=True)
        if args.save_target_cache:
            surface_cache_save(args.save_target_cache, target_surfs)
            print(f"[cache] saved to {args.save_target_cache}", flush=True)
    return target_surfs, target_name

def list_candidates(args) -> List[str]:
    if args.candidates_list:
        with open(args.candidates_list, "r", encoding="utf-8") as f:
            cands = [ln.strip() for ln in f if ln.strip()]
    elif args.candidates_glob:
        cands = glob.glob(args.candidates_glob, recursive=True)
    else:
        cands = []
    # normalize & basic filters
    out = []
    seen = set()
    for p in cands:
        if not p.lower().endswith(".cif"): continue
        if not os.path.exists(p): continue
        try:
            sz = os.path.getsize(p)
        except Exception:
            continue
        if args.max_file_mb > 0 and sz > args.max_file_mb * (1<<20):
            continue
        sig = (sz, os.path.realpath(p))
        if args.hash_dedup:
            try:
                sig = (sz, sha1_file(p))
            except Exception:
                pass
        if sig in seen:
            continue
        seen.add(sig)
        out.append(os.path.realpath(p))
    return out

def load_state(state_path: str) -> Dict[str, Any]:
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"processed": []}

def save_state(state_path: str, state: Dict[str, Any]):
    if not state_path: return
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, state_path)

def write_errors_header(path: str):
    need_header = not os.path.exists(path) or os.path.getsize(path) == 0
    if need_header:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        with open(path, "a", encoding="utf-8", newline="") as w:
            csv.writer(w).writerow(["candidate","error"])

def append_error(path: str, cand: str, err: str):
    with open(path, "a", encoding="utf-8", newline="") as w:
        csv.writer(w).writerow([cand, err])

def run_chunk(cands: List[str], target_surfs: List[Surface2D], params: Dict[str, Any], jobs: int, retries: int, out_writer):
    total = len(cands)
    if total == 0: return 0
    def job(cpath: str):
        for k in range(retries+1):
            try:
                rows = match_candidate(cpath, target_surfs, params)
                return rows
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(0.1)
        raise RuntimeError(last)

    wrote = 0
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(job, cp): cp for cp in cands}
        for i, fut in enumerate(as_completed(futs), 1):
            cp = futs[fut]
            try:
                rows = fut.result()
            except Exception as e:
                append_error(params["errors_csv"], cp, str(e))
                rows = []
            if rows:
                for r in rows:
                    out_writer.writerow([
                        r.target, r.candidate, r.surf_target, r.surf_candidate,
                        json.dumps(r.U), json.dumps(r.V),
                        f"{r.eps1:.6f}", f"{r.eps2:.6f}", f"{r.theta_deg:.3f}", f"{r.area_ratio:.6f}", f"{r.score:.6f}"
                    ])
                wrote += len(rows)
            if i % max(1, total//10) == 0 or i == total:
                print(f"[chunk] processed {i}/{total}", flush=True)
    return wrote

# ----------------------------- CLI -----------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(description="Batch match MOF surfaces (enhanced 2D lattice matcher)")
    ap.add_argument("--target", type=str, help="Target CIF path")
    ap.add_argument("--save-target-cache", type=str, default=None, help="Where to save target surface cache (json)")
    ap.add_argument("--load-target-cache", type=str, default=None, help="Load target surface cache (json)")
    ap.add_argument("--max-index", type=int, default=1)
    ap.add_argument("--min-slab", type=float, default=10.0)
    ap.add_argument("--vac", type=float, default=15.0)
    group = ap.add_mutually_exclusive_group(required=False)
    group.add_argument("--candidates-glob", type=str, help="Glob pattern for candidate CIFs, e.g., '/data/db/**/*.cif'")
    group.add_argument("--candidates-list", type=str, help="A text file: each line is a candidate CIF path")
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count()//2))
    ap.add_argument("--topk-per-cand", type=int, default=50)
    ap.add_argument("--affine-mode", choices=["diag","shear"], default="diag", help="Integer transform search mode")
    ap.add_argument("--shear-kmax", type=int, default=1, help="Max |k| for shear mode in [[m,k],[0,n]]")
    ap.add_argument("--max-coeff", type=int, default=2, help="Max integer magnitude per matrix entry")
    ap.add_argument("--max-det", type=int, default=3, help="Max positive determinant (area scale)")
    ap.add_argument("--strain", type=float, default=0.03, help="Max allowed strain per axis")
    ap.add_argument("--angle", type=float, default=5.0, help="Max allowed angle diff (deg)")
    ap.add_argument("--out", type=str, default="matches.csv")
    ap.add_argument("--errors-csv", type=str, default=None, help="Errors CSV path (default OUT basename + _errors.csv)")
    ap.add_argument("--chunk-size", type=int, default=200, help="Process candidates in chunks of N (for memory & logging)")
    ap.add_argument("--state", type=str, default=None, help="State JSON for resume (tracks processed candidates)")
    ap.add_argument("--resume", action="store_true", help="Resume from state: skip already processed candidates")
    ap.add_argument("--retries", type=int, default=1, help="Per-candidate retry count on failure")
    ap.add_argument("--max-file-mb", type=int, default=20, help="Skip files larger than this (MB); 0=disable")
    ap.add_argument("--hash-dedup", action="store_true", help="Use file hash for dedup (slower but robust)")

    args = ap.parse_args()

    # prepare errors csv
    errors_csv = args.errors_csv or (os.path.splitext(args.out)[0] + "_errors.csv")
    write_errors_header(errors_csv)

    # target
    target_surfs, target_name = load_or_compute_target(args)

    # list candidates
    cand_all = list_candidates(args)
    total_all = len(cand_all)
    if total_all == 0:
        print("[batch] no candidates found", flush=True); sys.exit(0)

    # resume state
    state_path = args.state or (os.path.splitext(args.out)[0] + ".state.json")
    state = load_state(state_path) if args.resume else {"processed": []}
    processed = set(state.get("processed", []))

    # prepare output csv
    need_header = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    outdir = os.path.dirname(args.out)
    if outdir: os.makedirs(outdir, exist_ok=True)
    out_f = open(args.out, "a", encoding="utf-8", newline="")
    out_writer = csv.writer(out_f)
    if need_header:
        out_writer.writerow(["target","candidate","surf_target","surf_candidate","U","V","eps1","eps2","theta_deg","area_ratio","score"])
        out_f.flush()

    # params pack
    params = dict(
        max_index=args.max_index,
        min_slab=args.min_slab,
        vac=args.vac,
        max_coeff=args.max_coeff,
        max_det=args.max_det,
        strain=args.strain,
        angle=args.angle,
        topk_per_cand=args.topk_per_cand,
        affine_mode=args.affine_mode,
        shear_kmax=args.shear_kmax,
        target_name=target_name,
        errors_csv=errors_csv,
    )

    # process in chunks
    left = [c for c in cand_all if (c not in processed)]
    print(f"[batch] target_surfaces={len(target_surfs)} | candidates={len(cand_all)} | resume_skip={len(cand_all)-len(left)}", flush=True)

    for i in range(0, len(left), max(1, args.chunk_size)):
        chunk = left[i:i+args.chunk_size]
        print(f"[batch] chunk {i//args.chunk_size+1}: size={len(chunk)}", flush=True)
        wrote = run_chunk(chunk, target_surfs, params, args.jobs, args.retries, out_writer)
        out_f.flush()
        processed.update(chunk)
        save_state(state_path, {"processed": sorted(processed)})
        print(f"[batch] progress: processed {len(processed)}/{len(cand_all)} (wrote_rows+= {wrote})", flush=True)

    out_f.close()
    print("[batch] done", flush=True)

if __name__ == "__main__":
    main()
