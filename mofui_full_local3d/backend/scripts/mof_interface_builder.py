#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mof_interface_builder.py
------------------------
CIF-based MOF@MOF interface matcher & builder.

What it adds beyond mof_surface_matcher_plus.py:
- Stores the actual integer 2x2 matrices U,V for each match
- Rebuilds the two slabs for given (hkl), applies U,V supercells
- Applies the optimal in-plane rotation (via SVD polar) to align candidate to target
- Coarse lateral shift grid search on selected elements to improve registry (projected XY)
- Exports combined interface supercell as CIF files for visualization

Dependencies:
  required: numpy, pymatgen
  optional: spglib (symmetry standardization)

Author: ChatGPT (GPT-5 Thinking)
License: MIT
"""

import argparse, os, math, json, csv
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict

try:
    import numpy as np
    from numpy.linalg import svd, inv, det, norm
    NP_OK = True
except Exception:
    NP_OK = False

try:
    from pymatgen.core import Structure, Lattice
    from pymatgen.core.surface import SlabGenerator
    from pymatgen.core.operations import SymmOp
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    PMG_OK = True
except Exception:
    PMG_OK = False


def need(cond, msg):
    if not cond:
        raise RuntimeError(msg)


@dataclass
class Lattice2D:
    name: str
    a: float
    b: float
    gamma: float
    hkl: Tuple[int,int,int]
    cif: str

    def basis(self) -> 'np.ndarray':
        g = math.radians(self.gamma)
        return np.array([[self.a, self.b*math.cos(g)],
                         [0.0,    self.b*math.sin(g)]], dtype=float)


def surfaces_from_cif(cif_path: str, max_index: int, min_thick: float) -> List[Lattice2D]:
    need(PMG_OK, "pymatgen is required for CIF operations.")
    s = Structure.from_file(cif_path)
    # standardize if possible
    try:
        s = SpacegroupAnalyzer(s, symprec=1e-3).get_conventional_standard_structure()
    except Exception:
        pass
    # enumerate reduced Miller set
    millers = set()
    for h in range(-max_index, max_index+1):
        for k in range(-max_index, max_index+1):
            for l in range(-max_index, max_index+1):
                if (h,k,l) == (0,0,0): continue
                g = math.gcd(math.gcd(abs(h),abs(k)),abs(l))
                if g > 0:
                    h,k,l = h//g, k//g, l//g
                millers.add((h,k,l))
    surfs: List[Lattice2D] = []
    for (h,k,l) in sorted(millers):
        try:
            gen = SlabGenerator(s, (h,k,l), min_thick, 15.0, center_slab=True)
            slab = gen.get_slab()
            A = slab.lattice.matrix
            a_vec = A[0]; b_vec = A[1]
            a = float(norm(a_vec)); b = float(norm(b_vec))
            cosg = float(np.dot(a_vec, b_vec) / (a*b))
            cosg = max(-1.0, min(1.0, cosg))
            gamma = math.degrees(math.acos(cosg))
            surfs.append(Lattice2D(
                name=f"{os.path.basename(cif_path)}_({h}{k}{l})",
                a=a, b=b, gamma=gamma, hkl=(h,k,l), cif=cif_path
            ))
        except Exception:
            continue
    return surfs


def enumerate_integer_mats(max_coeff: int, max_det: int):
    mats = []
    for a in range(-max_coeff, max_coeff+1):
        for b in range(-max_coeff, max_coeff+1):
            for c in range(-max_coeff, max_coeff+1):
                for d in range(-max_coeff, max_coeff+1):
                    detv = a*d - b*c
                    if abs(detv) >= 1 and abs(detv) <= max_det:
                        mats.append(np.array([[a,b],[c,d]], dtype=int))
    return mats


def optimal_rotation(Bt: 'np.ndarray', Bc: 'np.ndarray') -> Tuple['np.ndarray', float, Tuple[float,float]]:
    """Return rotation R (2x2), angle deg, principal strain (eps1,eps2) s.t. R*Bc ~ Bt."""
    F = Bc @ inv(Bt)
    U, S, Vt = svd(F)
    R = U @ Vt
    theta = math.degrees(math.atan2(R[1,0], R[0,0]))
    eps = (abs(S[0]-1.0), abs(S[1]-1.0))
    return R, theta, eps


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


def rank_and_store(target_surfs: List[Lattice2D],
                   cand_surfs: List[Lattice2D],
                   max_coeff: int, max_det: int,
                   strain_tol: float, angle_tol: float, topk: int) -> List[Match]:
    need(NP_OK, "numpy required.")
    Uset = enumerate_integer_mats(max_coeff, max_det)
    Vset = Uset
    rows: List[Match] = []
    for Ts in target_surfs:
        Bt = Ts.basis()
        for Cs in cand_surfs:
            Bc = Cs.basis()
            for U in Uset:
                for V in Vset:
                    BtU = Bt @ U
                    BcV = Bc @ V
                    if det(BtU) < 0: BtU[:,1] *= -1
                    if det(BcV) < 0: BcV[:,1] *= -1
                    R, theta, (e1, e2) = optimal_rotation(BtU, BcV)
                    area_ratio = abs(det(BcV)/det(BtU))
                    if e1 <= strain_tol and e2 <= strain_tol and abs(theta) <= angle_tol:
                        score = (e1+e2) + 0.25*abs(math.log(area_ratio))
                        rows.append(Match(
                            target=Ts.name.split("_(")[0],
                            candidate=Cs.name.split("_(")[0],
                            surf_target=Ts.name,
                            surf_candidate=Cs.name,
                            U=U.tolist(), V=V.tolist(),
                            eps1=e1, eps2=e2, theta_deg=theta, area_ratio=area_ratio, score=score
                        ))
    rows.sort(key=lambda m: (m.score, m.eps1+m.eps2, abs(m.theta_deg)))
    return rows[:topk] if topk and len(rows)>topk else rows


def build_slab(cif_path: str, hkl: Tuple[int,int,int], min_thick: float, vac: float):
    s = Structure.from_file(cif_path)
    try:
        s = SpacegroupAnalyzer(s, symprec=1e-3).get_conventional_standard_structure()
    except Exception:
        pass
    gen = SlabGenerator(s, hkl, min_thick, vac, center_slab=True)
    slab = gen.get_slab()
    return slab


def to_3x3(M2: 'np.ndarray') -> 'np.ndarray':
    M = np.eye(3)
    M[0:2,0:2] = M2
    return M


def rotate_slab_inplane(slab: Structure, theta_deg: float) -> Structure:
    theta = math.radians(theta_deg)
    R3 = np.array([[ math.cos(theta), -math.sin(theta), 0.0],
                   [ math.sin(theta),  math.cos(theta), 0.0],
                   [ 0.0,              0.0,             1.0]])
    op = SymmOp.from_rotation_and_translation(R3, [0,0,0])
    slab2 = slab.copy()
    slab2.apply_operation(op)
    return slab2


def lateral_shift_search(slab_moved: Structure, slab_fixed: Structure, elements: List[str], grid: int = 6) -> Tuple[Structure, Tuple[float,float]]:
    """Shift slab_moved in-plane over grid^2 positions, pick shift minimizing RMS of nearest projected distances among 'elements'."""
    # Collect projected XY of chosen species
    def proj_xy(struct: Structure, elems: List[str]):
        pts = []
        for site in struct.sites:
            if site.specie.symbol in elems:
                pts.append([site.x, site.y])
        return np.array(pts, dtype=float) if pts else np.zeros((0,2), dtype=float)

    A = slab_fixed.lattice.matrix[:2,:2]
    # trial shifts: u*A[:,0] + v*A[:,1] for u,v in linspace [0,1)
    us = np.linspace(0, 1, grid, endpoint=False)
    vs = np.linspace(0, 1, grid, endpoint=False)

    XY_fix = proj_xy(slab_fixed, elements)
    XY_mov = proj_xy(slab_moved, elements)

    if XY_fix.size == 0 or XY_mov.size == 0:
        return slab_moved, (0.0, 0.0)

    best = None
    for u in us:
        for v in vs:
            shift = u*A[:,0] + v*A[:,1]
            XY_try = XY_mov + shift
            # compute average nearest neighbor distance (naive O(n^2) ok for small slabs)
            dsum = 0.0
            for p in XY_try:
                dists = np.linalg.norm(XY_fix - p, axis=1)
                dsum += float(dists.min())
            score = dsum / XY_try.shape[0]
            if (best is None) or (score < best[0]):
                best = (score, shift, (u,v))
    # apply best shift to slab_moved
    shift2d = best[1]
    shift3d = [shift2d[0], shift2d[1], 0.0]
    op = SymmOp.from_rotation_and_translation(np.eye(3), shift3d)
    moved2 = slab_moved.copy()
    moved2.apply_operation(op)
    return moved2, (best[2][0], best[2][1])



# ---- Viewer helpers ----
def _escape_js(s: str) -> str:
    return s.replace("\\", "\\\\").replace("`", "\\`")

def build_3dmol_index(cif_paths, out_html):
    # Minimal HTML that loads 3Dmol from CDN and shows a grid of viewers.
    html_head = '''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>MOF Interfaces Viewer</title>
<style>
body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 16px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }
.card { border: 1px solid #ddd; border-radius: 12px; padding: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
.viewer { width: 100%; height: 300px; border-radius: 8px; }
.meta { font-size: 12px; color: #555; margin-top: 6px; }
h1 { font-size: 20px; }
</style>
<script src="https://3dmol.org/build/3Dmol.js"></script>
</head>
<body>
<h1>MOF Interfaces Viewer</h1>
<div class="grid">
'''
    html_tail = '''
</div>
<script>
// Initialize viewers
document.querySelectorAll('[data-cif]').forEach(function(div){
  const data = div.getAttribute('data-cif');
  const viewer = $3Dmol.createViewer(div, {backgroundColor: 'white'});
  viewer.addModel(data, 'cif');
  viewer.setStyle({stick:{}});
  viewer.addUnitCell();
  viewer.zoomTo();
  viewer.render();
  // add basic controls
  let isSpin=false;
  div.addEventListener('dblclick', ()=>{ isSpin=!isSpin; viewer.spin('y', isSpin?1:0); });
});
</script>
</body>
</html>'''
    cards = []
    for p in cif_paths:
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                cif_text = f.read()
            esc = _escape_js(cif_text)
            name = os.path.basename(p)
            card = f'''<div class="card">
  <div class="viewer" id="v_{name}" data-cif=`{esc}`></div>
  <div class="meta">{name}</div>
</div>'''
            cards.append(card)
        except Exception:
            continue
    html = html_head + "\n".join(cards) + html_tail
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


def stack_and_export(target_slab: Structure, cand_slab: Structure, gap: float, out_cif: str):
    """Place cand above target along +z by 'gap' and export combined CIF."""
    # Ensure both lattices share same in-plane lattice (use target's cell for both)
    L = target_slab.lattice
    # Move slabs into same cell
    t = target_slab.copy()
    c = cand_slab.copy()
    # Translate target so min z = 0
    zmin_t = min(site.z for site in t.sites)
    t.translate_sites(range(len(t.sites)), [0,0,-zmin_t], frac_coords=False, to_unit_cell=False)
    # Translate candidate so min z = 0 then lift by (t_max + gap)
    zmin_c = min(site.z for site in c.sites)
    zmax_t = max(site.z for site in t.sites)
    c.translate_sites(range(len(c.sites)), [0,0,-zmin_c + zmax_t + gap], frac_coords=False, to_unit_cell=False)

    # Merge sites into one Structure with target lattice
    all_sp = [site.species for site in t.sites] + [site.species for site in c.sites]
    all_xyz = [site.coords for site in t.sites] + [site.coords for site in c.sites]
    combined = Structure(Lattice(L.matrix), all_sp, all_xyz, to_unit_cell=True, coords_are_cartesian=True)
    combined.to(fmt="cif", filename=out_cif)


def main():
    ap = argparse.ArgumentParser(description="Build MOF@MOF interfaces and export CIFs.")
    ap.add_argument("--target", required=True, help="Target CIF")
    ap.add_argument("--candidates", nargs="+", required=True, help="Candidate CIFs")
    ap.add_argument("--max-index", type=int, default=1, help="Max Miller index for surfaces")
    ap.add_argument("--min-slab", type=float, default=12.0, help="Min slab thickness (Å)")
    ap.add_argument("--vac", type=float, default=15.0, help="Vacuum thickness for slab (Å)")
    ap.add_argument("--max-coeff", type=int, default=2, help="Max |coeff| for integer 2x2 matrices")
    ap.add_argument("--max-det", type=int, default=3, help="Max |det| for integer 2x2 matrices")
    ap.add_argument("--strain", type=float, default=0.03, help="Strain tolerance")
    ap.add_argument("--angle", type=float, default=5.0, help="Rotation tolerance (deg)")
    ap.add_argument("--topk", type=int, default=30, help="Top-K matches to keep")
    ap.add_argument("--shift-elems", nargs="+", default=["Cu","Zn","Zr","Ti","O"], help="Elements used for lateral shift alignment")
    ap.add_argument("--gap", type=float, default=2.5, help="Vertical gap between slabs (Å)")
    ap.add_argument("--outdir", type=str, default="interfaces_out", help="Output directory")
    ap.add_argument("--dump-json", type=str, default=None, help="Dump match metadata JSON")
    ap.add_argument("--viewer", action="store_true", help="Generate 3Dmol.js HTML viewer (index.html)")
    args = ap.parse_args()

    need(PMG_OK and NP_OK, "Please install numpy and pymatgen.")

    # surfaces
    t_surfs = surfaces_from_cif(args.target, args.max_index, args.min_slab)
    c_surfs: List[Lattice2D] = []
    for cif in args.candidates:
        c_surfs.extend(surfaces_from_cif(cif, args.max_index, args.min_slab))

    # rank
    matches = rank_and_store(t_surfs, c_surfs, args.max_coeff, args.max_det, args.strain, args.angle, args.topk)

    os.makedirs(args.outdir, exist_ok=True)

    # CSV summary
    csv_path = os.path.join(args.outdir, "interfaces_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target","candidate","surf_target","surf_candidate","U","V","eps1","eps2","theta_deg","area_ratio","score","out_cif","u_shift","v_shift"])

        for idx, m in enumerate(matches):
            # Rebuild slabs for each matched surface
            ts = next(s for s in t_surfs if s.name == m.surf_target)
            cs = next(s for s in c_surfs if s.name == m.surf_candidate)

            t_slab = build_slab(ts.cif, ts.hkl, args.min_slab, args.vac)
            c_slab = build_slab(cs.cif, cs.hkl, args.min_slab, args.vac)

            # Apply integer supercells
            U = np.array(m.U, dtype=int)
            V = np.array(m.V, dtype=int)
            t_slab.make_supercell(to_3x3(U))
            c_slab.make_supercell(to_3x3(V))

            # Align orientation: rotate candidate in-plane by theta (best fit)
            c_slab = rotate_slab_inplane(c_slab, m.theta_deg)

            # Force candidate to adopt target's in-plane lattice (copy a,b vectors, keep c from target)
            Lt = t_slab.lattice.matrix
            Lc = c_slab.lattice.matrix
            # rebuild c_slab lattice with target's a,b and its own c-vector length
            new_Lc = np.array([[Lt[0,0], Lt[0,1], 0.0],
                               [Lt[1,0], Lt[1,1], 0.0],
                               [0.0,     0.0,     Lc[2,2]]], dtype=float)
            c_slab.modify_lattice(Lattice(new_Lc))

            # Lateral shift search over chosen elements
            c_slab_shifted, (u,v) = lateral_shift_search(c_slab, t_slab, args.shift_elems, grid=6)

            # Stack and export
            out_cif = os.path.join(args.outdir, f"iface_{idx:03d}.cif")
            stack_and_export(t_slab, c_slab_shifted, args.gap, out_cif)

            w.writerow([m.target, m.candidate, m.surf_target, m.surf_candidate, json.dumps(m.U), json.dumps(m.V),
                        f"{m.eps1:.5f}", f"{m.eps2:.5f}", f"{m.theta_deg:.3f}", f"{m.area_ratio:.4f}", f"{m.score:.6f}",
                        out_cif, f"{u:.3f}", f"{v:.3f}"])

    if args.dump_json:
        with open(args.dump_json, "w") as jf:
            json.dump([asdict(m) for m in matches], jf, indent=2)

    ## VIEWER_BLOCK_START
print(f"Wrote {len(matches)} interfaces to {csv_path}")
if args.viewer and matches:
    try:
        # collect CIF paths from the just-written CSV
        cif_paths = []
        with open(csv_path, "r", newline="") as fcsv:
            import csv as _csv
            rdr = _csv.DictReader(fcsv)
            for row in rdr:
                cif_paths.append(row["out_cif"])
        index_html = os.path.join(args.outdir, "index.html")
        build_3dmol_index(cif_paths, index_html)
        print(f"Viewer written to {index_html}")
    except Exception as e:
        print(f"[viewer] failed: {e}")
## VIEWER_BLOCK_END

if __name__ == "__main__":
    main()
