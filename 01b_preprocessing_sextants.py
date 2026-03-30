# -*- coding: utf-8 -*-
# make_sextants_sitk.py
# Build sextant masks (R1/R2/R3, L1/L2/L3) for TR(Route=R) and TP(Route=P) using SimpleITK only.
# TR: Apex/Mid/Base along Z with apex-biased remainder rule; LR by fixed midline (LPS X).
# TP: Per-side lateral by far-from-midline fraction (lat_frac), remainder split by Y to Anterior/Posterior.
#
# Outputs (overwrites if exist): R1.nrrd,R2.nrrd,R3.nrrd,L1.nrrd,L2.nrrd,L3.nrrd

import os, sys, argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk

# ---- Defaults ----
DEFAULT_EXCEL = "./data"
BASES = {
    "FAVORABLE":   "./data",
    "UNFAVORABLE": "./data",
    "NEGATIVE":    "./data",
}

# --------- IO helpers ---------
def load_img(path): return sitk.ReadImage(path)

def arr_from(img, binary=False):
    a = sitk.GetArrayFromImage(img)  # z,y,x
    return (a > 0).astype(np.uint8) if binary else a

def save_like(ref_img, arr_uint8, out_path):
    out = sitk.GetImageFromArray(arr_uint8.astype(np.uint8))  # z,y,x
    out.SetSpacing(ref_img.GetSpacing())
    out.SetOrigin(ref_img.GetOrigin())
    out.SetDirection(ref_img.GetDirection())
    sitk.WriteImage(out, out_path)

def geo_tuple(img):
    spacing = img.GetSpacing()   # (sx,sy,sz)
    origin  = img.GetOrigin()    # (ox,oy,oz)
    D = np.array(img.GetDirection(), float).reshape(3,3)
    return spacing, origin, D

def idx_to_phys(ix, iy, iz, spacing, origin, D):
    v = np.vstack([ix*spacing[0], iy*spacing[1], iz*spacing[2]])  # (3,N)
    p = (D @ v).T + np.array(origin)[None,:]
    return p[:,0], p[:,1], p[:,2]  # X,Y,Z (LPS)

def find_ref_volume(folder):
    # Prefer T2, else ADC (exclude *seg*)
    t2, adc = None, None
    for fn in os.listdir(folder):
        f = fn.lower()
        if not f.endswith(".nrrd") or "seg" in f: continue
        if "t2" in f:  t2  = os.path.join(folder, fn)
        if "adc" in f: adc = os.path.join(folder, fn)
    return t2 or adc

def union_mask(folder, ref_img):
    uni = None
    for name in ("ref_PZ.nrrd","ref_TZ.nrrd"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            m = arr_from(load_img(p), binary=True)
            uni = m if uni is None else np.clip(uni + m, 0, 1)
    if uni is None:
        uni = np.zeros(arr_from(ref_img).shape, np.uint8)
    return uni

def pick_midline_x0_maxslice(union, spacing, origin, D):
    if union.sum() == 0: return None
    zsum = union.reshape(union.shape[0], -1).sum(1)
    k = int(np.argmax(zsum))
    sl = union[k]  # (y,x)
    if sl.sum() == 0:
        idx = np.argwhere(union>0)
        if idx.size==0: return None
        k = int(np.median(idx[:,0])); sl = union[k]
    yy, xx = np.nonzero(sl)
    if yy.size==0: return None
    Xp,_,_ = idx_to_phys(xx, yy, np.full_like(xx, k), spacing, origin, D)
    return 0.5*(Xp.min()+Xp.max())

# --------- TR: Route=R (Apex/Mid/Base + fixed LR by midline) ---------
def make_tr(folder, ref_img, union, debug=False):
    Z, Y, X = union.shape
    spacing, origin, D = geo_tuple(ref_img)
    x0 = pick_midline_x0_maxslice(union, spacing, origin, D)
    if x0 is None: return False, "midline-x0-failed"

    # slice physical Z for slices containing union
    # build per-slice mean Z (only voxels with mask=1)
    k_list, z_mean = [], []
    for k in range(Z):
        sl = union[k]
        if sl.any():
            yy, xx = np.nonzero(sl)
            if yy.size > 0:
                Xp, Yp, Zp = idx_to_phys(xx, yy, np.full_like(xx, k), spacing, origin, D)
                z_mean.append(Zp.mean()); k_list.append(k)
    if not k_list: return False, "no-union-slices"

    order = np.argsort(z_mean)  # ascending Z: inferior→superior
    k_sorted = np.array(k_list, int)[order]

    n = len(k_sorted)
    base_each = n // 3
    rem = n % 3
    # apex-bias rule: rem==1 → apex+1; rem==2 → apex+1, mid+1
    n_apex = base_each + (1 if rem>=1 else 0)
    n_mid  = base_each + (1 if rem>=2 else 0)
    n_base = base_each

    apex_idx = k_sorted[:n_apex]
    mid_idx  = k_sorted[n_apex:n_apex+n_mid]
    base_idx = k_sorted[n_apex+n_mid:]

    # build arrays
    R1=union*0; R2=union*0; R3=union*0
    L1=union*0; L2=union*0; L3=union*0

    # vectorized coordinates for all union voxels once
    zyxs = np.argwhere(union>0)
    kz, jy, ix = zyxs[:,0], zyxs[:,1], zyxs[:,2]
    Xp, Yp, Zp = idx_to_phys(ix, jy, kz, spacing, origin, D)

    # LR by fixed midline
    is_right = Xp < x0
    is_left  = ~is_right

    # masks by region set
    def in_slices(kset):
        ks = set(int(k) for k in kset)
        return np.isin(kz, list(ks))

    # Apex slices → *_1? No, in TR mapping we still split LR; names remain by LR only.
    in_apex = in_slices(apex_idx)
    in_mid  = in_slices(mid_idx)
    in_base = in_slices(base_idx)

    # fill per region & side (TR convention keeps names by LR only; rows R1..R3, L1..L3 map to Apex/Mid/Base)
    # Here we map: 1=Apex, 2=Mid, 3=Base (same numeric order as your biopsy sheet)
    def put(arr, sel):
        arr[kz[sel], jy[sel], ix[sel]] = 1

    put(R1, in_apex & is_right); put(L1, in_apex & is_left)
    put(R2, in_mid  & is_right); put(L2, in_mid  & is_left)
    put(R3, in_base & is_right); put(L3, in_base & is_left)

    # save
    for name, A in [("R1",R1),("R2",R2),("R3",R3),("L1",L1),("L2",L2),("L3",L3)]:
        save_like(ref_img, A, os.path.join(folder, f"{name}.nrrd"))

    if debug:
        print(f"[TR] {folder}  Z={Z}  slices: apex={len(apex_idx)}, mid={len(mid_idx)}, base={len(base_idx)}")
    return True, "ok"

# --------- TP: Route=P (per-side lateral frac, remainder A/P by Y) ---------
def make_tp(folder, ref_img, union, lat_frac=0.25, debug=False):
    spacing, origin, D = geo_tuple(ref_img)
    x0 = pick_midline_x0_maxslice(union, spacing, origin, D)
    if x0 is None: return False, "midline-x0-failed"

    zyxs = np.argwhere(union>0)
    kz, jy, ix = zyxs[:,0], zyxs[:,1], zyxs[:,2]
    Xp, Yp, Zp = idx_to_phys(ix, jy, kz, spacing, origin, D)

    right = np.where(Xp < x0)[0]
    left  = np.where(Xp >= x0)[0]

    def empty(): return np.zeros_like(union, np.uint8)
    R1=empty(); R2=empty(); R3=empty()
    L1=empty(); L2=empty(); L3=empty()

    def fill_side(sel_idx, _1, _2, _3):
        if sel_idx.size==0: return
        d = np.abs(Xp[sel_idx] - x0)
        q = 1.0 - float(lat_frac)
        thr = np.quantile(d, q) if sel_idx.size>2 else d.max()
        lat = sel_idx[d >= thr]     # Lateral = 1
        rem = sel_idx[d <  thr]
        _1[kz[lat], jy[lat], ix[lat]] = 1
        if rem.size>0:
            ymed = np.median(Yp[rem])
            pos = rem[Yp[rem] >= ymed]  # Posterior = 3
            ant = rem[Yp[rem] <  ymed]  # Anterior  = 2
            _3[kz[pos], jy[pos], ix[pos]] = 1
            _2[kz[ant], jy[ant], ix[ant]] = 1

    fill_side(right, R1,R2,R3)
    fill_side(left,  L1,L2,L3)

    for name, A in [("R1",R1),("R2",R2),("R3",R3),("L1",L1),("L2",L2),("L3",L3)]:
        save_like(ref_img, A, os.path.join(folder, f"{name}.nrrd"))

    if debug:
        cnt = [int(R1.sum()),int(R2.sum()),int(R3.sum()),int(L1.sum()),int(L2.sum()),int(L3.sum())]
        print(f"[TP] {folder}  vox={cnt}  lat_frac={lat_frac}")
    return True, "ok"

# --------- Driver ---------
def run_one(folder, route, lat_frac=0.25, debug=False, dry=False):
    # find ref volume & union
    ref_path = find_ref_volume(folder)
    if not ref_path: 
        print(f"[SKIP] {folder}: no T2/ADC volume"); return False
    ref_img = load_img(ref_path)
    U = union_mask(folder, ref_img)
    if U.sum()==0:
        print(f"[SKIP] {folder}: empty union(PZ/TZ)"); return False

    if route == "U":
        print(f"[SKIP] {folder}: Route=U (exclude)"); return False

    if dry:
        print(f"[DRY] {folder}: route={route}  U-vox={int(U.sum())}")
        return True

    if route == "R":
        ok,msg = make_tr(folder, ref_img, U, debug=debug)
    elif route == "P":
        ok,msg = make_tp(folder, ref_img, U, lat_frac=lat_frac, debug=debug)
    else:
        raise ValueError("route must be R, P, or U")
    if not ok:
        print(f"[ERR] {folder}: {msg}")
    return ok

def iter_from_excel(xlsx):
    df = pd.read_excel(xlsx)
    for _, r in df.iterrows():
        cohort = str(r.get("Cohort","")).strip().upper()
        num    = r.get("Number", None)
        route  = str(r.get("Route","")).strip().upper()
        if not cohort or pd.isna(num): continue
        base = BASES.get(cohort); 
        if not base: continue
        folder = os.path.join(base, f"{int(num):03d}")
        if os.path.isdir(folder):
            yield folder, route

def main():
    ap = argparse.ArgumentParser(description="Build sextant masks (TR & TP) with SimpleITK")
    ap.add_argument("--folder", help="single patient folder (overrides --excel)")
    ap.add_argument("--route", choices=["R","P","U","AUTO"], default="AUTO", help="R=TR, P=TP, U=exclude, AUTO uses Excel Route")
    ap.add_argument("--excel", default=DEFAULT_EXCEL, help="Excel with Cohort,Number,Route (used in AUTO or batch)")
    ap.add_argument("--lat-frac", type=float, default=0.25, help="TP lateral fraction per side (0~0.5)")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.folder:
        route = args.route
        if route == "AUTO":
            print("[ERR] --route AUTO needs --excel; use --route R/P/U for single folder.")
            sys.exit(2)
        ok = run_one(args.folder, route, lat_frac=args.lat_frac, debug=args.debug, dry=args.dry_run)
        print("OK" if ok else "FAIL")
        return

    # batch from excel
    if not os.path.exists(args.excel):
        print(f"[ERR] Excel not found: {args.excel}"); sys.exit(2)

    total=0; okc=0
    for folder, route_x in iter_from_excel(args.excel):
        route = route_x if args.route=="AUTO" else args.route
        total += 1
        if run_one(folder, route, lat_frac=args.lat_frac, debug=args.debug, dry=args.dry_run):
            okc += 1
    print(f"=== Done: {okc}/{total} OK ===")

if __name__ == "__main__":
    main()
