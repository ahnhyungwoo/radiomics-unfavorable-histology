#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import csv
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import uuid
import shutil

import numpy as np
import SimpleITK as sitk

# -----------------------------
# I/O utils
# -----------------------------
def safe_read_image(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return img, arr

def write_image_like(in_img, arr, out_path):
    out_img = sitk.GetImageFromArray(arr)
    out_img.CopyInformation(in_img)
    sitk.WriteImage(out_img, out_path)

# -----------------------------
# stats utils
# -----------------------------
def robust_percentiles(arr, p_lo, p_hi):
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    return lo, hi

def minmax_scale(arr, lo, hi):
    arr = np.clip(arr, lo, hi)
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr[:] = 0.0
    return arr

# -----------------------------
# ADC scale decision (param)
# -----------------------------
def decide_adc_scale(p99, th_lo, th_hi):
    if p99 < th_lo:
        return "x1000", 1000.0
    if p99 > th_hi:
        return "/1000", 0.001
    return "none", 1.0

# -----------------------------
# inclusion filter
# -----------------------------
def should_include(file_path, include_t2, include_adc):
    fn = os.path.basename(file_path).lower()
    if not fn.endswith(".nrrd"):
        return False
    if "__adcgrid" in fn:  # exclude masks
        return False
    has_t2  = ("t2"  in fn)
    has_adc = ("adc" in fn)
    if include_t2 and has_t2:
        return True
    if include_adc and has_adc:
        return True
    return False

# -----------------------------
# single-file normalize
# -----------------------------
def normalize_one(in_path, args):
    """
    returns dict row for report
    """
    row = {
        "file": in_path,
        "status": "INIT",
        "action": "none",
        "pre_p1": None, "pre_p99": None,
        "clip_lo": None, "clip_hi": None,
        "post_lo": 0.0, "post_hi": 1.0,
        "min": None, "max": None, "mean": None
    }

    path_to_read = in_path
    temp_copy_path = None
    bak_path = in_path + ".bak"

    try:
        # --- Safe backup logic ---
        if args.swap_in_place:
            if os.path.exists(bak_path):
                if args.use_existing_bak:
                    # use existing bak as source
                    path_to_read = bak_path
                elif args.force:
                    # overwrite bak with current file
                    os.replace(in_path, bak_path)
                    path_to_read = bak_path
                else:
                    row["status"] = "SKIPPED: .bak exists (use --use-existing-bak or --force)"
                    return row
            else:
                os.replace(in_path, bak_path)
                path_to_read = bak_path

        # --- Read logic for .bak (copy-to-temp to preserve bak) ---
        if path_to_read.endswith(".bak"):
            # make a unique temp copy with .nrrd extension in same dir
            base_dir = os.path.dirname(path_to_read)
            temp_copy_path = os.path.join(
                base_dir, f".tmp_read_{uuid.uuid4().hex}.nrrd"
            )
            shutil.copy2(path_to_read, temp_copy_path)
            img, arr = safe_read_image(temp_copy_path)
        else:
            img, arr = safe_read_image(path_to_read)

        # robust stats before scaling
        arr_nz = arr[arr > 0]
        if arr_nz.size == 0:
            arr_nz = arr
        p1_pre, p99_pre = robust_percentiles(arr_nz, 1.0, 99.0)
        row["pre_p1"], row["pre_p99"] = p1_pre, p99_pre

        # ADC auto scale
        fname = os.path.basename(in_path).lower()
        action = "none"
        if args.adc_auto_scale_mm2s and "adc" in fname:
            action, scale_factor = decide_adc_scale(p99_pre, args.adc_th_lo, args.adc_th_hi)
            if action != "none":
                arr = arr * scale_factor

        # normalization range on (possibly) scaled array
        arr_nz2 = arr[arr > 0]
        if arr_nz2.size == 0:
            arr_nz2 = arr
        clip_lo, clip_hi = robust_percentiles(arr_nz2, args.p_lo, args.p_hi)
        row["clip_lo"], row["clip_hi"] = float(clip_lo), float(clip_hi)

        arr_out = minmax_scale(arr, clip_lo, clip_hi)

        # write output to original path (not bak)
        write_image_like(img, arr_out, in_path)

        row.update({
            "status": "OK",
            "action": action,
            "min": float(np.min(arr_out)),
            "max": float(np.max(arr_out)),
            "mean": float(np.mean(arr_out)),
        })
        return row

    except Exception as e:
        row["status"] = f"FAIL: {e}"
        # attempt restore if we had moved original to .bak
        if args.swap_in_place and os.path.exists(bak_path):
            try:
                os.replace(bak_path, in_path)
                row["status"] += " | RESTORED_FROM_BAK"
            except Exception as restore_e:
                row["status"] += f" | FAILED_TO_RESTORE_BAK: {restore_e}"
        return row

    finally:
        # always cleanup temp copy
        if temp_copy_path and os.path.exists(temp_copy_path):
            try:
                os.remove(temp_copy_path)
            except Exception:
                pass

# -----------------------------
# collect targets
# -----------------------------
def load_roots(args):
    roots = []
    if args.roots:
        roots.extend(args.roots)
    if args.roots_file:
        with open(args.roots_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                roots.append(line)
    roots = [os.path.normpath(os.path.abspath(p)) for p in roots]
    return list(dict.fromkeys(roots))

def gather_targets(roots, include_t2, include_adc):
    files = []
    for r in roots:
        r = os.path.normpath(os.path.abspath(r))
        if os.path.isfile(r):
            if should_include(r, include_t2, include_adc):
                files.append(r)
            continue
        for dirpath, _, filenames in os.walk(r):
            for fn in filenames:
                full = os.path.normpath(os.path.abspath(os.path.join(dirpath, fn)))
                if should_include(full, include_t2, include_adc):
                    files.append(full)
    return list(dict.fromkeys(files))

# -----------------------------
# main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Normalize NRRD images with consistent ADC scaling and safe backups. (v4.1)")
    ap.add_argument("--roots", nargs="+", help="One or more root folders/files.")
    ap.add_argument("--roots-file", help="A text file listing roots (one per line).")
    ap.add_argument("--include-t2", action="store_true", help="Include T2-weighted images.")
    ap.add_argument("--include-adc", action="store_true", help="Include ADC images.")
    ap.add_argument("--p-lo", type=float, default=1.0, help="Lower percentile for clipping.")
    ap.add_argument("--p-hi", type=float, default=99.0, help="Higher percentile for clipping.")
    ap.add_argument("--adc-auto-scale-mm2s", action="store_true", help="Enable robust ADC auto-scaling.")
    ap.add_argument("--adc-th-lo", type=float, default=0.05, help="p99<th_lo → x1000 (default 0.05).")
    ap.add_argument("--adc-th-hi", type=float, default=500.0, help="p99>th_hi → /1000 (default 500).")
    ap.add_argument("--swap-in-place", action="store_true", help="Normalize in-place, creating .bak files safely.")
    ap.add_argument("--use-existing-bak", action="store_true", help="If .bak exists, use it as source for re-normalization.")
    ap.add_argument("--force", action="store_true", help="If .bak exists, overwrite it by backing up current file again.")
    ap.add_argument("--workers", type=int, default=4, help="Number of parallel workers.")
    ap.add_argument("--report", action="store_true", help="Generate a CSV report of operations.")
    ap.add_argument("--dry-run", action="store_true", help="Simulate and list files to be processed.")
    ap.add_argument("--verbose", action="store_true", help="Print progress for each completed file.")
    args = ap.parse_args()

    if not args.include_t2 and not args.include_adc:
        print("[WARN] Neither --include-t2 nor --include-adc is set. No targets may be found.", file=sys.stderr)

    roots = load_roots(args)
    targets = gather_targets(roots, args.include_t2, args.include_adc)

    print(f"[INFO] Roots: {len(roots)}")
    print(f"[INFO] Target files: {len(targets)}")

    if args.dry_run:
        for t in sorted(targets):
            print(f"[DRYRUN] {t}")
        print("[INFO] Dry-run complete. No files were changed.")
        return

    if not targets:
        print("[INFO] No files to process.")
        return

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futmap = {ex.submit(normalize_one, t, args): t for t in targets}
        for fut in as_completed(futmap):
            row = fut.result()
            rows.append(row)
            if args.verbose:
                print(f"[{row['status']:<7}] {row['file']} | action={row.get('action')} | p99={row.get('pre_p99')}")

    if args.report and rows:
        out_base = roots[0] if roots else os.getcwd()
        out_dir = out_base if os.path.isdir(out_base) else os.path.dirname(out_base)
        out_path = os.path.join(out_dir, f"normalize_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        fieldnames = ["file","status","action","pre_p1","pre_p99","clip_lo","clip_hi","post_lo","post_hi","min","max","mean"]
        try:
            with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                w.writeheader()
                w.writerows(rows)
            print(f"[REPORT] Saved: {out_path}")
        except Exception as e:
            print(f"[ERROR] Could not write report: {e}", file=sys.stderr)

    ok = sum(1 for r in rows if str(r.get("status","")).startswith("OK"))
    fail = sum(1 for r in rows if str(r.get("status","")).startswith("FAIL"))
    skip = sum(1 for r in rows if str(r.get("status","")).startswith("SKIPPED"))
    print(f"[SUMMARY] OK={ok}  FAIL={fail}  SKIPPED={skip}")
    print("[INFO] Normalization completed.")

if __name__ == "__main__":
    main()