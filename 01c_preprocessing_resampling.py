#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-processing: Resample All Images to Target Spacing
------------------------------------------------------
Resample all T2, ADC, and mask images to uniform voxel spacing
before feature extraction, eliminating the need for ADCgrid.

Usage:
    python resample_all_patients.py
"""

import re
from pathlib import Path
from typing import Optional, Tuple
import SimpleITK as sitk

# ==================== CONFIGURATION ====================
ROOT = Path("./data")                 # 원본(정규화 이후/현재 파이프라인 입력 폴더)
OUT  = Path("./data")   # 출력 폴더

TARGET_SPACING = (1.0, 1.0, 3.0)   # (x, y, z) mm
INTERP_IMAGE   = sitk.sitkBSpline  # 이미지 보간
INTERP_MASK    = sitk.sitkNearestNeighbor  # 마스크 보간 (라벨 보존)

OVERWRITE_EXISTING = True  # True면 OUT에 이미 있어도 다시 씀
VERIFY_OUTPUT      = True    # 리샘플 후 spacing 검증
CREATE_LOG         = True    # 로그 파일 저장

# ==================== HELPERS ====================

def should_skip_path(p: Path) -> bool:
    """
    파일명 기준으로 아예 처리 대상에서 제외할지 결정.
    - __ADCgrid: 과거 보정본 → 이번 파이프라인에선 사용하지 않음
    - SEG.seg*: 3D Slicer segmentation bundle (벡터/다채널) → 스킵
    """
    name = p.name.lower()
    if "__adcgrid" in name:
        return True
    stem = p.stem.lower()
    if "seg.seg" in stem:       # e.g., SEG.seg__ADCgrid.nrrd
        return True
    return False

def is_mask(p: Path) -> bool:
    """
    마스크 이름 패턴 매칭(케이스 무시)
    - mask_L1..L4, mask_all, ref_PZ/TZ, sextant R1..L3
    - (주의) SEG.seg* 번들은 should_skip_path에서 이미 제외됨
    """
    base = p.stem.lower()
    return bool(re.match(r"^(mask_(l[1-4]|all)|ref_(pz|tz)|[rl][1-3])$", base))

def classify_file(p: Path) -> Optional[str]:
    """
    파일을 T2 / ADC / MASK 로 분류. 아니면 None
    """
    if should_skip_path(p):
        return None
    if is_mask(p):
        return "MASK"
    low = p.name.lower()
    if "adc" in low:
        return "ADC"
    if "t2" in low:
        return "T2"
    return None

def read_image_with_backup(p: Path):
    """
    *.nrrd.bak → *.nrrd 순서로 읽기 시도
    반환: (sitk.Image | None, 사용한 파일 Path | None)
    """
    for cand in (p.with_suffix(p.suffix + ".bak"), p):
        if cand.exists():
            try:
                return sitk.ReadImage(str(cand)), cand
            except Exception as e:
                print(f"  [WARN] Read failed: {cand.name} :: {e}")
    return None, None

def ensure_binary_mask(msk: sitk.Image) -> sitk.Image:
    """마스크를 0/1 uint8로 강제"""
    return sitk.Cast(msk > 0, sitk.sitkUInt8)

def resample_image(img: sitk.Image,
                   target_spacing: Tuple[float, float, float],
                   interpolator) -> sitk.Image:
    """물리 크기 유지하며 spacing 변경"""
    osz = img.GetSize()
    osp = img.GetSpacing()
    nsp = target_spacing
    nsz = [int(round(osz[i] * osp[i] / nsp[i])) for i in range(3)]
    return sitk.Resample(
        img, nsz, sitk.Transform(), interpolator,
        img.GetOrigin(), nsp, img.GetDirection(),
        0.0, img.GetPixelID()
    )

def verify_spacing(img: sitk.Image,
                   expected_spacing: Tuple[float, float, float],
                   tol: float = 1e-2) -> bool:
    sx, sy, sz = img.GetSpacing()
    ex, ey, ez = expected_spacing
    return (abs(sx-ex) <= tol) and (abs(sy-ey) <= tol) and (abs(sz-ez) <= tol)

def get_output_path(input_path: Path) -> Path:
    """ROOT 상대 경로를 OUT으로 매핑"""
    return OUT / input_path.relative_to(ROOT)

def save_image(img: sitk.Image, out_path: Path, compress: bool = True):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path), compress)

# ==================== MAIN ====================

def process_file(p: Path, logf=None) -> str:
    """
    개별 파일 처리
    반환: 'ok' | 'skip' | 'fail'
    """
    ftype = classify_file(p)
    if ftype is None:
        return 'skip'  # 관심없는 파일

    outp = get_output_path(p)
    if outp.exists() and not OVERWRITE_EXISTING:
        msg = f"[SKIP] {ftype}: {p.name} (already exists)"
        print(msg); logf and logf.write(msg+"\n")
        return 'skip'

    try:
        img, src = read_image_with_backup(p)
        if img is None:
            msg = f"[SKIP] {ftype}: {p.name} (no readable .nrrd/.nrrd.bak)"
            print(msg); logf and logf.write(msg+"\n")
            return 'skip'

        # 마스크는 항상 이진화
        if ftype == "MASK":
            img = ensure_binary_mask(img)

        # 이미 타겟 spacing이면 그대로 저장만
        if verify_spacing(img, TARGET_SPACING):
            save_image(img, outp)
            msg = f"[OK]   {ftype}: {src.name} (already {TARGET_SPACING}) -> {outp.relative_to(OUT)}"
            print(msg); logf and logf.write(msg+"\n")
            return 'ok'

        # 리샘플
        interp = INTERP_MASK if ftype == "MASK" else INTERP_IMAGE
        img_rs = resample_image(img, TARGET_SPACING, interp)

        if VERIFY_OUTPUT and not verify_spacing(img_rs, TARGET_SPACING):
            raise RuntimeError("spacing verification failed")

        save_image(img_rs, outp)

        msg = (
            f"[OK]   {ftype}: {src.name}\n"
            f"      {img.GetSpacing()} → {TARGET_SPACING}\n"
            f"      {img.GetSize()} → {img_rs.GetSize()}\n"
            f"      → {outp.relative_to(OUT)}"
        )
        print(msg); logf and logf.write(msg+"\n")
        return 'ok'

    except Exception as e:
        msg = f"[ERR]  {p.name}: {e}"
        print(msg); logf and logf.write(msg+"\n")
        return 'fail'

def main():
    print("="*70)
    print("RESAMPLING ALL PATIENT DATA (→ [1.0, 1.0, 3.0] mm)")
    print("="*70)
    print(f"Source:  {ROOT}")
    print(f"Output:  {OUT}")
    print(f"Overwrite existing: {OVERWRITE_EXISTING}")
    print("="*70+"\n")

    OUT.mkdir(parents=True, exist_ok=True)
    logf = None
    if CREATE_LOG:
        log_path = OUT / "resampling_log.txt"
        logf = open(log_path, "w", encoding="utf-8")
        logf.write(f"Resampling Log\nSource: {ROOT}\nTarget: {TARGET_SPACING}\n{'='*70}\n\n")

    files = list(ROOT.rglob("*.nrrd"))
    print(f"Found {len(files)} .nrrd files\n")

    stats = {
        'T2': {'ok':0,'fail':0,'skip':0},
        'ADC': {'ok':0,'fail':0,'skip':0},
        'MASK': {'ok':0,'fail':0,'skip':0},
        'OTHER': {'skip':0}
    }

    for i, p in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {p.relative_to(ROOT)}")
        ftype = classify_file(p)
        if ftype is None:
            stats['OTHER']['skip'] += 1
            continue
        res = process_file(p, logf)
        stats[ftype][res] += 1
        print()

    print("="*70)
    print("SUMMARY")
    print("="*70)
    for k in ('T2','ADC','MASK'):
        s = stats[k]
        total = s['ok'] + s['fail'] + s['skip']
        print(f"{k:5s} | ok: {s['ok']:4d}  fail: {s['fail']:4d}  skip: {s['skip']:4d}  (total seen: {total})")
    print(f"OTHER | skip: {stats['OTHER']['skip']}")
    if logf:
        logf.write("\n"+"="*70+"\nSUMMARY\n"+"="*70+"\n")
        for k in ('T2','ADC','MASK'):
            s = stats[k]
            logf.write(f"{k:5s} | ok: {s['ok']:4d}  fail: {s['fail']:4d}  skip: {s['skip']:4d}\n")
        logf.write(f"OTHER | skip: {stats['OTHER']['skip']}\n")
        logf.close()
        print(f"\nLog saved: {log_path}")

    print("\nDONE.")
    print("="*70)
    print("\nNEXT STEPS")
    print(f"1) Spot-check files in: {OUT}")
    print(f"2) Feature extraction on resampled data (PyRadiomics resampling OFF):")
    print(f'   python "./data" ^')
    print(f'     --root "{OUT}" ^')
    print(f'     --ref_csv "./data" ^')
    print(f'     --outdir "./data" ^')
    print(f'     --pyrad_params "./data" ^')
    print(f'     --dump_qc --dump_dirs')
    print("\n3) spacing 검증 리포트가 필요하면 별도 checker 스크립트로 anisotropy 보고서를 만드세요.")
    print("   (원하시면 바로 드릴게요.)")

if __name__ == "__main__":
    main()
