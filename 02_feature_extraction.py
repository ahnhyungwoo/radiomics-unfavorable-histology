#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radiomics Analysis Pipeline (ADCgrid-free, Fixed & Hardened)
------------------------------------------------------------
Version: 4.0.3 (Integrated post-processing label assignment)

CHANGES in v4.0.3:
- Integrated label assignment logic (T > 0 우선, 아니면 겹침 기반 + GG 타이브레이킹)
- TAU threshold-based overlap tie-breaking for lesion labels
- Fallback to benign (label=0) if no overlap or GG data
- Added --tau parameter (default: 5.0)
- Output includes: final_source, final_pick, final_GG, final_label, final_overlap_pct
- **BUGFIX**: Targeted 판정은 오직 T{n}만 사용 (L{n}은 사용하지 않음)

CHANGES in v4.0.2:
- Fixed regex syntax errors in is_mask_path and discover_lesion_ids
- Dynamic lesion discovery from mask files (mask_L\d+)
- Robust image modality detection (t2|t2w|t2_tse|tse / adc|adcmap|dwi_adc)
- Optional spacing check: warn/enforce/off
- Route fallback handling (warn & continue)
- QC updated to use dynamic lesion discovery
"""

import os
import re
import csv
import sys
import glob
import argparse
import logging
import functools
import warnings
import builtins
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
from radiomics import featureextractor

# =========================
# Warning / Logging control
# =========================
warnings.filterwarnings("ignore", message=r"GLCM is symmetrical.*")
warnings.filterwarnings("ignore", message=r"parameter force2D must be set to True.*")
warnings.filterwarnings("ignore", message=r"Applying `local_binary_pattern` to floating-point images.*")
warnings.filterwarnings("ignore", message=r"Calculating Local Binary Pattern in 2D, but extracting features in 3D.*")
warnings.filterwarnings("ignore", message=r"invalid value encountered in sqrt")

logging.getLogger("radiomics").setLevel(logging.ERROR)
logging.getLogger("py.warnings").setLevel(logging.ERROR)

# =============== CONFIG =================
IMG_KEYS_T2 = (r"t2\b", r"t2w", r"t2_tse", r"\btse\b")
IMG_KEYS_ADC = (r"\badc\b", r"adcmap", r"dwi_adc")

SEXTANTS = ["R1","R2","R3","L1","L2","L3"]
CLINICAL_KEEP = [
    'accession','MRI_date','MRN','Path_date','Cohort','Number','Age','PSA','prostate_volume',
    'lesion_count','PIRADS_L1','PIRADS_L2','PIRADS_L3','PIRADS_L4','Lesion_size','Lesion_lat','Lesion_Loc',
    'Prior_Bx','TB_total_cores','TB_positive_cores','TB_cs_length','TB_cis_length',
    'Ipsi_SB_total_cores','Ipsi_SB_positive_cores','Ipsi_SB_cs_length','Ipsi_SB_cis_length',
    'Contra_SB_total_cores','Contra_SB_positive_cores','Contra_SB_cs_length','Contra_SB_cis_length',
    'IDC','Route','OverallGG'
]
LABEL_STR = {0:"Benign", 1:"Favorable", 2:"Unfavorable", None:"Unknown"}

EXPECTED_SPACING = (1.0, 1.0, 3.0)
SPACING_TOLERANCE = 0.05

# =============== STDERR Tee =================
class _StderrTee:
    def __init__(self, logfile_path: str):
        try:
            self._log = open(logfile_path, "w", encoding="utf-8")
        except Exception as e:
            print(f"[WARN] Could not open log file {logfile_path}: {e}", file=sys.__stderr__)
            self._log = None
        self._stderr = sys.__stderr__
    def write(self, data):
        self._stderr.write(data)
        if self._log:
            try:
                self._log.write(data)
            except Exception:
                pass
    def flush(self):
        try:
            self._stderr.flush()
        finally:
            if self._log:
                try:
                    self._log.flush()
                except Exception:
                    pass
    def close(self):
        if self._log:
            try:
                self._log.close()
            except Exception:
                pass

# =============== HELPERS =================
def is_mask_path(path: str) -> bool:
    """
    Whitelist-only mask detection with explicit exclusion of 3D Slicer SEG files.
    Dynamic lesion mask detection: mask_L{digit}+
    """
    name = os.path.basename(path)
    base = os.path.splitext(name)[0]

    # exclude Slicer SEG bundles
    if re.search(r'(?i)\bseg\.seg', name):
        return False

    b = base.lower()

    # lesion masks: mask_L1, mask_L2, ... mask_L99
    if re.match(r'^mask_l\d+$', b, flags=re.I):
        return True

    # zone masks: ref_PZ / ref_TZ
    if re.match(r'^ref_(pz|tz)$', b, flags=re.I):
        return True

    # sextant masks: R1..R3 or L1..L3
    if re.match(r'^(r[1-3]|l[1-3])$', b, flags=re.I):
        return True

    # mask_all (optional)
    if re.match(r'^mask_all$', b, flags=re.I):
        return True

    return False

def classify_image(path: str) -> Optional[str]:
    """Classify image as T2, ADC, or None (mask)"""
    if is_mask_path(path):
        return None
    fname = os.path.basename(path).lower()

    # Check T2 patterns
    for pat in IMG_KEYS_T2:
        if re.search(pat, fname):
            return 'T2'

    # Check ADC patterns
    for pat in IMG_KEYS_ADC:
        if re.search(pat, fname):
            return 'ADC'

    return None

def find_images_and_masks(patient_dir: str) -> Dict[str, List[str]]:
    """Find all NRRD files and classify them"""
    files = glob.glob(os.path.join(patient_dir, "**", "*.nrrd"), recursive=True)
    imgs_t2, imgs_adc, masks = [], [], []
    for p in files:
        mod = classify_image(p)
        if mod == 'T2':
            imgs_t2.append(p)
        elif mod == 'ADC':
            imgs_adc.append(p)
        else:
            if is_mask_path(p):
                masks.append(p)
    return {"T2": sorted(imgs_t2), "ADC": sorted(imgs_adc), "MASKS": sorted(masks)}

def mask_exists(masks: List[str], name: str) -> Optional[str]:
    """Find mask by base name (case-insensitive)"""
    for p in masks:
        if os.path.splitext(os.path.basename(p))[0].lower() == name.lower():
            return p
    return None

def discover_lesion_ids(masks: List[str]) -> List[str]:
    """
    Dynamically discover all lesion IDs from mask files.
    Returns sorted list like ['L1', 'L2', 'L3', ...]
    """
    ids: Set[int] = set()
    for p in masks:
        base = os.path.splitext(os.path.basename(p))[0]
        m = re.match(r'^mask_l(\d+)$', base, flags=re.I)
        if m:
            ids.add(int(m.group(1)))
    return [f"L{i}" for i in sorted(ids)]

def verify_spacing(img: sitk.Image) -> bool:
    """Verify that image has expected spacing (for pre-resampled data)"""
    spacing = img.GetSpacing()
    for actual, expected in zip(spacing, EXPECTED_SPACING):
        if abs(actual - expected) > SPACING_TOLERANCE:
            return False
    return True

# Cache
_IMG_CACHE: Dict[str, sitk.Image] = {}
_MASK_CACHE: Dict[str, sitk.Image] = {}

def clear_caches():
    _IMG_CACHE.clear()
    _MASK_CACHE.clear()

def read_img(path: Optional[str]) -> Optional[sitk.Image]:
    if not path: return None
    if path in _IMG_CACHE:
        return _IMG_CACHE[path]
    if not os.path.exists(path):
        tqdm.write(f"[ERROR] Missing image file: {path}")
        return None
    try:
        img = sitk.ReadImage(path)
        # Convert to scalar float if needed
        try:
            if img.GetNumberOfComponentsPerPixel() > 1:
                img = sitk.VectorIndexSelectionCast(img, 0)
        except Exception:
            pass
        img = sitk.Cast(img, sitk.sitkFloat32)
        _IMG_CACHE[path] = img
        return _IMG_CACHE[path]
    except Exception as e:
        tqdm.write(f"[ERROR] ReadImage failed: {path}, {e}")
        return None

def read_mask(path: Optional[str]) -> Optional[sitk.Image]:
    if not path: return None
    if path in _MASK_CACHE:
        return _MASK_CACHE[path]
    try:
        img = sitk.ReadImage(path)
        # Convert vector to scalar if needed
        try:
            if img.GetNumberOfComponentsPerPixel() > 1:
                img = sitk.VectorIndexSelectionCast(img, 0)
        except Exception:
            pass
        # Binarize
        bin_img = sitk.Cast(img > 0, sitk.sitkUInt8)
        _MASK_CACHE[path] = bin_img
        return _MASK_CACHE[path]
    except Exception as e:
        tqdm.write(f"[ERROR] Failed to read mask: {path}, {e}")
        return None

def union_masks(mask_a: Optional[sitk.Image], mask_b: sitk.Image) -> sitk.Image:
    if mask_a is None:
        return sitk.Cast(mask_b, sitk.sitkUInt8)
    a = sitk.Cast(mask_a, sitk.sitkUInt8)
    b = sitk.Cast(mask_b, sitk.sitkUInt8)
    return sitk.BinaryThreshold(a + b, lowerThreshold=1, upperThreshold=255,
                                insideValue=1, outsideValue=0)

# =============== QC HELPERS =================
def voxel_volume(img:sitk.Image)->float:
    sx,sy,sz=img.GetSpacing()
    return float(sx*sy*sz)

def count_nonzero(img:sitk.Image)->int:
    return int(np.count_nonzero(sitk.GetArrayFromImage(img)))

def intersect_vox(a:sitk.Image,b:sitk.Image)->int:
    A=sitk.GetArrayFromImage(a)>0
    B=sitk.GetArrayFromImage(b)>0
    return int(np.count_nonzero(A&B))

def resample_to_ref(mask: sitk.Image, ref: sitk.Image) -> sitk.Image:
    try:
        same = (
            np.allclose(mask.GetOrigin(), ref.GetOrigin(), atol=1e-5) and
            np.allclose(mask.GetSpacing(), ref.GetSpacing(), atol=1e-5) and
            np.allclose(mask.GetDirection(), ref.GetDirection(), atol=1e-5) and
            np.array_equal(mask.GetSize(), ref.GetSize())
        )
    except Exception:
        same = False

    if same:
        return mask
    try:
        return sitk.Resample(mask, ref, sitk.Transform(),
                             sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8)
    except Exception as e:
        tqdm.write(f"[ERROR] Resampling failed: {e}")
        raise

# =============== RADIOMICS =================
def make_extractor(params_yaml: Optional[str]):
    # 1. YAML 파일이 있으면 사용
    if params_yaml and os.path.isfile(params_yaml):
        print(f"[INFO] Using YAML params: {params_yaml}")
        return featureextractor.RadiomicsFeatureExtractor(params_yaml)

    # 2. YAML이 없을 때: 강제로 설정을 주입해야 함 (여기가 핵심!)
    print("[INFO] No YAML provided. Using HARDCODED settings (All Features).")

    # 설정을 딕셔너리로 정의
    settings = {
        # [중요] Normalized 이미지(0-1)이므로 binCount 사용!
        'binCount': 32,             # binWidth 대신 binCount (normalized images)
        'resampledPixelSpacing': None, # 이미 리샘플링된 데이터이므로 None
        'interpolator': 'sitkNearestNeighbor',  # Nearest neighbor for masks

        # [핵심] Wavelet, LoG 등 필터 적용 시 geometry 차이를 허용
        # 이 값이 작으면 filtered image features가 모두 삭제됨!
        'geometryTolerance': 10000.0,

        # 3D 분석을 위한 설정
        'force2D': False,
        'label': 1,
        'correctMask': True,
        'additionalInfo': True,
        'minimumROIDimensions': 1,  # 작은 병변도 허용
        'verbose': False  # Reduce console noise
    }

    # 설정과 함께 Extractor 생성
    ext = featureextractor.RadiomicsFeatureExtractor(**settings)

    # 모든 필터(Wavelet, LoG 등)와 모든 피처 활성화
    ext.enableAllImageTypes()
    ext.enableAllFeatures()

    return ext

def extract_features(extractor, img: sitk.Image, msk: sitk.Image) -> Dict[str, float]:
    try:
        result = extractor.execute(img, msk)
        out = {}
        for k, v in result.items():
            # Handle both scalar and ndarray values
            if isinstance(v, (int, float)):
                out[str(k).replace('original_', '')] = float(v)
            elif isinstance(v, np.ndarray):
                # Convert 0-d array to scalar
                if v.ndim == 0:
                    out[str(k).replace('original_', '')] = float(v.item())
                elif v.size == 1:
                    out[str(k).replace('original_', '')] = float(v.flat[0])
        return out
    except Exception as e:
        tqdm.write(f"[ERROR] Feature extraction failed: {e}")
        return {}

# =============== CSV HANDLING =================
def _norm_cohort_token(c: Optional[str]) -> Optional[str]:
    """Normalize cohort string (check unfavorable BEFORE favorable!)"""
    if c is None:
        return None
    t = str(c).strip().lower()
    # CRITICAL: Check 'unfavorable' BEFORE 'favorable'
    if 'unfavorable' in t or t == 'u' or t.endswith('2'):
        return 'UNFAVORABLE'
    if 'favorable' in t or t == 'f' or t.endswith('1'):
        return 'FAVORABLE'
    if 'negative' in t or t in ('neg','n','0'):
        return 'NEGATIVE'
    if 'positive' in t or t in ('pos','p'):
        return 'POSITIVE'
    return t.upper()

def try_read_csv_any_encoding(path: str) -> Tuple[List[dict], List[str]]:
    encodings = ['utf-8-sig', 'cp949', 'utf-8', 'latin1']
    last_err = None
    for enc in encodings:
        try:
            with open(path, newline='', encoding=enc, errors='strict') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                fields = reader.fieldnames or []
            return rows, fields
        except Exception as e:
            last_err = e
    try:
        import chardet
        with open(path, 'rb') as fb:
            raw = fb.read()
        guess = chardet.detect(raw).get('encoding') or 'utf-8'
        with open(path, newline='', encoding=guess, errors='replace') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = reader.fieldnames or []
        tqdm.write(f"[INFO] CSV encoding guessed: {guess}")
        return rows, fields
    except Exception:
        raise last_err

def read_csv_indexed_anykey(path: str) -> Tuple[Dict[str, dict], str]:
    rows, fields = try_read_csv_any_encoding(path)

    key_col = None
    cohort_col = None

    for f in fields:
        f_lower = f.lower().replace('_', '').replace(' ', '')
        if f_lower in ('patientid', 'patient'):
            key_col = f
        elif f_lower == 'mrn':
            key_col = f if not key_col else key_col
        elif f_lower == 'cohort':
            cohort_col = f

    if not key_col:
        raise RuntimeError(f'Patient key column not found in CSV. Available columns: {fields}')

    out: Dict[str, dict] = {}

    for r in rows:
        raw_id = str(r[key_col]).strip()
        aliases = set()

        aliases.add(raw_id)
        if raw_id.isdigit():
            aliases.add(str(int(raw_id)))

        if cohort_col:
            ctok = _norm_cohort_token(r.get(cohort_col))
            if ctok:
                aliases.add(f"{ctok}_{raw_id}")
                if raw_id.isdigit():
                    aliases.add(f"{ctok}_{int(raw_id)}")

        for k in aliases:
            if k not in out:
                out[k] = r

    return out, key_col

def parse_int_or_blank(x) -> Optional[int]:
    try:
        if x is None:
            return None
        xs = str(x).strip()
        if xs in ('', 'nan', 'None'):
            return None
        return int(float(xs))
    except (ValueError, TypeError):
        return None

def cohort_positive_label(cohort: str, default_pos_label: int) -> int:
    c = (cohort or '').strip().lower()
    if 'unfavorable' in c: return 2
    if 'favorable' in c: return 1
    return default_pos_label

def sextant_label_from_gg_and_cohort(gg: Optional[int], cohort: str, default_pos_label: int) -> Optional[int]:
    """Use same logic as per-lesion (gg_to_label) for consistency"""
    return gg_to_label(gg, cohort)

# =============== Post-processing Label Assignment =================
def cohort_token(c) -> Optional[str]:
    """Normalize cohort string for post-processing"""
    if c is None: return None
    t = str(c).strip().lower()
    if 'unfavorable' in t or t == 'u' or t.endswith('2'):
        return 'UNFAVORABLE'
    if 'favorable' in t or t == 'f' or t.endswith('1'):
        return 'FAVORABLE'
    if 'negative' in t or t in ('neg','n','0'):
        return 'NEGATIVE'
    if 'positive' in t or t in ('pos','p'):
        return 'POSITIVE'
    return t.upper()

def gg_to_label(gg: Optional[int], cohort: str) -> Optional[int]:
    """
    Convert GG + cohort to label (0/1/2)

    Rules:
    - GG=0 → 0 (Benign)
    - Favorable cohort + GG>0 → 1 (Favorable)
    - Unfavorable cohort + GG=1 → 1 (Favorable, exception)
    - Unfavorable cohort + GG≥2 → 2 (Unfavorable)
    """
    if gg is None:
        return None
    if gg == 0:
        return 0

    c = cohort_token(cohort)
    if c == 'FAVORABLE':
        return 1
    if c == 'UNFAVORABLE':
        return 1 if gg == 1 else 2
    # unknown/other → GG>0이면 1
    return 1

def pick_topk_by_overlap(sext_overlaps: Dict[str,float], tau: float) -> Tuple[Optional[str], float, List[str]]:
    """
    Find top overlap and candidates within TAU threshold.
    Returns (top1_name, top1_val, within_tau_list)
    """
    if not sext_overlaps:
        return None, 0.0, []

    vals = {k: (0.0 if pd.isna(v) else float(v)) for k, v in sext_overlaps.items()}
    if all(v == 0.0 for v in vals.values()):
        return None, 0.0, []

    top1_name = max(vals, key=vals.get)
    top1_val = vals[top1_name]
    within = [k for k, v in vals.items() if (top1_val - v) <= tau]
    return top1_name, top1_val, within

# =============== QC =================
def compute_overlap_metrics(lesion,sext,lesion_vox,vvol,calc_dice):
    iv=intersect_vox(lesion,sext)
    pct=(iv/lesion_vox*100.0) if lesion_vox>0 else 0.0
    out={"overlap_vox":iv,"overlap_mm3":iv*vvol,"overlap_pct":pct}
    if calc_dice:
        sext_vox=count_nonzero(sext)
        dice=(2*iv/(lesion_vox+sext_vox)) if (lesion_vox+sext_vox)>0 else 0.0
        union=lesion_vox+sext_vox-iv
        jacc=(iv/union) if union>0 else 0.0
        out["dice"],out["jaccard"]=dice,jacc
    return out

def run_qc_for_patient(pid, cohort, masks_paths, out_overlap, out_volume, out_missing, calc_dice, lesion_ids: List[str]):
    """
    Updated QC to use dynamically discovered lesion IDs
    """
    for m_path in masks_paths:
        try:
            img = read_mask(m_path)
            if img is None:
                continue
            vox = count_nonzero(img)
            mm3 = vox * voxel_volume(img)
            out_volume.append({
                'patient_id': pid,
                'cohort': cohort,
                'mask_name': os.path.basename(m_path),
                'voxels': vox,
                'volume_mm3': mm3
            })
        except Exception as e:
            tqdm.write(f"[QC] {pid} - Volume calc failed: {e}")
            continue

    # Expected masks: ref zones + discovered lesions
    expected_masks = ["ref_PZ", "ref_TZ"]
    for lid in lesion_ids:
        expected_masks.append(f"mask_{lid}")

    for need in expected_masks:
        if not any(os.path.basename(p).lower().startswith(need.lower()) for p in masks_paths):
            out_missing.append({
                'patient_id': pid,
                'cohort': cohort,
                'missing_type': 'mask_missing',
                'expected_mask': need
            })

    sextants = {}
    for s in SEXTANTS:
        p = mask_exists(masks_paths, s)
        if p:
            m = read_mask(p)
            if m is not None:
                sextants[s] = m

    lesion_mask_paths = [p for p in masks_paths if re.search(r'(?i)\bmask_l\d+', os.path.splitext(os.path.basename(p))[0])]
    for m_path in lesion_mask_paths:
        try:
            lesion = read_mask(m_path)
            if lesion is None:
                continue
            vox = count_nonzero(lesion)
            vvol = voxel_volume(lesion)
            row = {
                'patient_id': pid,
                'cohort': cohort,
                'lesion_mask': os.path.basename(m_path),
                'lesion_voxels': vox,
                'lesion_volume_mm3': vox * vvol
            }
            best_key, best_ivox = "", -1
            for s, sext_img in sextants.items():
                sext_rs = resample_to_ref(sext_img, lesion)
                met = compute_overlap_metrics(lesion, sext_rs, vox, vvol, calc_dice)
                for k, v in met.items():
                    row[f"{s}_{k}"] = v
                if met['overlap_vox'] > best_ivox:
                    best_ivox = met['overlap_vox']
                    best_key = s
            row['dominant_sextant'] = best_key if best_ivox > 0 else ''
            out_overlap.append(row)
        except Exception as e:
            tqdm.write(f"[QC] {pid} - Overlap failed: {e}")

# =============== ANALYSIS BUILDERS =================
def extract_dual_modality_features(extractor, imgs: Dict[str, List[str]], masks: List[str], base_mask_name: str) -> Tuple[Dict[str,float], Dict[str,float]]:
    """
    Extract features for both T2 and ADC using the same base mask.
    """
    feats_t2, feats_adc = {}, {}

    # Same mask for both modalities
    m_path = mask_exists(masks, base_mask_name)
    if not m_path:
        return feats_t2, feats_adc

    # T2 extraction
    if imgs['T2']:
        img_t2 = read_img(imgs['T2'][0])
        if img_t2 is not None:
            mask_img = read_mask(m_path)
            if mask_img is not None:
                try:
                    resampled_mask = resample_to_ref(mask_img, img_t2)
                    feats = extract_features(extractor, img_t2, resampled_mask)
                    feats_t2 = {f"T2_{k}": v for k, v in feats.items()}
                except Exception as e:
                    tqdm.write(f"[ERROR] T2 extraction failed for {base_mask_name}: {e}")

    # ADC extraction
    if imgs['ADC']:
        img_adc = read_img(imgs['ADC'][0])
        if img_adc is not None:
            mask_img = read_mask(m_path)
            if mask_img is not None:
                try:
                    resampled_mask = resample_to_ref(mask_img, img_adc)
                    feats = extract_features(extractor, img_adc, resampled_mask)
                    feats_adc = {f"ADC_{k}": v for k, v in feats.items()}
                except Exception as e:
                    tqdm.write(f"[ERROR] ADC extraction failed for {base_mask_name}: {e}")

    return feats_t2, feats_adc

def overlap_fraction(a: sitk.Image, b: sitk.Image) -> float:
    a_arr = sitk.GetArrayFromImage(sitk.Cast(a, sitk.sitkUInt8))
    b_arr = sitk.GetArrayFromImage(sitk.Cast(b, sitk.sitkUInt8))
    inter = np.count_nonzero(a_arr & b_arr)
    den = np.count_nonzero(a_arr)
    return float(inter / den) if den > 0 else 0.0

def build_per_sextant(rows_out: List[dict], pid: str, cohort: str, route: str,
                     sextant_GG: Dict[str,Optional[int]], extractor, io_map,
                     clin: dict, default_pos_label: int):
    if route not in ("R","P"):
        if route != "":  # Only warn if route is actually set to something unexpected
            tqdm.write(f"[WARN] {pid} - Unknown route '{route}', continuing.")

    for sext in SEXTANTS:
        mpath = mask_exists(io_map['masks'], sext)
        if not mpath:
            continue
        test_mask = read_mask(mpath)
        if test_mask is None:
            tqdm.write(f"[WARN] {pid} - Sextant {sext} unreadable")
            continue
        y = sextant_label_from_gg_and_cohort(sextant_GG.get(sext), cohort, default_pos_label)
        ft2, fadc = extract_dual_modality_features(extractor, io_map['imgs'], io_map['masks'], sext)

        row = {
            'patient_id': pid, 'cohort': cohort, 'route': route,
            'unit': 'sextant', 'roi_id': sext,
            'label_int': y, 'label_str': LABEL_STR.get(y)
        }
        for k in CLINICAL_KEEP:
            row[k] = clin.get(k, '')
        rows_out.append({**row, **ft2, **fadc})

def build_per_lesion(rows_out: List[dict], pid: str, cohort: str, route: str,
                    t_values: Dict[str,Optional[int]], extractor, io_map,
                    clin: dict, default_pos_label: int, lesion_ids: List[str], tau: float = 5.0):
    """
    Integrated post-processing label assignment
    Priority:
    1) T{n} > 0 → use targeted GG
    2) T{n} = 0 or NaN → overlap-based with TAU tie-breaking
    3) No overlap → fallback benign
    (주의: targeted 판정은 오직 T{n}만 본다)
    """
    sextant_masks = {}
    sextant_GG = {}

    try:
        # Load sextant masks and GG values
        for sext in SEXTANTS:
            p = mask_exists(io_map['masks'], sext)
            if p:
                m = read_mask(p)
                if m is not None:
                    sextant_masks[sext] = m
            sextant_GG[sext] = parse_int_or_blank(clin.get(sext))

        for lid in lesion_ids:
            base_mask = f"mask_{lid}"
            mpath = mask_exists(io_map['masks'], base_mask)
            if not mpath:
                continue

            lesion_mask = read_mask(mpath)
            if lesion_mask is None:
                tqdm.write(f"[WARN] {pid} - Lesion {base_mask} unreadable")
                continue

            # Get targeted T{n} value (ONLY T값)
            t_val = t_values.get(lid)

            # Rule 1) T{n} > 0 → use directly
            if t_val is not None and t_val > 0:
                final_source = "targeted_T"
                final_pick = lid.replace('L', 'T')
                final_GG = t_val
                final_overlap = np.nan
                final_label = gg_to_label(t_val, cohort)

            else:
                # Rule 2) T{n} == 0 or NaN → overlap-based
                sext_overlaps = {}
                for sext, smask in sextant_masks.items():
                    frac = overlap_fraction(lesion_mask, resample_to_ref(smask, lesion_mask))
                    sext_overlaps[sext] = frac * 100.0  # percentage

                top1_name, top1_val, within = pick_topk_by_overlap(sext_overlaps, tau)

                if top1_name is None or top1_val <= 0:
                    # Fallback: no overlap
                    final_source = "fallback_benign_no_overlap"
                    final_pick = None
                    final_GG = 0
                    final_overlap = 0.0
                    final_label = 0
                else:
                    # GG tie-breaking within TAU candidates
                    best_sext = None
                    best_GG = -1
                    for s in within:
                        gg = sextant_GG.get(s)
                        if gg is not None and gg > best_GG:
                            best_GG = gg
                            best_sext = s

                    if best_sext is None:
                        # No GG found → use top1
                        final_source = "overlap_top1"
                        final_pick = top1_name
                    else:
                        # GG tie-breaking success
                        final_source = "overlap_topk_GG"
                        final_pick = best_sext

                    final_GG = sextant_GG.get(final_pick) if final_pick else None
                    final_overlap = sext_overlaps.get(final_pick, np.nan) if final_pick else np.nan
                    final_label = gg_to_label(final_GG, cohort) if final_GG is not None else None

            # Extract features
            ft2, fadc = extract_dual_modality_features(extractor, io_map['imgs'], io_map['masks'], base_mask)

            row = {
                'patient_id': pid, 'cohort': cohort, 'route': route,
                'unit': 'lesion', 'lesion_id': lid,
                'final_source': final_source,
                'final_pick': final_pick,
                'final_GG': final_GG,
                'final_label': final_label,
                'final_label_str': LABEL_STR.get(final_label),
                'final_overlap_pct': final_overlap
            }
            for k in CLINICAL_KEEP:
                row[k] = clin.get(k, '')
            rows_out.append({**row, **ft2, **fadc})
    finally:
        sextant_masks.clear()

def build_mask_all_union(masks: List[str], lesion_ids: List[str]) -> Optional[sitk.Image]:
    """Union of mask_L* on their own geometry - updated for dynamic lesion IDs"""
    ref_img = None
    union_img = None
    for lid in lesion_ids:
        mp = mask_exists(masks, f"mask_{lid}")
        if mp:
            ref_img = read_mask(mp)
            if ref_img is not None:
                break
    if ref_img is None:
        return None

    for lid in lesion_ids:
        mp = mask_exists(masks, f"mask_{lid}")
        if not mp:
            continue
        m = read_mask(mp)
        if m is None:
            continue
        m_rs = resample_to_ref(m, ref_img)
        union_img = union_masks(union_img, m_rs) if union_img is not None else m_rs
    return union_img

def build_whole_prostate(io_map) -> Optional[sitk.Image]:
    p_pz = mask_exists(io_map['masks'], 'ref_PZ')
    p_tz = mask_exists(io_map['masks'], 'ref_TZ')
    if not p_pz or not p_tz:
        return None
    mask_pz = read_mask(p_pz)
    mask_tz = read_mask(p_tz)
    if mask_pz is None or mask_tz is None:
        return None
    mask_tz_rs = resample_to_ref(mask_tz, mask_pz)
    return union_masks(mask_pz, mask_tz_rs)

def extract_features_from_mask_image(extractor, img_path: Optional[str],
                                    mask_img: Optional[sitk.Image],
                                    prefix: str) -> Dict[str,float]:
    if not img_path or mask_img is None:
        return {}
    img = read_img(img_path)
    if img is None:
        return {}
    try:
        resampled_mask = resample_to_ref(mask_img, img)
        feats = extract_features(extractor, img, resampled_mask)
        result = {f"{prefix}_{k}": v for k, v in feats.items()}
        del img, resampled_mask
        return result
    except Exception as e:
        tqdm.write(f"[ERROR] Feature extraction {prefix} failed: {e}")
        return {}

def pick_index_lesion(masks: List[str], clin: dict, lesion_ids: List[str]) -> Optional[str]:
    """Select index lesion based on PIRADS (highest) then volume (largest) - updated for dynamic IDs"""
    candidates = []
    for lid in lesion_ids:
        p = mask_exists(masks, f"mask_{lid}")
        if not p:
            continue
        mask_img = read_mask(p)
        if mask_img is None:
            continue
        vol = count_nonzero(mask_img)
        pirads = parse_int_or_blank(clin.get(f"PIRADS_{lid}"))
        # Higher PIRADS = lower rank (negative for sorting)
        pirank = -(pirads if pirads is not None else -999)
        candidates.append((pirank, -vol, f"mask_{lid}"))
    if not candidates:
        return None
    candidates.sort()  # Sort by PIRADS (high first), then volume (large first)
    return candidates[0][2]

def build_per_patient(rows_out: List[dict], pid: str, cohort: str, route: str,
                     extractor, io_map, clin: dict, lesion_ids: List[str]):
    """Updated to use dynamic lesion_ids"""
    imgs, masks = io_map['imgs'], io_map['masks']

    # Index lesion features
    idx_base = pick_index_lesion(masks, clin, lesion_ids)
    idx_feats = {}
    if idx_base:
        ft2, fadc = extract_dual_modality_features(extractor, imgs, masks, idx_base)
        idx_feats = {f"index_{k}": v for k, v in {**ft2, **fadc}.items()}

    # Mask_all union features
    mask_all_union = build_mask_all_union(masks, lesion_ids)
    mall_t2  = extract_features_from_mask_image(extractor, imgs['T2'][0] if imgs['T2'] else None,
                                                mask_all_union, 'maskall_T2')
    mall_adc = extract_features_from_mask_image(extractor, imgs['ADC'][0] if imgs['ADC'] else None,
                                                mask_all_union, 'maskall_ADC')

    # Whole prostate features
    whole = build_whole_prostate(io_map)
    w_t2  = extract_features_from_mask_image(extractor, imgs['T2'][0] if imgs['T2'] else None,
                                            whole, 'whole_T2')
    w_adc = extract_features_from_mask_image(extractor, imgs['ADC'][0] if imgs['ADC'] else None,
                                            whole, 'whole_ADC')

    del mask_all_union, whole

    row = {
        'patient_id': pid, 'cohort': cohort, 'route': route,
        'unit': 'patient', 'roi_id': 'patient',
        'index_lesion_base': idx_base or ''
    }
    for k in CLINICAL_KEEP:
        row[k] = clin.get(k, '')
    rows_out.append({**row, **idx_feats, **mall_t2, **mall_adc, **w_t2, **w_adc})

# =============== DISCOVERY =================
def discover_patients(root: str) -> List[Tuple[str, str]]:
    """
    Recursively discover patient directories containing .nrrd files.
    Returns list of (full_path, patient_id) tuples.
    """
    patient_dirs = []
    root_norm = os.path.normpath(root)

    for dirpath, _, filenames in os.walk(root):
        if any(fn.lower().endswith('.nrrd') for fn in filenames):
            rel_path = os.path.relpath(dirpath, root_norm)
            parts = rel_path.split(os.sep)

            if len(parts) == 1:
                # Single level: root/001
                numeric_part = parts[0]
                if numeric_part.isdigit():
                    numeric_part = str(int(numeric_part))  # Remove leading zeros
                pid = numeric_part
            elif len(parts) == 2:
                # Two levels: root/NEGATIVE/001
                cohort_tok = _norm_cohort_token(parts[0]) or parts[0].upper()
                numeric_part = parts[1]
                if numeric_part.isdigit():
                    numeric_part = str(int(numeric_part))
                pid = f"{cohort_tok}_{numeric_part}"
            elif len(parts) >= 3:
                # Three+ levels: root/POSITIVE/FAVORABLE/001
                cohort_tok = _norm_cohort_token(parts[-2]) or parts[-2].upper()
                numeric_part = parts[-1]
                if numeric_part.isdigit():
                    numeric_part = str(int(numeric_part))
                pid = f"{cohort_tok}_{numeric_part}"
            else:
                pid = os.path.basename(dirpath)

            patient_dirs.append((dirpath, pid))

    return sorted(patient_dirs, key=lambda x: x[1])

# =============== CSV Writer =================
def write_csv_pd(path: str, rows: List[dict]):
    if not rows:
        print(f"[WARN] No data to save for: {os.path.basename(path)}", file=sys.stderr, flush=True)
        return
    try:
        pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    except Exception as e:
        print(f"[ERROR] Failed to save CSV {path}: {e}", file=sys.stderr, flush=True)

# =============== MAIN =================
def main():
    ap = argparse.ArgumentParser(
        description='Radiomics Analysis Pipeline (ADCgrid-free v4.0.3, integrated label assignment)'
    )
    ap.add_argument('--root', required=True,
                   help='Root folder containing patient subfolders (pre-resampled to [1.0,1.0,3.0]mm)')
    ap.add_argument('--ref_csv', required=True, help='Reference standard CSV path')
    ap.add_argument('--pyrad_params', default='',
                   help='Optional PyRadiomics YAML params (resampling should be OFF)')
    ap.add_argument('--outdir', required=True, help='Output folder for CSVs')
    ap.add_argument('--tau', type=float, default=5.0,
                   help='TAU threshold in percentage points for overlap tie-breaking (default: 5.0)')
    ap.add_argument('--pos_label_unknown_cohort', type=int, choices=[1,2], default=1,
                   help='Default positive label')
    ap.add_argument('--dump_qc', action='store_true', help='Save QC csv files')
    ap.add_argument('--dump_qc_dice', action='store_true', help='Add Dice/Jaccard to QC')
    ap.add_argument('--dump_dirs', action='store_true', help='Write discovered directory list')
    ap.add_argument('--resume_from', type=int, default=0, help='Skip first N patients')
    ap.add_argument('--cache_flush_every', type=int, default=0,
                   help='Flush caches every N patients (0=never)')
    ap.add_argument('--check_spacing', choices=['off','warn','enforce'], default='warn',
                   help='Verify images have expected spacing: off/warn/enforce')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Logging setup
    log_path = os.path.join(args.outdir, 'processing.log')
    tee = _StderrTee(log_path)
    sys.stderr = tee
    print = functools.partial(builtins.print, file=sys.stderr, flush=True)

    print(f"[INFO] Radiomics Pipeline v4.0.3 (ADCgrid-free, integrated label assignment)")
    print(f"[INFO] Expected spacing: {EXPECTED_SPACING} mm (tolerance: {SPACING_TOLERANCE}mm)")
    print(f"[INFO] Spacing check mode: {args.check_spacing}")
    print(f"[INFO] TAU threshold: {args.tau}%p (overlap tie-breaking)")
    print(f"[INFO] Starting analysis in {args.root}")

    # Read reference CSV
    ref_by_id, key_col = read_csv_indexed_anykey(args.ref_csv)
    print(f"[DEBUG] CSV key column: '{key_col}'")
    print(f"[DEBUG] CSV total aliases created: {len(ref_by_id)}")
    print(f"[DEBUG] Sample CSV aliases (first 20): {list(ref_by_id.keys())[:20]}")

    extractor = make_extractor(args.pyrad_params)

    per_sextant_rows, per_lesion_rows, per_patient_rows = [], [], []
    qc_overlap, qc_volume, qc_missing = [], [], []
    failed_patients: List[Tuple[str,str]] = []

    # Discover patients
    patient_info = discover_patients(args.root)

    # Dump discovered directories
    if args.dump_dirs:
        out_txt = os.path.join(args.outdir, 'discovered_patient_dirs.txt')
        with open(out_txt, 'w', encoding='utf-8') as f:
            f.write("Index\tPatient_ID\tFull_Path\n")
            for i, (pdir, pid) in enumerate(patient_info, 1):
                f.write(f"{i:03d}\t{pid}\t{pdir}\n")
        print(f"[INFO] Discovered {len(patient_info)} patients → {out_txt}")

    total_patients = len(patient_info)
    print(f"[INFO] Total patients: {total_patients}")

    matched_pids = set()

    # Process patients
    pbar = tqdm(total=total_patients, desc="Processing", file=sys.stderr)
    for idx, (pdir, pid) in enumerate(patient_info, start=1):
        if args.resume_from > 0 and idx <= args.resume_from:
            if idx == 1 or idx % 10 == 0 or idx == args.resume_from:
                pbar.set_description(f"[{idx}/{total_patients}] (skipped)")
            pbar.update(1)
            continue

        pbar.set_description(f"[{idx}/{total_patients}] {pid[:24]}")

        try:
            clin = ref_by_id.get(pid)
            match_key = pid if clin else None

            if not clin:
                tqdm.write(f"[WARN] {pid}: No CSV match found")
                failed_patients.append((pid, "Not found in reference CSV"))
                pbar.update(1)
                continue

            matched_pids.add(match_key)
            if len(matched_pids) <= 5:
                tqdm.write(f"[MATCH] {pid} ← CSV key '{match_key}'")

            # Case-insensitive clinical field lookup
            cohort = str(clin.get('cohort', clin.get('Cohort', ''))).strip()
            route  = str(clin.get('route',  clin.get('Route',  ''))).strip().upper()

            fm = find_images_and_masks(pdir)
            io_map = {'imgs': {'T2': fm['T2'], 'ADC': fm['ADC']}, 'masks': fm['MASKS']}

            # Discover lesion IDs dynamically
            lesion_ids = discover_lesion_ids(fm['MASKS'])

            # Spacing check (optional)
            if args.check_spacing != 'off':
                for modality in ['T2', 'ADC']:
                    if io_map['imgs'][modality]:
                        img = read_img(io_map['imgs'][modality][0])
                        if img is not None and not verify_spacing(img):
                            msg = f"[{modality}] {pid}: Unexpected spacing {img.GetSpacing()} vs {EXPECTED_SPACING}"
                            if args.check_spacing == 'enforce':
                                raise RuntimeError(msg)
                            else:
                                tqdm.write(f"[WARN] {msg}")

            # QC
            if args.dump_qc:
                run_qc_for_patient(pid, cohort, fm['MASKS'], qc_overlap, qc_volume,
                                   qc_missing, args.dump_qc_dice, lesion_ids)

            # Sextant GG for per-sextant task
            sextant_GG = {s: parse_int_or_blank(clin.get(s)) for s in SEXTANTS}

            # Targeted GG (T{n})만 준비 (우선순위 판단은 오직 T만 사용)
            t_values = {lid: parse_int_or_blank(clin.get(lid.replace('L', 'T')))
                        for lid in lesion_ids}

            # Analyses
            build_per_sextant(per_sextant_rows, pid, cohort, route, sextant_GG,
                              extractor, io_map, clin, args.pos_label_unknown_cohort)
            build_per_lesion(per_lesion_rows, pid, cohort, route, t_values,
                             extractor, io_map, clin, args.pos_label_unknown_cohort, lesion_ids, args.tau)
            build_per_patient(per_patient_rows, pid, cohort, route, extractor, io_map, clin, lesion_ids)

        except Exception as e:
            failed_patients.append((pid, str(e)))
            tqdm.write(f"[ERROR] {pid} failed: {e}")
            import traceback
            traceback.print_exc()

        if args.cache_flush_every > 0 and (idx % args.cache_flush_every == 0):
            clear_caches()

        pbar.update(1)

    pbar.close()

    # Summary statistics
    print(f"\n[SUMMARY] Successfully matched: {len(matched_pids)}/{total_patients} patients")
    print(f"[SUMMARY] Per-sextant rows: {len(per_sextant_rows)}")
    print(f"[SUMMARY] Per-lesion rows: {len(per_lesion_rows)}")
    print(f"[SUMMARY] Per-patient rows: {len(per_patient_rows)}")

    # Save outputs
    if args.dump_qc:
        if qc_overlap:
            write_csv_pd(os.path.join(args.outdir,'qc_lesion_overlap.csv'), qc_overlap)
        if qc_volume:
            write_csv_pd(os.path.join(args.outdir,'qc_mask_volume.csv'), qc_volume)
        if qc_missing:
            write_csv_pd(os.path.join(args.outdir,'qc_missing_mask.csv'), qc_missing)
        print('[OK] QC files saved.')

    write_csv_pd(os.path.join(args.outdir, 'per_sextant_features.csv'), per_sextant_rows)
    write_csv_pd(os.path.join(args.outdir, 'per_lesion_features.csv'), per_lesion_rows)
    write_csv_pd(os.path.join(args.outdir, 'per_patient_features.csv'), per_patient_rows)

    if failed_patients:
        pd.DataFrame(failed_patients, columns=['patient_id','error']).to_csv(
            os.path.join(args.outdir, 'failed_cases.csv'), index=False, encoding='utf-8-sig')
        print(f"[WARN] {len(failed_patients)} patients failed → failed_cases.csv")

    print('[OK] Analysis done.')

    # Cleanup
    try:
        sys.stderr.flush()
    finally:
        tee.close()
        sys.stderr = sys.__stderr__

if __name__ == '__main__':
    main()
