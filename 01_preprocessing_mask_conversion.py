#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
regen_masks_from_seg.py
- 원본 환자 폴더(각 폴더에 T2/ADC + 세그멘테이션 파일 존재)에서
  PyRadiomics용 바이너리 마스크를 생성/교체합니다.
- 출력: ref_PZ.nrrd, ref_TZ.nrrd, mask_L{1..}.nrrd, mask_all.nrrd (UInt8, 0/1)
- 기존 동일 파일이 있으면 .bak 백업 후 덮어씁니다.
- Slicer 헤드리스(--no-main-window)에서도 안전하게 동작합니다.

사용 예:
# Slicer CLI command (paths anonymized)
# Slicer CLI command (paths anonymized)
# Slicer CLI command (paths anonymized)
"""

import os, re, sys, shutil
import slicer

# ----------------------------------
# 설정
# ----------------------------------
OVERWRITE = True   # True: 기존 파일을 .bak 백업 후 교체
MAKE_MASK_ALL = True

LESION_PATTERNS = [
    r"\blesion\s*(\d+)\b",
    r"\bl\s*(\d+)\b",
    r"\bpi[-\s]?rads\s*(\d+)\b",
    r"\btarget\s*(\d+)\b",
]
PZ_PATTERNS = [r"\bpz\b", r"prostate\s*pz"]
TZ_PATTERNS = [r"\btz\b", r"prostate\s*tz"]

IMG_EXTS = (".nrrd",".nii",".nii.gz",".mha",".mhd")


# ----------------------------------
# 유틸
# ----------------------------------
def log(msg):
    try:
        print(msg, flush=True)
    except Exception:
        pass
    # headless에서도 안전한 이벤트 펌프 (없으면 무시)
    try:
        import qt
        qt.QApplication.processEvents()
    except Exception:
        pass

def backup_if_exists(path):
    if os.path.exists(path):
        bak = path + ".bak"
        try:
            if os.path.exists(bak):
                os.remove(bak)
            shutil.move(path, bak)
            log(f"[BAK ] {os.path.basename(path)} -> {os.path.basename(bak)}")
        except Exception as e:
            log(f"[WARN] backup failed: {path}: {e}")

def save_binary(labelmapNode, outPath):
    os.makedirs(os.path.dirname(outPath), exist_ok=True)
    if os.path.exists(outPath):
        if OVERWRITE:
            backup_if_exists(outPath)
        else:
            log(f"[SKIP] exists: {outPath}")
            return True
    ok = slicer.util.saveNode(labelmapNode, outPath)
    log(f"[SAVE] {outPath} -> {'OK' if ok else 'FAIL'}")
    return ok

def find_images(folder):
    files = os.listdir(folder)
    t2 = sorted([f for f in files if re.search(r"t2", f, re.I) and f.lower().endswith(IMG_EXTS)])
    adc = sorted([f for f in files if re.search(r"adc", f, re.I) and f.lower().endswith(IMG_EXTS)])
    t2p = os.path.join(folder, t2[0]) if t2 else None
    adcp = os.path.join(folder, adc[0]) if adc else None
    return t2p, adcp

def find_seg(folder):
    """
    우선순위 높게: seg.seg.nrrd / seg.nrrd / Segmentation*.seg.nrrd / *seg*.nrrd / *segmentation*.nrrd
    (mask_/ref_/sextant_ 로 시작하는 마스크 파일은 제외)
    """
    cands = []
    for f in os.listdir(folder):
        fl = f.lower()
        if not fl.endswith(".nrrd"):
            continue
        if fl.startswith(("mask_","ref_","sextant_")):
            continue
        if ("seg" in fl) or ("segmentation" in fl):
            cands.append(os.path.join(folder,f))

    def score(p):
        b = os.path.basename(p).lower()
        if b == "seg.seg.nrrd": return 0
        if b == "seg.nrrd": return 1
        if b.startswith("segmentation") and b.endswith(".seg.nrrd"): return 2
        if "segmentation" in b: return 3
        if "seg" in b: return 4
        return 9

    cands.sort(key=lambda p: (score(p), os.path.basename(p)))
    return cands[0] if cands else None

def ensure_uint8_binary(labelmapNode):
    import sitkUtils, SimpleITK as sitk, numpy as np
    img = sitkUtils.PullVolumeFromSlicer(labelmapNode)
    arr = sitk.GetArrayFromImage(img)
    arr = (arr > 0).astype(np.uint8)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    newNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", labelmapNode.GetName()+"_u8")
    sitkUtils.PushVolumeToSlicer(out, targetNode=newNode)
    slicer.mrmlScene.RemoveNode(labelmapNode)
    return newNode

def export_segments_to_labelmap(segNode, segIDs, refNode, name="LM"):
    import vtk
    lmNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
    ids = vtk.vtkStringArray()
    for sid in segIDs:
        ids.InsertNextValue(sid)
    slicer.vtkSlicerSegmentationsModuleLogic.ExportSegmentsToLabelmapNode(segNode, ids, lmNode, refNode)
    lmNode = ensure_uint8_binary(lmNode)
    return lmNode

def merge_labelmaps(aNode, bNode, name="Merged"):
    merged = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
    slicer.modules.segmentations.logic().MergeLabelMapWithLabelMap(aNode, bNode, merged)
    merged = ensure_uint8_binary(merged)
    return merged

def split_and_save_segments(segNode, refNode, outDir):
    """
    segNode의 세그멘트들을 탐색해:
      - PZ   → ref_PZ.nrrd (여러 조각이면 합침)
      - TZ   → ref_TZ.nrrd (여러 조각이면 합침)
      - 병변 → mask_L1.nrrd, mask_L2.nrrd ... (자동 인덱싱)
      - 합집합 → mask_all.nrrd (옵션)
    """
    import vtk
    seg = segNode.GetSegmentation()
    n = seg.GetNumberOfSegments()
    if n == 0:
        log("[WARN] segmentation has 0 segments")
        return

    pz_node = None
    tz_node = None
    lesions = []        # list of (idx, labelmapNode)
    used_idx = set()

    def match_any(patterns, text):
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                return m
        return None

    for i in range(n):
        sid = seg.GetNthSegmentID(i)
        name = seg.GetSegment(sid).GetName().strip()
        low  = name.lower()

        # 1) PZ / TZ
        if match_any(PZ_PATTERNS, low):
            lm = export_segments_to_labelmap(segNode, [sid], refNode, name=f"LM_{name}")
            pz_node = merge_labelmaps(pz_node, lm, "PZ_merged") if pz_node else ensure_uint8_binary(lm)
            continue

        if match_any(TZ_PATTERNS, low):
            lm = export_segments_to_labelmap(segNode, [sid], refNode, name=f"LM_{name}")
            tz_node = merge_labelmaps(tz_node, lm, "TZ_merged") if tz_node else ensure_uint8_binary(lm)
            continue

        # 2) Lesion index 추출
        lesion_idx = None
        for pat in LESION_PATTERNS:
            m = re.search(pat, low)
            if m:
                try:
                    lesion_idx = int(m.group(1))
                except Exception:
                    lesion_idx = None
                break
        if lesion_idx is None:
            # 이름에 번호가 없으면 자동 증가 인덱스 부여
            lesion_idx = 1
            while lesion_idx in used_idx:
                lesion_idx += 1

        lm = export_segments_to_labelmap(segNode, [sid], refNode, name=f"LM_{name}")
        lesions.append((lesion_idx, lm))
        used_idx.add(lesion_idx)

    # 저장 (기존 파일 백업 후 교체)
    if pz_node:
        save_binary(pz_node, os.path.join(outDir, "ref_PZ.nrrd"))
    if tz_node:
        save_binary(tz_node, os.path.join(outDir, "ref_TZ.nrrd"))

    lesions.sort(key=lambda x: x[0])
    for idx, lm in lesions:
        save_binary(lm, os.path.join(outDir, f"mask_L{idx}.nrrd"))

    # 합집합 저장
    if MAKE_MASK_ALL and lesions:
        union = lesions[0][1]
        for idx, lm in lesions[1:]:
            union = merge_labelmaps(union, lm, "LesionUnion")
        save_binary(union, os.path.join(outDir, "mask_all.nrrd"))

def process_folder(folder):
    log(f"=== Processing: {folder} ===")
    if not os.path.isdir(folder):
        log("! Not a directory")
        return 1

    # 참조 볼륨(T2 우선, 없으면 ADC)
    t2p, adcp = find_images(folder)
    ref_path = t2p or adcp
    if not ref_path:
        log("! No T2/ADC image found")
        return 0

    refNode = slicer.util.loadVolume(ref_path)
    if refNode is None:
        log("! Failed to load reference image")
        return 1

    # 세그 찾기/로드
    seg_path = find_seg(folder)
    if not seg_path:
        log("! No segmentation file found")
        return 0
    log(f"[SEG] {os.path.basename(seg_path)}")

    segNode = slicer.util.loadSegmentation(seg_path)
    if segNode is None:
        # 라벨맵으로 저장되어 있을 수도 있음
        lmNode = slicer.util.loadLabelVolume(seg_path)
        if lmNode is None:
            log("! Failed to load segmentation/labelmap.")
            return 1
        segNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode","SegFromLabel")
        slicer.vtkSlicerSegmentationsModuleLogic.ImportLabelmapToSegmentationNode(lmNode, segNode)
        slicer.mrmlScene.RemoveNode(lmNode)

    # 분리/저장
    split_and_save_segments(segNode, refNode, folder)
    log(">> Done.")
    return 0

def main():
    args = sys.argv
    if "--folder" not in args:
        log("Usage: # Slicer CLI command (paths anonymized)
        slicer.app.exit(1); return
    folder = args[args.index("--folder")+1]
    rc = process_folder(folder)
    slicer.app.exit(rc)

if __name__ == "__main__":
    main()
