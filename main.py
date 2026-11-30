import json
import os
import re
import shutil
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from helmet_cnn import HelmetCNNPipeline
from helmet_traditional import HelmetTraditionalPipeline
from pipeline import hieu_chinh_gamma, loc_doi_tuong

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "best_detection_config.json").read_text(encoding="utf-8"))
CNN_WEIGHTS_PATH = ROOT / os.getenv("CNN_WEIGHTS", "VGG16_HELMET_DETECT.pth")
CACHE_DIR = ROOT / ".cache_test_subset"
DEFAULT_DRIVE_URL = "https://drive.google.com/file/d/1radJiYtcg5xtd2dlydRVnB1U8ddwsMYR/view?usp=sharing"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_ZIP_BYTES = 350 * 1024 * 1024

TRACK5_CLASS_NAMES = {
    0: "motorbike",
    1: "DHelmet",
    2: "DNoHelmet",
    3: "P1Helmet",
    4: "P1NoHelmet",
    5: "P2Helmet",
    6: "P2NoHelmet",
    7: "P0Helmet",
    8: "P0NoHelmet",
}
TRACK5_HELMET_IDS = {1, 3, 5, 7}
TRACK5_NOHELMET_IDS = {2, 4, 6, 8}

app = FastAPI(title="HELMET//VISION")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

lock = threading.Lock()
zip_lock = threading.Lock()
model = None
cnn_pipeline: HelmetCNNPipeline | None = None
trad_pipeline = HelmetTraditionalPipeline(ROOT)


def load_model():
    global model
    if model is None:
        from ultralytics import YOLO
        weight_name = os.getenv("YOLO_WEIGHTS", CFG["model"])
        local_w = ROOT / weight_name
        model = YOLO(str(local_w if local_w.exists() else weight_name))
    return model


def load_cnn_pipeline() -> HelmetCNNPipeline:
    global cnn_pipeline
    if cnn_pipeline is None:
        cnn_pipeline = HelmetCNNPipeline(CNN_WEIGHTS_PATH)
    return cnn_pipeline


def _validate_params(
    mode: str,
    gamma: float | None,
    conf_nguoi: float | None,
    conf_xe: float | None,
    nguong_ngang: float | None,
    nguong_doc: float | None,
    tau_nohelmet: float | None,
) -> tuple[str, dict]:
    mode = (mode or "cnn").strip().lower()
    if mode not in ("cnn", "traditional", "none"):
        raise HTTPException(422, f"Chế độ mô hình không hợp lệ: {mode}")

    cfg = dict(CFG)
    if gamma is not None:
        if not (0.1 <= gamma <= 3.0):
            raise HTTPException(422, "Tham số gamma phải nằm trong đoạn [0.1, 3.0]")
        cfg["gamma"] = gamma

    for k, v in [
        ("conf_nguoi", conf_nguoi),
        ("conf_xe", conf_xe),
        ("nguong_ngang", nguong_ngang),
        ("nguong_doc", nguong_doc),
    ]:
        if v is not None:
            if not (cfg["conf_cache"] if k.startswith("conf") else 0) <= v <= 1:
                raise HTTPException(422, f"Tham số không hợp lệ: {k}")
            cfg[k] = v

    if tau_nohelmet is not None and not (0.05 <= tau_nohelmet <= 0.95):
        raise HTTPException(422, "Ngưỡng tau_nohelmet phải nằm trong đoạn [0.05, 0.95]")

    return mode, cfg


def _parse_track5_label_file(lbl_path: Path, w_img: int | None = None, h_img: int | None = None) -> dict:
    if not lbl_path.exists():
        return {"has_label": False, "riders": [], "counts": {"riders": 0, "helmet": 0, "no_helmet": 0}}

    riders = []
    n_hel, n_noh = 0, 0
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        if cid not in TRACK5_HELMET_IDS and cid not in TRACK5_NOHELMET_IDS:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        gt_cls = 1 if cid in TRACK5_HELMET_IDS else 0
        if gt_cls == 1:
            n_hel += 1
        else:
            n_noh += 1

        bbox = None
        if w_img is not None and h_img is not None:
            x1 = max(0.0, (xc - bw / 2.0) * w_img)
            y1 = max(0.0, (yc - bh / 2.0) * h_img)
            x2 = min(float(w_img), (xc + bw / 2.0) * w_img)
            y2 = min(float(h_img), (yc + bh / 2.0) * h_img)
            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

        riders.append({
            "gt_cls": gt_cls,
            "gt_label": "Helmet" if gt_cls == 1 else "NoHelmet",
            "raw_cls_id": cid,
            "raw_cls_name": TRACK5_CLASS_NAMES.get(cid, str(cid)),
            "bbox": bbox,
        })

    return {
        "has_label": True,
        "riders": riders,
        "counts": {
            "riders": len(riders),
            "helmet": n_hel,
            "no_helmet": n_noh,
        },
    }


def _run_detection_on_bytes(raw: bytes, mode: str, cfg: dict, tau_nohelmet: float | None) -> dict:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh vượt quá 20 MB")
    if not raw:
        raise HTTPException(400, "Ảnh rỗng")

    try:
        anh = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        anh = None
    if anh is None:
        raise HTTPException(400, "Không đọc được ảnh")

    start = time.perf_counter()
    try:
        with lock:
            t_det0 = time.perf_counter()
            result = load_model().predict(
                source=hieu_chinh_gamma(anh, cfg["gamma"]),
                conf=cfg["conf_cache"],
                iou=cfg["nms_iou"],
                imgsz=cfg["imgsz"],
                classes=[0, 3],
                verbose=False,
            )[0]
            nguoi, xe = [], []
            for box in result.boxes:
                item = {"bbox": box.xyxy[0].cpu().tolist(), "confidence": float(box.conf.item())}
                if int(box.cls.item()) == 0:
                    nguoi.append(item)
                elif int(box.cls.item()) == 3:
                    xe.append(item)
            persons, motorcycles, riders = loc_doi_tuong(nguoi, xe, cfg)
            det_ms = round((time.perf_counter() - t_det0) * 1000, 2)

            t_cls0 = time.perf_counter()
            helmet_cls = None
            if mode == "cnn":
                helmet_cls = load_cnn_pipeline().classify_riders(anh, riders, tau_nohelmet=tau_nohelmet)
            elif mode == "traditional":
                helmet_cls = trad_pipeline.classify_riders(anh, riders)
            cls_ms = round((time.perf_counter() - t_cls0) * 1000, 2)
    except Exception as e:
        raise HTTPException(500, "Lỗi xử lý mô hình: " + str(e)) from e

    if helmet_cls and helmet_cls.get("available"):
        by_id = {rr["rider_id"]: rr for rr in helmet_cls.get("riders", [])}
        for r in riders:
            rr = by_id.get(r["id"])
            if rr:
                r["helmet_pred_cls"] = rr["pred_cls"]
                r["helmet_label"] = rr["pred_label"]
                r["helmet_conf"] = rr["confidence"]
                r["p_helmet"] = rr["p_helmet"]
                r["p_nohelmet"] = rr["p_nohelmet"]
                r["def_head_bbox"] = rr.get("def_head_bbox")
                r["pose_head_bbox"] = rr.get("pose_head_bbox")
                r["pose_tier"] = rr.get("pose_tier")
                r["scene"] = rr.get("scene")

    h, w = anh.shape[:2]
    total_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "width": w,
        "height": h,
        "mode": mode,
        "persons": persons,
        "motorcycles": motorcycles,
        "riders": riders,
        "counts": {
            "persons": len(persons),
            "motorcycles": len(motorcycles),
            "riders": len(riders),
            "helmet": helmet_cls["summary"]["helmet"] if (helmet_cls and helmet_cls.get("available")) else None,
            "no_helmet": helmet_cls["summary"]["no_helmet"] if (helmet_cls and helmet_cls.get("available")) else None,
        },
        "duration_ms": total_ms,
        "stage_timings_ms": {
            "yolo_detect_ms": det_ms,
            "classifier_ms": cls_ms,
            "total_ms": total_ms,
        },
        "config": cfg,
        "helmet_classification": helmet_cls,
    }


def _extract_drive_file_id(url: str) -> str | None:
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    if "id" in qs and qs["id"]:
        return qs["id"][0]
    if re.fullmatch(r"[a-zA-Z0-9_-]{20,}", url.strip()):
        return url.strip()
    return None


def _scan_dataset_dir(items_dir: Path, dataset_id: str) -> list[dict]:
    imgs = {}
    lbls = {}
    for p in items_dir.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp"):
            imgs[p.stem] = p
        elif ext == ".txt":
            lbls[p.stem] = p

    items = []
    for stem in sorted(imgs.keys()):
        img_p = imgs[stem]
        lbl_p = lbls.get(stem)
        gt_info = _parse_track5_label_file(lbl_p) if lbl_p else {"has_label": False, "counts": {"riders": 0, "helmet": 0, "no_helmet": 0}}
        items.append({
            "stem": stem,
            "filename": img_p.name,
            "image_url": f"/dataset/image/{dataset_id}/{stem}",
            "has_label": gt_info["has_label"],
            "gt_riders": gt_info["counts"]["riders"],
            "gt_helmet": gt_info["counts"]["helmet"],
            "gt_nohelmet": gt_info["counts"]["no_helmet"],
        })
    return items


def _resolve_cached_files(dataset_id: str, stem: str) -> tuple[Path, Path | None]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", dataset_id) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", stem):
        raise HTTPException(400, "Định danh ảnh không hợp lệ")
    items_dir = CACHE_DIR / dataset_id / "items"
    if not items_dir.exists():
        raise HTTPException(404, "Chưa tải bộ dữ liệu này trên máy chủ")

    img_path = None
    lbl_path = None
    for p in items_dir.rglob(f"{stem}.*"):
        if not p.is_file() or p.stem != stem:
            continue
        ext = p.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp") and img_path is None:
            img_path = p
        elif ext == ".txt":
            lbl_path = p

    if img_path is None:
        raise HTTPException(404, f"Không tìm thấy ảnh: {stem}")
    return img_path, lbl_path


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": CFG["model"],
        "model_loaded": model is not None,
        "cnn_weights_present": CNN_WEIGHTS_PATH.exists(),
        "cnn_loaded": cnn_pipeline is not None,
        "traditional_available": trad_pipeline.is_available(),
    }


@app.get("/config")
def config():
    cnn_meta = None
    if CNN_WEIGHTS_PATH.exists():
        try:
            with lock:
                cnn_meta = load_cnn_pipeline().get_metadata()
        except Exception as e:
            cnn_meta = {"error": str(e)}
    return {
        **CFG,
        "default_drive_url": DEFAULT_DRIVE_URL,
        "tau_nohelmet": cnn_meta.get("best_th_nohelmet", 0.38) if isinstance(cnn_meta, dict) else 0.38,
        "classifiers": {
            "cnn": cnn_meta,
            "traditional": trad_pipeline.get_metadata(),
        },
    }


@app.post("/dataset/load-drive")
def load_drive_dataset(
    drive_url: str = Form(DEFAULT_DRIVE_URL),
    force: bool = Form(False),
):
    drive_url = (drive_url or DEFAULT_DRIVE_URL).strip()
    file_id = _extract_drive_file_id(drive_url)
    if file_id:
        dataset_id = f"gdrive_{file_id[:28]}"
        download_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    else:
        parsed = urlparse(drive_url)
        if parsed.scheme not in ("http", "https"):
            raise HTTPException(422, "Link Google Drive hoặc URL file .zip không hợp lệ")
        dataset_id = "url_" + re.sub(r"[^a-zA-Z0-9]", "", parsed.path[-24:] or "zip")
        download_url = drive_url

    ds_root = CACHE_DIR / dataset_id
    items_dir = ds_root / "items"
    zip_path = ds_root / "archive.zip"

    with zip_lock:
        if force and ds_root.exists():
            shutil.rmtree(ds_root, ignore_errors=True)

        cached = False
        if items_dir.exists():
            existing = _scan_dataset_dir(items_dir, dataset_id)
            if existing:
                cached = True
                return {
                    "dataset_id": dataset_id,
                    "cached": cached,
                    "total_images": len(existing),
                    "total_labeled": sum(1 for x in existing if x["has_label"]),
                    "items": existing,
                }

        ds_root.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(download_url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp, open(zip_path, "wb") as out_f:
                total = 0
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ZIP_BYTES:
                        raise HTTPException(413, "File .zip vượt quá giới hạn 350 MB")
                    out_f.write(chunk)
        except HTTPException:
            raise
        except Exception as e:
            shutil.rmtree(ds_root, ignore_errors=True)
            raise HTTPException(400, f"Không tải được file .zip từ Google Drive: {e}") from e

        if not zipfile.is_zipfile(zip_path):
            shutil.rmtree(ds_root, ignore_errors=True)
            raise HTTPException(
                400,
                "File tải về không phải định dạng .zip hợp lệ (hãy kiểm tra quyền chia sẻ 'Bất kỳ ai có liên kết' trên Drive).",
            )

        items_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                safe_name = Path(member.filename).name
                if not safe_name or safe_name.startswith("."):
                    continue
                ext = Path(safe_name).suffix.lower()
                if ext in (".png", ".jpg", ".jpeg", ".webp", ".txt"):
                    target = items_dir / safe_name
                    with zf.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        zip_path.unlink(missing_ok=True)
        items = _scan_dataset_dir(items_dir, dataset_id)
        if not items:
            shutil.rmtree(ds_root, ignore_errors=True)
            raise HTTPException(400, "Không tìm thấy ảnh (.png/.jpg) nào trong file .zip")

    return {
        "dataset_id": dataset_id,
        "cached": False,
        "total_images": len(items),
        "total_labeled": sum(1 for x in items if x["has_label"]),
        "items": items,
    }


@app.get("/dataset/image/{dataset_id}/{stem}")
def get_dataset_image(dataset_id: str, stem: str):
    img_path, _ = _resolve_cached_files(dataset_id, stem)
    return FileResponse(img_path)


@app.post("/dataset/detect-item")
def detect_dataset_item(
    dataset_id: str = Form(...),
    stem: str = Form(...),
    mode: str = Form("cnn"),
    gamma: float | None = Form(None),
    conf_nguoi: float | None = Form(None),
    conf_xe: float | None = Form(None),
    nguong_ngang: float | None = Form(None),
    nguong_doc: float | None = Form(None),
    tau_nohelmet: float | None = Form(None),
):
    mode, cfg = _validate_params(mode, gamma, conf_nguoi, conf_xe, nguong_ngang, nguong_doc, tau_nohelmet)
    img_path, lbl_path = _resolve_cached_files(dataset_id, stem)
    raw = img_path.read_bytes()
    res = _run_detection_on_bytes(raw, mode, cfg, tau_nohelmet)
    gt = (
        _parse_track5_label_file(lbl_path, w_img=res["width"], h_img=res["height"])
        if lbl_path
        else {"has_label": False, "riders": [], "counts": {"riders": 0, "helmet": 0, "no_helmet": 0}}
    )
    res["ground_truth"] = gt
    res["stem"] = stem
    res["image_url"] = f"/dataset/image/{dataset_id}/{stem}"
    return res


@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    mode: str = Form("cnn"),
    gamma: float | None = Form(None),
    conf_nguoi: float | None = Form(None),
    conf_xe: float | None = Form(None),
    nguong_ngang: float | None = Form(None),
    nguong_doc: float | None = Form(None),
    tau_nohelmet: float | None = Form(None),
):
    mode, cfg = _validate_params(mode, gamma, conf_nguoi, conf_xe, nguong_ngang, nguong_doc, tau_nohelmet)
    raw = file.file.read(MAX_IMAGE_BYTES + 1)
    return _run_detection_on_bytes(raw, mode, cfg, tau_nohelmet)


@app.post("/detect-url")
def detect_url(
    url: str = Form(...),
    mode: str = Form("cnn"),
    gamma: float | None = Form(None),
    conf_nguoi: float | None = Form(None),
    conf_xe: float | None = Form(None),
    nguong_ngang: float | None = Form(None),
    nguong_doc: float | None = Form(None),
    tau_nohelmet: float | None = Form(None),
):
    mode, cfg = _validate_params(mode, gamma, conf_nguoi, conf_xe, nguong_ngang, nguong_doc, tau_nohelmet)
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(422, "URL ảnh phải bắt đầu bằng http:// hoặc https://")

    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "Mozilla/5.0 (HelmetVision/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(MAX_IMAGE_BYTES + 1)
    except Exception as e:
        raise HTTPException(400, f"Không tải được ảnh từ URL: {e}") from e

    return _run_detection_on_bytes(raw, mode, cfg, tau_nohelmet)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
