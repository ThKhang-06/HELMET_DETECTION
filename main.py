import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from helmet_cnn import HelmetCNNPipeline
from helmet_traditional import HelmetTraditionalPipeline
from pipeline import hieu_chinh_gamma, loc_doi_tuong

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "best_detection_config.json").read_text(encoding="utf-8"))
CNN_WEIGHTS_PATH = ROOT / os.getenv("CNN_WEIGHTS", "VGG16_HELMET_DETECT.pth")
MAX_IMAGE_BYTES = 20 * 1024 * 1024

app = FastAPI(title="HELMET//VISION")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

lock = threading.Lock()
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
        "tau_nohelmet": cnn_meta.get("best_th_nohelmet", 0.38) if isinstance(cnn_meta, dict) else 0.38,
        "classifiers": {
            "cnn": cnn_meta,
            "traditional": trad_pipeline.get_metadata(),
        },
    }


@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    mode: str = Form("cnn"),
    conf_nguoi: float | None = Form(None),
    conf_xe: float | None = Form(None),
    nguong_ngang: float | None = Form(None),
    nguong_doc: float | None = Form(None),
    tau_nohelmet: float | None = Form(None),
):
    mode, cfg = _validate_params(mode, conf_nguoi, conf_xe, nguong_ngang, nguong_doc, tau_nohelmet)
    raw = file.file.read(MAX_IMAGE_BYTES + 1)
    return _run_detection_on_bytes(raw, mode, cfg, tau_nohelmet)


@app.post("/detect-url")
def detect_url(
    url: str = Form(...),
    mode: str = Form("cnn"),
    conf_nguoi: float | None = Form(None),
    conf_xe: float | None = Form(None),
    nguong_ngang: float | None = Form(None),
    nguong_doc: float | None = Form(None),
    tau_nohelmet: float | None = Form(None),
):
    mode, cfg = _validate_params(mode, conf_nguoi, conf_xe, nguong_ngang, nguong_doc, tau_nohelmet)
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
