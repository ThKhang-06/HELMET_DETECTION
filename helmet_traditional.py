from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

SVM_CANDIDATE_FILES = [
    "SVM_HELMET_DETECT.joblib",
    "SVM_HELMET_DETECT.pkl",
    "svm_helmet_model.joblib",
    "svm_helmet_model.pkl",
]


class HelmetTraditionalPipeline:
    """
    Điểm tích hợp nhánh Truyền thống (HOG + HSV + SVM) của thành viên cùng nhóm.
    - Tự động dò file model SVM (.joblib / .pkl) trong thư mục dự án nếu đã được thêm vào.
    - Khi chưa có file trọng số SVM, giữ nguyên kết quả phát hiện người đi xe máy (Giai đoạn 1)
      và trả trạng thái rõ ràng cho giao diện Web.
    """

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.weight_path = self._find_weight_file()
        self.bundle = None
        if self.weight_path is not None:
            import joblib
            self.bundle = joblib.load(self.weight_path)

    def _find_weight_file(self) -> Path | None:
        for name in SVM_CANDIDATE_FILES:
            p = self.root / name
            if p.exists():
                return p
        return None

    def is_available(self) -> bool:
        return self.bundle is not None

    def get_metadata(self) -> dict:
        return {
            "mode": "traditional",
            "available": self.is_available(),
            "model_file": self.weight_path.name if self.weight_path else None,
            "expected_files": SVM_CANDIDATE_FILES,
            "description": "Phương pháp truyền thống (Cắt vùng đầu + Đặc trưng HOG/HSV + SVM)",
        }

    def classify_riders(self, img_bgr: np.ndarray, riders: list[dict]) -> dict:
        # Refresh lookup in case teammate drops the weight file while server is running
        if self.bundle is None:
            self.weight_path = self._find_weight_file()
            if self.weight_path is not None:
                import joblib
                self.bundle = joblib.load(self.weight_path)

        if self.bundle is None:
            return {
                "mode": "traditional",
                "available": False,
                "model_name": "Truyền thống (HOG + HSV + SVM)",
                "message": (
                    "Chưa nạp file trọng số mô hình truyền thống (SVM) của bạn cùng nhóm. "
                    "Hệ thống đang hiển thị kết quả phát hiện & ghép Người – Xe máy (Giai đoạn 1). "
                    "Đặt file SVM_HELMET_DETECT.joblib vào thư mục dự án để kích hoạt phân loại SVM."
                ),
                "summary": {
                    "total_riders_classified": 0,
                    "helmet": None,
                    "no_helmet": None,
                },
                "riders": [],
            }

        # Hỗ trợ chuẩn bundle dict {"predict_fn": callable} hoặc sklearn Pipeline/Estimator nhận vector HOG+HSV
        rider_results = []
        n_hel, n_noh = 0, 0
        h_img, w_img = img_bgr.shape[:2]
        hog_desc = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)

        for idx, r in enumerate(riders, 1):
            x1, y1, x2, y2 = [int(round(v)) for v in r["bbox"][:4]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            bh = max(1, y2 - y1)
            hy2 = min(h_img, max(y1 + 4, y1 + int(0.35 * bh)))
            head = img_bgr[y1:hy2, x1:x2]
            if head.size == 0:
                continue

            head_64 = cv2.resize(head, (64, 64), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(head_64, cv2.COLOR_BGR2GRAY)
            hog_vec = hog_desc.compute(gray).reshape(1, -1).astype(np.float32)

            hsv = cv2.cvtColor(head_64, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
            v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()
            hsv_vec = np.concatenate([h_hist, s_hist, v_hist]).reshape(1, -1).astype(np.float32)
            hsv_vec /= (hsv_vec.sum() + 1e-6)

            if isinstance(self.bundle, dict) and "scaler_hog" in self.bundle and "svm" in self.bundle:
                h_sc = self.bundle["scaler_hog"].transform(hog_vec)
                if "pca_hog" in self.bundle and self.bundle["pca_hog"] is not None:
                    h_sc = self.bundle["pca_hog"].transform(h_sc)
                c_sc = self.bundle["scaler_color"].transform(hsv_vec) if "scaler_color" in self.bundle else hsv_vec
                feat = np.hstack([h_sc, c_sc])
                clf = self.bundle["svm"]
            else:
                feat = np.hstack([hog_vec, hsv_vec])
                clf = self.bundle

            pred_raw = int(clf.predict(feat)[0])
            # Quy ước: 1 = Helmet, 0 = NoHelmet
            pred_cls = 1 if pred_raw == 1 else 0
            pred_label = "Helmet" if pred_cls == 1 else "NoHelmet"
            conf = 1.0
            if hasattr(clf, "predict_proba"):
                pr = clf.predict_proba(feat)[0]
                conf = float(pr[pred_cls])
                p_noh, p_hel = float(pr[0]), float(pr[1])
            else:
                p_noh = 1.0 if pred_cls == 0 else 0.0
                p_hel = 1.0 - p_noh

            if pred_cls == 1:
                n_hel += 1
            else:
                n_noh += 1

            rider_results.append({
                "index": idx,
                "rider_id": r["id"],
                "motorcycle_id": r["motorcycle_id"],
                "bbox": [x1, y1, x2, y2],
                "pred_cls": pred_cls,
                "pred_label": pred_label,
                "confidence": round(conf, 4),
                "p_helmet": round(p_hel, 4),
                "p_nohelmet": round(p_noh, 4),
                "steps": [],
            })

        return {
            "mode": "traditional",
            "available": True,
            "model_name": f"Truyền thống SVM ({self.weight_path.name})",
            "summary": {
                "total_riders_classified": len(rider_results),
                "helmet": n_hel,
                "no_helmet": n_noh,
            },
            "riders": rider_results,
        }
