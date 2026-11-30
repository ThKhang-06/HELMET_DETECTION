
from pathlib import Path
import json

import cv2
import joblib
import numpy as np
from skimage.feature import hog


ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "svm"

MODEL_PATH = MODEL_DIR / "helmet_hog_hsv_svm_final.joblib"
CONFIG_PATH = MODEL_DIR / "helmet_hog_hsv_svm_config.json"

HEAD_RATIO = 0.40
HEAD_SIZE = (64, 64)

HOG_DIM = 1764
HSV_DIM = 96
FEATURE_DIM = 1860


class HelmetTraditionalPipeline:

    def __init__(self, root: Path = ROOT):

        self.root = Path(root)

        self.model_path = (
            self.root / "models" / "svm"
            / "helmet_hog_hsv_svm_final.joblib"
        )

        self.config_path = (
            self.root / "models" / "svm"
            / "helmet_hog_hsv_svm_config.json"
        )

        self.bundle = None
        self.config = None

        self.load_model()

    # =====================================================
    # 1. LOAD MÔ HÌNH
    # =====================================================

    def load_model(self):

        if not self.model_path.exists():
            self.bundle = None
            print("Không tìm thấy trọng số SVM:", self.model_path)
            return

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy cấu hình: {self.config_path}"
            )

        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        self.bundle = joblib.load(self.model_path)

        if self.bundle.n_features_in_ != FEATURE_DIM:
            raise ValueError(
                f"Số chiều đầu vào không đúng: "
                f"{self.bundle.n_features_in_}"
            )

        classes = self.bundle.named_steps["svm"].classes_

        if not np.array_equal(classes, [0, 1]):
            raise ValueError(
                f"Thứ tự nhãn không đúng: {classes}"
            )

        print("SVM MODEL LOADED")
        print("Model:", self.model_path.name)
        print("Feature dimension:", FEATURE_DIM)
        print("Classes:", classes)

    # =====================================================
    # 2. KIỂM TRA TRẠNG THÁI
    # =====================================================

    def is_available(self) -> bool:
        return self.bundle is not None

    def get_metadata(self) -> dict:

        return {
            "mode": "traditional",
            "available": self.is_available(),
            "model_file": self.model_path.name,
            "feature": "HOG + HSV",
            "roi": "Head40",
            "image_size": list(HEAD_SIZE),
            "hog_dim": HOG_DIM,
            "hsv_dim": HSV_DIM,
            "feature_dim": FEATURE_DIM,
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "scaler": "StandardScaler",
            "labels": {
                "0": "Helmet",
                "1": "NoHelmet"
            }
        }

    # =====================================================
    # 3. CROP ROI NGƯỜI VÀ HEAD40
    # =====================================================

    @staticmethod
    def crop_head40(img_bgr, bbox):

        H, W = img_bgr.shape[:2]

        x1, y1, x2, y2 = [
            int(round(v)) for v in bbox[:4]
        ]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        # Tương ứng bước crop bounding box người
        person_roi = img_bgr[y1:y2, x1:x2]

        if person_roi.size == 0:
            return None

        # Cell 11: Crop 40% phía trên
        head_h = max(
            1,
            int(person_roi.shape[0] * HEAD_RATIO)
        )

        head_roi = person_roi[:head_h, :]

        # Cell 11: Resize 64 x 64
        head_roi = cv2.resize(
            head_roi,
            HEAD_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        return head_roi

    # =====================================================
    # 4. TRÍCH XUẤT HOG + HSV
    # =====================================================

    @staticmethod
    def extract_head40_features(head_roi):

        # HOG từ ảnh xám
        gray = cv2.cvtColor(
            head_roi,
            cv2.COLOR_BGR2GRAY
        )

        hog_vector = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        ).astype(np.float32)

        # HSV Histogram
        hsv = cv2.cvtColor(
            head_roi,
            cv2.COLOR_BGR2HSV
        )

        hsv_parts = []

        for channel in range(3):

            hist = cv2.calcHist(
                [hsv],
                [channel],
                None,
                [32],
                [0, 180] if channel == 0 else [0, 256]
            )

            hist = cv2.normalize(
                hist,
                None,
                norm_type=cv2.NORM_L1
            ).flatten()

            hsv_parts.append(hist)

        hsv_vector = np.concatenate(
            hsv_parts
        ).astype(np.float32)

        # Ghép HOG trước, HSV sau
        features = np.concatenate([
            hog_vector,
            hsv_vector
        ]).astype(np.float32)

        if features.shape[0] != FEATURE_DIM:
            raise ValueError(
                f"Feature dimension sai: {features.shape[0]}"
            )

        return features.reshape(1, -1)

    # =====================================================
    # 5. PHÂN LOẠI RIDERS
    # =====================================================

    def classify_riders(
        self,
        img_bgr: np.ndarray,
        riders: list[dict]
    ) -> dict:

        if self.bundle is None:
            self.load_model()

        if self.bundle is None:

            return {
                "mode": "traditional",
                "available": False,
                "model_name": "HOG + HSV + SVM",
                "message": "Không tìm thấy trọng số SVM.",
                "summary": {
                    "total_riders_classified": 0,
                    "helmet": None,
                    "no_helmet": None
                },
                "riders": []
            }

        rider_results = []

        n_helmet = 0
        n_nohelmet = 0

        for idx, rider in enumerate(riders, 1):

            # Crop Head40
            head_roi = self.crop_head40(
                img_bgr,
                rider["bbox"]
            )

            if head_roi is None:
                continue

            # Trích xuất 1860 đặc trưng
            features = self.extract_head40_features(
                head_roi
            )

            # StandardScaler được thực hiện bên trong Pipeline
            pred_raw = int(
                self.bundle.predict(features)[0]
            )

            # QUY ƯỚC ĐÚNG THEO NOTEBOOK:
            # 0 = Helmet
            # 1 = NoHelmet

            pred_cls = pred_raw

            pred_label = (
                "Helmet" if pred_cls == 0
                else "NoHelmet"
            )

            # SVC không bật probability=True
            # Không giả lập xác suất
            decision_score = float(
                self.bundle.decision_function(features)[0]
            )

            if pred_cls == 0:
                n_helmet += 1
            else:
                n_nohelmet += 1

            rider_results.append({

                "index": idx,

                "rider_id": rider["id"],

                "motorcycle_id": rider["motorcycle_id"],

                "bbox": rider["bbox"],

                "pred_cls": pred_cls,

                "pred_label": pred_label,

                "confidence": None,

                "p_helmet": None,

                "p_nohelmet": None,

                "decision_score": round(
                    decision_score, 6
                ),

                "steps": []

            })

        return {

            "mode": "traditional",

            "available": True,

            "model_name": (
                "HOG + HSV + RBF SVM (Head40)"
            ),

            "summary": {

                "total_riders_classified": len(rider_results),

                "helmet": n_helmet,

                "no_helmet": n_nohelmet

            },

            "riders": rider_results

        }
