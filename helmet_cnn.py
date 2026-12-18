import base64
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision import models
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def _encode_png_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class FrozenBackboneMLP_Clean(nn.Module):
    """
    Frozen ResNet-18 classifier reconstructed from checkpoint metadata.

    Supports the notebook's 448D GAP4 + Upper-Dome + GAP3 fusion and
    the 256D Upper-Dome/Dome-L3 variant. Only adapters and the MLP are
    trained in the notebook; this module is used for inference.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        bottleneck_dim: int = 192,
        use_gap4: bool = False,
        gap4_dim: int | None = None,
        use_upper_dome: bool = True,
        use_layer3: bool = True,
        use_dome_layer3: bool = True,
        layer3_dim: int = 64,
        dome_sigma_x: float = 0.60,
        dome_sigma_y: float = 0.47,
        dome_center_y: float = -0.14,
        dome_bottom_weight: float = 0.20,
        mlp_h1: int = 192,
        mlp_h2: int = 64,
        spatial_drop: float = 0.20,
        drop1: float = 0.35,
        drop2: float = 0.25,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.bottleneck_dim = int(bottleneck_dim)
        self.use_gap4 = bool(use_gap4)
        self.use_gap4_proj = self.use_gap4 and (gap4_dim is not None)
        self.gap4_dim = int(gap4_dim) if self.use_gap4_proj else (self.bottleneck_dim if self.use_gap4 else 0)
        self.use_upper_dome = bool(use_upper_dome)
        self.use_layer3 = bool(use_layer3)
        self.use_dome_layer3 = bool(use_dome_layer3)
        self.layer3_dim = int(layer3_dim)

        rn = models.resnet18(weights=None)
        if self.use_layer3:
            self.frozen_blocks = nn.Sequential(
                rn.conv1, rn.bn1, rn.relu, rn.maxpool,
                rn.layer1, rn.layer2, rn.layer3,
            )                                              # -> (B, 256, 14, 14)
            self.layer4_0 = rn.layer4[0]                   # -> (B, 512, 7, 7)
            self.top_block = rn.layer4[1]                  # -> (B, 512, 7, 7)
        else:
            self.frozen_blocks = nn.Sequential(
                rn.conv1, rn.bn1, rn.relu, rn.maxpool,
                rn.layer1, rn.layer2, rn.layer3, rn.layer4[0],
            )
            self.layer4_0 = None
            self.top_block = rn.layer4[1]
        del rn

        self.spatial_drop = nn.Dropout2d(p=spatial_drop)
        self.adapter = nn.Sequential(
            nn.Conv2d(512, bottleneck_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, bottleneck_dim),
            nn.GELU(),
        )
        # Upper-Dome Gaussian Mask 7x7: tâm y=-0.14, sx=0.60, sy=0.47, 2 hàng đáy x0.20
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 7), torch.linspace(-1.0, 1.0, 7), indexing="ij")
        dome = torch.exp(-((xx / dome_sigma_x) ** 2 + ((yy - dome_center_y) / dome_sigma_y) ** 2) / 2.0)
        dome[5:, :] *= dome_bottom_weight
        mask_7 = (dome / dome.sum()).view(1, 1, 7, 7)
        self.register_buffer("center_mask", mask_7)
        # Notebook checkpoints use GAP on layer3 and contain no 14x14 mask.
        # Register this buffer only for checkpoints with the Dome-L3 branch.
        if self.use_layer3 and self.use_dome_layer3:
            mask_14 = F.interpolate(mask_7, size=(14, 14), mode="bilinear", align_corners=False)
            self.register_buffer("center_mask_14", mask_14 / mask_14.sum())

        if self.use_gap4_proj:
            self.gap4_proj = nn.Linear(bottleneck_dim, self.gap4_dim)
            feat_dim = self.gap4_dim + (bottleneck_dim if self.use_upper_dome else 0)
        elif self.use_gap4:
            self.gap4_proj = None
            feat_dim = bottleneck_dim * (2 if self.use_upper_dome else 1)
        else:
            self.gap4_proj = None
            feat_dim = bottleneck_dim

        if self.use_layer3:
            self.adapter3 = nn.Sequential(
                nn.Conv2d(256, self.layer3_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, self.layer3_dim),
                nn.GELU(),
            )
            feat_dim += self.layer3_dim

        self.mlp = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(drop1),
            nn.Linear(feat_dim, mlp_h1),
            nn.LayerNorm(mlp_h1),
            nn.GELU(),
            nn.Dropout(drop1),
            nn.Linear(mlp_h1, mlp_h2),
            nn.LayerNorm(mlp_h2),
            nn.GELU(),
            nn.Dropout(drop2),
            nn.Linear(mlp_h2, 2),
        )

    def _backbone(self, x_img: torch.Tensor):
        with torch.no_grad():
            if self.use_layer3:
                raw3 = self.frozen_blocks(x_img)
                raw4 = self.top_block(self.layer4_0(raw3))
                return raw3, raw4
            raw4 = self.top_block(self.frozen_blocks(x_img))
            return None, raw4

    def forward(self, x_img: torch.Tensor, return_fmap: bool = False):
        raw3, raw4 = self._backbone(x_img)
        fmap = self.adapter(self.spatial_drop(raw4))
        if self.use_gap4:
            gap4_raw = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
            gap4 = self.gap4_proj(gap4_raw) if self.gap4_proj is not None else gap4_raw
            if self.use_upper_dome:
                dome = (fmap.float() * self.center_mask.float()).sum(dim=(2, 3)).to(fmap.dtype)
                feat = torch.cat([dome, gap4], dim=1) if self.use_gap4_proj else torch.cat([gap4, dome], dim=1)
            else:
                feat = gap4
        elif self.use_upper_dome:
            feat = (fmap.float() * self.center_mask.float()).sum(dim=(2, 3)).to(fmap.dtype)
        else:
            feat = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        if self.use_layer3 and raw3 is not None:
            f3 = self.adapter3(self.spatial_drop(raw3))
            if self.use_dome_layer3:
                feat3 = (f3.float() * self.center_mask_14.float()).sum(dim=(2, 3)).to(f3.dtype)
            else:
                feat3 = F.adaptive_avg_pool2d(f3, 1).flatten(1)
            feat = torch.cat([feat, feat3], dim=1)
        logits = self.mlp(feat)
        return (logits, fmap) if return_fmap else logits


class HelmetCNNPipeline:
    """
    Pipeline suy luận đầy đủ cho RESNET18_HELMET_DETECT.pth (EXPERIMENT_2 / v2):
    1. Default SquareHeadROI vs YOLOv8n-pose 3-Tier SquareHeadROI (T1:HeadKP / T2:Shoulder / T3:Fallback)
    2. Thu gọn HeadROI cho các đầu lớn hơn 50px (>50px -> bo 72%, giữ nguyên đỉnh đầu)
    3. Đo sáng môi trường (Rider Box mở rộng +50% & Top 30% Frame) -> Scene-Aware Lighting + Resize 224x224 + Adaptive Unsharp (>=64px)
    4. ResNet-18 (100% Freeze) đa tầng 100% Upper-Dome: Dome 7x7 (192D) + Dome-L3 14x14 (64D) -> 256D -> MLP (256->192->64->2)
    5. Suy luận TTA lật ngang + Prior Logit Shift + Ngưỡng thực chiến tau (0.45) + HiResCAM chuẩn theo lớp dự đoán
    """

    def __init__(self, weight_path: str | Path, device: str | None = None):
        self.weight_path = Path(weight_path)
        if not self.weight_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint CNN: {self.weight_path}")

        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.weight_path, map_location=self.device, weights_only=False)
        state_dict = ckpt["state_dict"]

        self.model_name = str(ckpt.get("model_name", "ResNet18 Clean 3 v2 (100% Upper-Dome 256D)"))
        self.arch = str(ckpt.get("arch", "FrozenBackboneMLP_Clean"))
        self.backbone_name = str(ckpt.get("backbone", "resnet18"))
        self.use_upper_dome = bool(ckpt.get("use_upper_dome", "center_mask" in state_dict))
        self.use_layer3 = bool(ckpt.get("use_layer3", "adapter3.0.weight" in state_dict))
        self.use_dome_layer3 = bool(ckpt.get("use_dome_layer3", "center_mask_14" in state_dict))
        self.layer3_dim = int(
            ckpt.get("layer3_dim", state_dict["adapter3.0.weight"].shape[0] if "adapter3.0.weight" in state_dict else 64)
        )
        self.bottleneck_dim = int(
            ckpt.get("bottleneck_dim", state_dict["adapter.0.weight"].shape[0] if "adapter.0.weight" in state_dict else 192)
        )
        self.dome_sigma_x = float(ckpt.get("dome_sigma_x", 0.60))
        self.dome_sigma_y = float(ckpt.get("dome_sigma_y", 0.47))
        self.dome_center_y = float(ckpt.get("dome_center_y", -0.14))
        self.dome_bottom_weight = float(ckpt.get("dome_bottom_weight", 0.20))

        mlp_in_dim = int(state_dict["mlp.2.weight"].shape[1]) if "mlp.2.weight" in state_dict else 256
        base_dome_dim = self.bottleneck_dim + (self.layer3_dim if self.use_layer3 else 0)
        self.has_gap4_proj = "gap4_proj.weight" in state_dict
        self.use_gap4 = self.has_gap4_proj or (mlp_in_dim > base_dome_dim)
        self.gap4_dim = (
            int(ckpt.get("gap4_dim", state_dict["gap4_proj.weight"].shape[0]))
            if self.has_gap4_proj
            else (self.bottleneck_dim if self.use_gap4 else 0)
        )
        self.mlp_h1 = int(ckpt.get("mlp_h1", state_dict["mlp.2.weight"].shape[0] if "mlp.2.weight" in state_dict else 192))
        self.mlp_h2 = int(ckpt.get("mlp_h2", state_dict["mlp.6.weight"].shape[0] if "mlp.6.weight" in state_dict else 64))
        self.spatial_drop = float(ckpt.get("spatial_drop", 0.20))
        self.drop1 = float(ckpt.get("drop1", 0.35))
        self.drop2 = float(ckpt.get("drop2", 0.25))
        self.prior_logit_shift = float(ckpt.get("prior_logit_shift", 0.0))
        self.img_size = int(ckpt.get("img_size", 224))

        # SquareHeadROI parameters
        self.base_filter_ratio = float(ckpt.get("base_filter_ratio", 0.35))
        self.head_sq_ratio = float(ckpt.get("head_sq_ratio", 0.36))
        self.head_sq_ratio_tall = float(ckpt.get("head_sq_ratio_tall", 0.33))
        self.head_sq_ratio_trunc = float(ckpt.get("head_sq_ratio_trunc", 0.48))
        self.head_sq_min_w = float(ckpt.get("head_sq_min_w", 0.55))
        self.head_sq_max_w = float(ckpt.get("head_sq_max_w", 1.05))
        self.head_sq_max_h = float(ckpt.get("head_sq_max_h", 0.56))
        self.head_top_pad = float(ckpt.get("head_top_pad", 0.05))
        self.head_shrink_min_px = int(ckpt.get("head_shrink_min_px", 50))
        self.head_shrink_scale = float(ckpt.get("head_shrink_scale", 0.72))
        self.pad_color = tuple(int(c) for c in ckpt.get("pad_color", (104, 116, 124)))

        # YOLOv8n-pose 3-tier parameters
        self.use_pose_headroi = bool(ckpt.get("use_pose_headroi", True))
        pose_name = str(ckpt.get("pose_model_name", "yolov8n-pose.pt"))
        local_pose = ROOT / Path(pose_name).name
        self.pose_model_path = str(local_pose if local_pose.exists() else pose_name)
        self.pose_imgsz = int(ckpt.get("pose_imgsz", 256))
        self.pose_conf = float(ckpt.get("pose_conf", 0.20))
        self.pose_kp_conf_thr = float(ckpt.get("pose_kp_conf_thr", 0.30))
        self.pose_cx_margin = float(ckpt.get("pose_cx_margin", 0.15))

        # Environment lighting & Adaptive Unsharp parameters
        self.enhance_mode = str(ckpt.get("enhance_mode", "scene_aware_clahe"))
        self.env_expand_ratio = float(ckpt.get("env_expand_ratio", 0.50))
        self.top_frame_ratio = float(ckpt.get("top_frame_ratio", 0.30))
        self.top_dark_median_thr = float(ckpt.get("top_dark_median_thr", 80.0))
        self.day_median_min = float(ckpt.get("day_median_min", 72.0))
        self.night_median_thr = float(ckpt.get("night_median_thr", 78.0))
        self.glare_p25_thr = float(ckpt.get("glare_p25_thr", 52.0))
        self.glare_p95_thr = float(ckpt.get("glare_p95_thr", 175.0))
        self.color_cast_a_thr = float(ckpt.get("color_cast_a_thr", 12.0))
        self.color_cast_b_thr = float(ckpt.get("color_cast_b_thr", 14.0))
        self.fog_std_thr = float(ckpt.get("fog_std_thr", 29.0))
        self.fog_iqr_thr = float(ckpt.get("fog_iqr_thr", 37.0))
        self.fog_max_median = float(ckpt.get("fog_max_median", 200.0))
        self.clahe_clip = float(ckpt.get("clahe_clip", 2.0))
        self.fog_clahe_clip = float(ckpt.get("fog_clahe_clip", 2.2))
        tile_grid = ckpt.get("clahe_tile_grid", (4, 4))
        self.clahe_tile_grid = (tile_grid, tile_grid) if isinstance(tile_grid, int) else tuple(int(x) for x in tile_grid)
        self.gamma_target_median = float(ckpt.get("gamma_target_median", 110.0))
        self.max_blend_night = float(ckpt.get("max_blend_night", 0.78))
        self.max_blend_fog = float(ckpt.get("max_blend_fog", 0.72))
        self.unsharp_sigma = float(ckpt.get("unsharp_sigma", 1.0))
        self.unsharp_amount = float(ckpt.get("unsharp_amount", 0.25))
        self.unsharp_min_side_px = int(ckpt.get("unsharp_min_side_px", 64))

        # Normalization & Calibration
        self.custom_mean = [float(x) for x in ckpt.get("custom_mean", [0.485, 0.456, 0.406])]
        self.custom_std = [float(x) for x in ckpt.get("custom_std", [0.229, 0.224, 0.225])]
        self.binary_names = [str(x) for x in ckpt.get("binary_names", ["NoHelmet", "Helmet"])]
        self.best_th_nohelmet = float(ckpt.get("best_threshold_nohelmet", ckpt.get("best_threshold", 0.45)))
        self.use_tta = bool(ckpt.get("use_tta", True))

        self.to_tensor_norm = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=self.custom_mean, std=self.custom_std),
        ])

        self.model = FrozenBackboneMLP_Clean(
            backbone_name=self.backbone_name,
            bottleneck_dim=self.bottleneck_dim,
            use_gap4=self.use_gap4,
            gap4_dim=self.gap4_dim if self.has_gap4_proj else None,
            use_upper_dome=self.use_upper_dome,
            use_layer3=self.use_layer3,
            use_dome_layer3=self.use_dome_layer3,
            layer3_dim=self.layer3_dim,
            dome_sigma_x=self.dome_sigma_x,
            dome_sigma_y=self.dome_sigma_y,
            dome_center_y=self.dome_center_y,
            dome_bottom_weight=self.dome_bottom_weight,
            mlp_h1=self.mlp_h1,
            mlp_h2=self.mlp_h2,
            spatial_drop=self.spatial_drop,
            drop1=self.drop1,
            drop2=self.drop2,
        ).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self.pose_model = YOLO(self.pose_model_path) if self.use_pose_headroi else None
        if self.pose_model is not None and self.device.type == "cuda":
            self.pose_model.to(self.device)

    def get_metadata(self) -> dict:
        gap4_out = self.gap4_dim if self.use_gap4 else 0
        if self.use_gap4:
            l4_dim = gap4_out + (self.bottleneck_dim if self.use_upper_dome else 0)
        else:
            l4_dim = self.bottleneck_dim
        fusion_dim = l4_dim + (self.layer3_dim if self.use_layer3 else 0)
        return {
            "model_file": self.weight_path.name,
            "model_name": self.model_name,
            "arch": self.arch,
            "backbone": self.backbone_name,
            "device": str(self.device),
            "img_size": self.img_size,
            "bottleneck_dim": self.bottleneck_dim,
            "use_gap4": self.use_gap4,
            "gap4_dim": gap4_out,
            "use_layer3": self.use_layer3,
            "use_dome_layer3": self.use_dome_layer3,
            "layer3_dim": self.layer3_dim,
            "use_hog": False,
            "use_upper_dome": self.use_upper_dome,
            "dome_sigma_x": self.dome_sigma_x,
            "dome_sigma_y": self.dome_sigma_y,
            "dome_center_y": self.dome_center_y,
            "dome_bottom_weight": self.dome_bottom_weight,
            "head_shrink_min_px": self.head_shrink_min_px,
            "head_shrink_scale": self.head_shrink_scale,
            "fusion_dim": fusion_dim,
            "mlp_dims": [fusion_dim, self.mlp_h1, self.mlp_h2, 2],
            "use_pose_headroi": self.use_pose_headroi,
            "pose_model": Path(self.pose_model_path).name,
            "unsharp_min_side_px": self.unsharp_min_side_px,
            "use_tta": self.use_tta,
            "prior_logit_shift": round(self.prior_logit_shift, 4),
            "best_th_nohelmet": self.best_th_nohelmet,
            "binary_names": self.binary_names,
        }

    def compute_upper_dome_vis(self, head_224_bgr: np.ndarray) -> np.ndarray:
        """Trực quan hóa Upper-Dome Mask 7x7 áp lên ảnh HeadROI 224x224."""
        if not self.use_upper_dome:
            return head_224_bgr.copy()
        mask_7 = self.model.center_mask.detach().cpu().numpy()[0, 0]
        mask_vis = mask_7 / (float(mask_7.max()) + 1e-8)
        mask_224 = cv2.resize(
            mask_vis.astype(np.float32),
            (self.img_size, self.img_size),
            interpolation=cv2.INTER_CUBIC,
        )
        mask_224 = np.clip(mask_224, 0.0, 1.0)
        masked = np.clip(np.rint(head_224_bgr.astype(np.float32) * mask_224[..., None]), 0, 255).astype(np.uint8)
        return masked

    def compute_class_gradcam(self, x_single: torch.Tensor, target_cls: int) -> np.ndarray:
        """HiResCAM chuẩn theo đúng nhãn target_cls trên fmap (192x7x7) của layer4."""
        self.model.eval()
        raw3, raw4 = self.model._backbone(x_single)
        with torch.enable_grad():
            fmap = self.model.adapter(raw4.detach())
            fmap.retain_grad()
            if self.model.use_gap4:
                gap4_raw = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
                gap4 = self.model.gap4_proj(gap4_raw) if self.model.gap4_proj is not None else gap4_raw
                if self.model.use_upper_dome:
                    dome = (fmap.float() * self.model.center_mask.float()).sum(dim=(2, 3)).to(fmap.dtype)
                    feat = torch.cat([dome, gap4], dim=1) if self.model.use_gap4_proj else torch.cat([gap4, dome], dim=1)
                else:
                    feat = gap4
            elif self.model.use_upper_dome:
                feat = (fmap.float() * self.model.center_mask.float()).sum(dim=(2, 3)).to(fmap.dtype)
            else:
                feat = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
            if self.model.use_layer3 and raw3 is not None:
                f3 = self.model.adapter3(raw3.detach())
                if self.model.use_dome_layer3:
                    feat3 = (f3.float() * self.model.center_mask_14.float()).sum(dim=(2, 3)).to(f3.dtype)
                else:
                    feat3 = F.adaptive_avg_pool2d(f3, 1).flatten(1)
                feat = torch.cat([feat, feat3], dim=1)
            logits = self.model.mlp(feat)
            score = logits[0, int(target_cls)]
            self.model.zero_grad(set_to_none=True)
            score.backward()
            grads = fmap.grad[0]                                # (192, 7, 7)
            weighted = (grads * fmap[0]).sum(dim=0)             # HiResCAM (7, 7) giữ nguyên vị trí không gian của Upper-Dome
            cam = F.relu(weighted).detach().cpu().numpy()
            if cam.max() <= 1e-6:
                cam = weighted.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        cam_224 = cv2.resize(cam.astype(np.float32), (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)
        return np.clip(cam_224, 0.0, 1.0)

    def get_pose_head_cx(self, img_bgr: np.ndarray, box: list[int]) -> tuple[float | None, str]:
        if not self.use_pose_headroi or self.pose_model is None:
            return None, "T3:Fallback"
        h_img, w_img = img_bgr.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = max(8, int(0.10 * bw)), max(8, int(0.10 * bh))
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        rcrop = img_bgr[ry1:ry2, rx1:rx2]
        if rcrop.size == 0 or rcrop.shape[0] < 8 or rcrop.shape[1] < 8:
            return None, "T3:Fallback"

        res = self.pose_model.predict(
            rcrop, verbose=False, imgsz=self.pose_imgsz, conf=self.pose_conf, rect=False
        )
        if not res or res[0].keypoints is None or len(res[0].keypoints.xy) == 0:
            return None, "T3:Fallback"

        box_cx = 0.5 * (x1 + x2)
        all_xy = res[0].keypoints.xy.cpu().numpy()
        all_cf = (
            res[0].keypoints.conf.cpu().numpy()
            if res[0].keypoints.conf is not None
            else np.ones((len(all_xy), 17), dtype=np.float32)
        )

        best_idx = 0
        if len(all_xy) >= 2:
            best_dist = float("inf")
            for i in range(len(all_xy)):
                pts = [
                    all_xy[i][k][0] + rx1
                    for k in range(7)
                    if all_cf[i][k] >= self.pose_kp_conf_thr and all_xy[i][k][0] > 0
                ]
                if pts:
                    d = abs(float(np.mean(pts)) - box_cx)
                    if d < best_dist:
                        best_dist, best_idx = d, i

        kps_xy, kps_cf = all_xy[best_idx], all_cf[best_idx]
        lo_cx = x1 + self.pose_cx_margin * bw
        hi_cx = x2 - self.pose_cx_margin * bw
        min_ky = y1 - 0.15 * bh
        max_ky = y1 + 0.50 * bh

        head_pts = [
            kps_xy[k][0] + rx1
            for k in range(5)
            if kps_cf[k] >= self.pose_kp_conf_thr
            and kps_xy[k][0] > 0
            and (min_ky <= (kps_xy[k][1] + ry1) <= max_ky)
        ]
        if len(head_pts) >= 2:
            return float(np.clip(np.mean(head_pts), lo_cx, hi_cx)), "T1:HeadKP"

        sh_pts = [
            kps_xy[k][0] + rx1
            for k in (5, 6)
            if kps_cf[k] >= self.pose_kp_conf_thr and kps_xy[k][0] > 0
        ]
        if len(sh_pts) >= 1:
            return float(np.clip(np.mean(sh_pts), lo_cx, hi_cx)), "T2:Shoulder"

        return None, "T3:Fallback"

    def head_square_coords(
        self,
        box: list[int],
        h_img: int,
        w_img: int,
        cx_override: float | None = None,
        apply_shrink: bool = True,
    ) -> tuple[int, int, int, int] | None:
        x1, y1, x2, y2 = box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        base_y2 = min(h_img, y1 + int(self.base_filter_ratio * bh))
        if (min(w_img, x2) - max(0, x1)) < 6 or (base_y2 - max(0, y1)) < 6:
            return None
        aspect = bh / max(float(bw), 1.0)
        truncated = (y2 >= h_img - 4) and (aspect < 1.35)
        ratio = (
            self.head_sq_ratio_trunc
            if truncated
            else (self.head_sq_ratio_tall if aspect >= 2.0 else self.head_sq_ratio)
        )
        side = float(np.clip(ratio * bh, self.head_sq_min_w * bw, self.head_sq_max_w * bw))
        side = min(side, (1.0 if truncated else self.head_sq_max_h) * bh)
        s_raw = int(round(max(side, 8.0)))
        sy1 = int(round(y1 - self.head_top_pad * s_raw))   # Giữ nguyên cạnh trên đỉnh đầu
        if apply_shrink and s_raw > self.head_shrink_min_px:
            s = max(self.head_shrink_min_px, int(round(s_raw * self.head_shrink_scale)))
        else:
            s = s_raw
        cx = float(cx_override) if cx_override is not None else 0.5 * (x1 + x2)
        sx1 = int(round(cx - s / 2.0))
        return sx1, sy1, sx1 + s, sy1 + s

    def crop_head_square(
        self,
        img_bgr: np.ndarray,
        box: list[int],
        cx_override: float | None = None,
        apply_shrink: bool = True,
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        h_img, w_img = img_bgr.shape[:2]
        coords = self.head_square_coords(box, h_img, w_img, cx_override=cx_override, apply_shrink=apply_shrink)
        if coords is None:
            return None, None
        sx1, sy1, sx2, sy2 = coords
        crop = img_bgr[max(0, sy1):min(h_img, sy2), max(0, sx1):min(w_img, sx2)]
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None, coords
        pad_t, pad_l = max(0, -sy1), max(0, -sx1)
        pad_b, pad_r = max(0, sy2 - h_img), max(0, sx2 - w_img)
        if pad_t or pad_l or pad_b or pad_r:
            crop = cv2.copyMakeBorder(
                crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=self.pad_color
            )
        return crop, coords

    def compute_frame_top_dark(self, img_bgr: np.ndarray) -> tuple[bool, float]:
        top_h = max(1, int(self.top_frame_ratio * img_bgr.shape[0]))
        top_gray = cv2.cvtColor(img_bgr[:top_h, :], cv2.COLOR_BGR2GRAY)
        med = float(np.median(top_gray))
        return bool(med < self.top_dark_median_thr), med

    def analyze_env_lighting(self, region_bgr: np.ndarray, top_dark: bool) -> dict:
        small = cv2.resize(region_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        L_full = lab[..., 0].astype(np.float32)
        a_ch = lab[..., 1].astype(np.float32)
        b_ch = lab[..., 2].astype(np.float32)

        p5, p25, p50, p75, p95 = [float(v) for v in np.percentile(L_full, [5, 25, 50, 75, 95])]
        std_l = float(L_full.std())
        iqr_l = p75 - p25
        cast_a = float(a_ch.mean() - 128.0)
        cast_b = float(b_ch.mean() - 128.0)
        has_cast = (abs(cast_a) > self.color_cast_a_thr) or (abs(cast_b) > self.color_cast_b_thr)
        has_glare = (p95 > self.glare_p95_thr) or (float((L_full > 210.0).mean()) > 0.025)

        if top_dark and (has_glare or has_cast):
            scene = "NIGHT_GLARE_CAST"
        elif (
            (p50 >= self.day_median_min)
            and (std_l >= self.fog_std_thr)
            and (iqr_l >= self.fog_iqr_thr)
            and not (p25 < 50.0 and has_glare)
        ):
            scene = "DAY_CLEAR"
        elif (p25 < self.glare_p25_thr or p50 < 76.0) and (has_glare or has_cast):
            scene = "NIGHT_GLARE_CAST"
        elif p50 < self.night_median_thr or top_dark:
            scene = "NIGHT_DARK"
        elif (p50 <= self.fog_max_median) and ((std_l < self.fog_std_thr) or (iqr_l < self.fog_iqr_thr)):
            scene = "FOG_VEIL"
        else:
            scene = "DAY_CLEAR"

        return {
            "scene": scene,
            "q_median": p50,
            "q_p5": p5,
            "q_p25": p25,
            "q_p95": p95,
            "q_std": std_l,
            "q_iqr": iqr_l,
            "cast_a": cast_a,
            "cast_b": cast_b,
            "has_cast": bool(has_cast),
        }

    def enhance_scene_aware(self, head_bgr: np.ndarray, q: dict) -> tuple[np.ndarray, bool]:
        if self.enhance_mode != "scene_aware_clahe" or q["scene"] == "DAY_CLEAR":
            return head_bgr, False

        lab = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2LAB)
        L_orig = lab[..., 0].astype(np.float32)
        a_ch = lab[..., 1].astype(np.float32)
        b_ch = lab[..., 2].astype(np.float32)

        if q["scene"] == "NIGHT_GLARE_CAST" and q["has_cast"]:
            dw = np.clip((150.0 - L_orig) / 120.0, 0.0, 1.0)
            if abs(q["cast_a"]) > self.color_cast_a_thr:
                a_ch -= 0.45 * q["cast_a"] * dw
            if abs(q["cast_b"]) > self.color_cast_b_thr:
                b_ch -= 0.40 * q["cast_b"] * dw

        L_work = L_orig.copy()
        if q["scene"] in ("NIGHT_DARK", "NIGHT_GLARE_CAST"):
            L_work -= 0.35 * np.maximum(0.0, L_work - 205.0)
            m = np.clip(max(q["q_median"], 12.0) / 255.0, 0.05, 0.90)
            gamma = float(np.clip(math.log(self.gamma_target_median / 255.0) / math.log(m), 0.55, 0.92))
            L_gamma = np.clip(np.rint(255.0 * np.power(np.clip(L_work / 255.0, 0.0, 1.0), gamma)), 0, 255).astype(np.uint8)
            L_clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_tile_grid).apply(L_gamma).astype(np.float32)
            sev = float(np.clip((76.0 - q["q_median"]) / 60.0, 0.30, 1.0))
            blend = float(np.clip(sev * self.max_blend_night, 0.24, self.max_blend_night))
            sm = np.clip((165.0 - L_orig) / 120.0, 0.12, 1.0) * blend
            L_cand = (1.0 - sm) * L_orig + sm * L_clahe
        else:
            bp = max(0.0, min(q["q_p5"] * 0.55, 42.0))
            L_stretch = np.rint(np.clip((L_work - bp) * (255.0 / max(255.0 - bp, 1.0)), 0.0, 255.0)).astype(np.uint8)
            L_clahe = cv2.createCLAHE(clipLimit=self.fog_clahe_clip, tileGridSize=self.clahe_tile_grid).apply(L_stretch).astype(np.float32)
            sev = float(np.clip((self.fog_std_thr - q["q_std"]) / max(self.fog_std_thr, 1.0), 0.35, 1.0))
            blend = float(np.clip(sev * self.max_blend_fog, 0.22, self.max_blend_fog))
            L_cand = (1.0 - blend) * L_orig + blend * L_clahe

        out_bgr = cv2.cvtColor(
            cv2.merge([
                np.clip(np.rint(L_cand), 0, 255).astype(np.uint8),
                np.clip(np.rint(a_ch), 0, 255).astype(np.uint8),
                np.clip(np.rint(b_ch), 0, 255).astype(np.uint8),
            ]),
            cv2.COLOR_LAB2BGR,
        )
        return out_bgr, True

    def classify_riders(
        self,
        img_bgr: np.ndarray,
        riders: list[dict],
        tau_nohelmet: float | None = None,
    ) -> dict:
        h_img, w_img = img_bgr.shape[:2]
        tau = float(self.best_th_nohelmet if tau_nohelmet is None else tau_nohelmet)
        top_dark, top_median = self.compute_frame_top_dark(img_bgr)
        vis_img = img_bgr.copy()

        rider_results = []
        n_helmet = 0
        n_nohelmet = 0
        staged = []

        for idx, r in enumerate(riders, 1):
            bx = r["bbox"]
            x1, y1, x2, y2 = [int(round(v)) for v in bx[:4]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            box = [x1, y1, x2, y2]

            # Step 1: Default SquareHeadROI (trước Pose & trước thu gọn >75px)
            def_crop, def_coords = self.crop_head_square(img_bgr, box, cx_override=None, apply_shrink=False)
            if def_crop is None or def_coords is None:
                continue

            # Step 2: YOLOv8n-pose 3-Tier SquareHeadROI (trước thu gọn >75px)
            cx_pose, pose_tier = self.get_pose_head_cx(img_bgr, box)
            pose_raw_crop, pose_raw_coords = self.crop_head_square(img_bgr, box, cx_override=cx_pose, apply_shrink=False)
            if pose_raw_crop is None or pose_raw_coords is None:
                continue
            pre_shrink_side_px = int(pose_raw_crop.shape[0])

            # Step 3: Thu gọn HeadROI nếu quá to (>75px -> bo 72%, giữ nguyên đỉnh đầu)
            pose_crop, pose_coords = self.crop_head_square(img_bgr, box, cx_override=cx_pose, apply_shrink=True)
            if pose_crop is None or pose_coords is None:
                continue
            raw_side_px = int(pose_crop.shape[0])
            was_shrunk = raw_side_px < pre_shrink_side_px

            # Step 4: Đo sáng môi trường (+50% Rider Box & Top 30% Frame)
            bw, bh = x2 - x1, y2 - y1
            ex1 = max(0, int(x1 - self.env_expand_ratio * bw))
            ey1 = max(0, int(y1 - self.env_expand_ratio * bh))
            ex2 = min(w_img, int(x2 + self.env_expand_ratio * bw))
            ey2 = min(h_img, int(y2 + self.env_expand_ratio * bh))
            env_crop = img_bgr[ey1:ey2, ex1:ex2]
            if env_crop.size == 0:
                env_crop = pose_crop
            q = self.analyze_env_lighting(env_crop, top_dark=top_dark)

            # Step 5: Scene-Aware Enhance + Resize 224x224 + Adaptive Unsharp (>= 64px)
            enh_crop, enh_flag = self.enhance_scene_aware(pose_crop, q)
            interp = cv2.INTER_CUBIC if enh_crop.shape[0] < self.img_size else cv2.INTER_AREA
            head_224 = cv2.resize(enh_crop, (self.img_size, self.img_size), interpolation=interp)

            do_unsharp = (self.unsharp_amount > 0) and (raw_side_px >= self.unsharp_min_side_px)
            if do_unsharp:
                blur = cv2.GaussianBlur(head_224, (0, 0), sigmaX=self.unsharp_sigma)
                head_224 = cv2.addWeighted(
                    head_224, 1.0 + self.unsharp_amount, blur, -self.unsharp_amount, 0
                )

            # Step 6: Upper-Dome Mask 7x7 áp trên 224x224
            dome_vis_bgr = self.compute_upper_dome_vis(head_224)

            head_224_rgb = cv2.cvtColor(head_224, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(head_224_rgb)
            x_img = self.to_tensor_norm(pil_img).unsqueeze(0).to(self.device)

            # Step 7: Suy luận ResNet-18 (100% Freeze) + L4 GAP + UpperDome + L3 + MLP + TTA + Prior Shift
            with torch.inference_mode():
                logits = self.model(x_img).float()
                logits[:, 0] += self.prior_logit_shift
                probs_orig = torch.softmax(logits, dim=1)
                probs = probs_orig

                p_noh_flip = None
                if self.use_tta:
                    logits_f = self.model(torch.flip(x_img, dims=[3])).float()
                    logits_f[:, 0] += self.prior_logit_shift
                    probs_flip = torch.softmax(logits_f, dim=1)
                    p_noh_flip = float(probs_flip[0, 0].cpu().item())
                    probs = 0.5 * (probs_orig + probs_flip)

            probs_np = probs.cpu().numpy()[0]
            p_noh, p_hel = float(probs_np[0]), float(probs_np[1])
            pred_cls = 0 if p_noh >= tau else 1
            pred_label = self.binary_names[pred_cls]
            conf = float(probs_np[pred_cls])

            if pred_cls == 1:
                n_helmet += 1
            else:
                n_nohelmet += 1

            # Step 8: Class-Specific Grad-CAM theo đúng lớp dự đoán pred_cls
            cam_224 = self.compute_class_gradcam(x_img, target_cls=pred_cls)
            cam_jet = cv2.applyColorMap((cam_224 * 255).astype(np.uint8), cv2.COLORMAP_JET)
            gradcam_overlay_bgr = cv2.addWeighted(head_224, 0.55, cam_jet, 0.45, 0)

            color = (0, 220, 0) if pred_cls == 1 else (0, 0, 255)
            dx1, dy1, dx2, dy2 = def_coords
            px1, py1, px2, py2 = pose_coords
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thickness=2)
            cv2.rectangle(vis_img, (max(0, dx1), max(0, dy1)), (min(w_img, dx2), min(h_img, dy2)), (255, 255, 0), thickness=1)
            cv2.rectangle(vis_img, (max(0, px1), max(0, py1)), (min(w_img, px2), min(h_img, py2)), (0, 255, 255), thickness=2)
            tag = f"{r['id']} {pred_label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis_img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(vis_img, tag, (x1 + 3, max(th + 1, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            staged.append({
                "rider": r,
                "box": box,
                "def_coords": def_coords,
                "pose_raw_coords": pose_raw_coords,
                "pose_coords": pose_coords,
                "dx_shift": (0.5 * (px1 + px2)) - (0.5 * (x1 + x2)),
                "pose_tier": pose_tier,
                "pre_shrink_side_px": pre_shrink_side_px,
                "side_px": raw_side_px,
                "was_shrunk": was_shrunk,
                "def_side_px": int(def_crop.shape[0]),
                "scene": q["scene"],
                "enhanced": bool(enh_flag),
                "unsharp": bool(do_unsharp),
                "q_median": round(q["q_median"], 1),
                "q_std": round(q["q_std"], 1),
                "pred_cls": pred_cls,
                "pred_label": pred_label,
                "conf": round(conf, 4),
                "p_nohelmet": round(p_noh, 4),
                "p_helmet": round(p_hel, 4),
                "p_nohelmet_orig": round(float(probs_orig[0, 0].cpu().item()), 4),
                "p_nohelmet_flip": round(p_noh_flip, 4) if p_noh_flip is not None else None,
                "def_crop": def_crop,
                "pose_raw_crop": pose_raw_crop,
                "pose_crop": pose_crop,
                "env_crop": env_crop,
                "head_224": head_224,
                "dome_vis_bgr": dome_vis_bgr,
                "gradcam_overlay_bgr": gradcam_overlay_bgr,
            })

        for idx, st in enumerate(staged, 1):
            x1, y1, x2, y2 = st["box"]
            dx1, dy1, dx2, dy2 = st["def_coords"]
            px1, py1, px2, py2 = st["pose_coords"]
            pad = max(25, (x2 - x1) // 3)
            zx1 = max(0, min(x1, dx1, px1) - pad)
            zy1 = max(0, min(y1, dy1, py1) - pad)
            zx2 = min(w_img, max(x2, dx2, px2) + pad)
            zy2 = min(h_img, max(y2, dy2, py2) + pad)
            zoom_crop = vis_img[zy1:zy2, zx1:zx2]

            r_obj = st["rider"]
            parts_tag = []
            if self.use_upper_dome:
                parts_tag.append(f"Dome({self.bottleneck_dim}D)")
            if self.use_layer3:
                l3_lbl = "DomeL3" if self.use_dome_layer3 else "L3"
                parts_tag.append(f"{l3_lbl}({self.layer3_dim}D)")
            if self.use_gap4:
                parts_tag.append(f"GAP4({self.gap4_dim}D)")
            l3_tag = "+".join(parts_tag)
            dome_pct = "100%" if not self.use_gap4 else f"{round((self.bottleneck_dim + (self.layer3_dim if self.use_dome_layer3 else 0)) / (self.bottleneck_dim + self.layer3_dim + self.gap4_dim) * 100)}%"
            dome_sub = (
                f"Dome 7×7 ({self.bottleneck_dim}D) + Dome-L3 14×14 ({self.layer3_dim}D) · {dome_pct} Upper-Dome (σx={self.dome_sigma_x:.2f}, σy={self.dome_sigma_y:.2f})"
                if self.use_dome_layer3
                else f"Tâm y={self.dome_center_y:.2f}, σx={self.dome_sigma_x:.2f}, σy={self.dome_sigma_y:.2f}, 2 hàng đáy ×{self.dome_bottom_weight:.2f}"
            )
            shrink_sub = (
                f"Thu gọn {st['pre_shrink_side_px']}→{st['side_px']}px (×{self.head_shrink_scale:.2f}, giữ đỉnh đầu)"
                if st["was_shrunk"]
                else f"≤{self.head_shrink_min_px}px · Giữ nguyên ({st['side_px']}×{st['side_px']}px)"
            )
            rider_results.append({
                "index": idx,
                "rider_id": r_obj["id"],
                "motorcycle_id": r_obj["motorcycle_id"],
                "bbox": st["box"],
                "def_head_bbox": list(st["def_coords"]),
                "pose_head_bbox": list(st["pose_coords"]),
                "dx_shift": round(st["dx_shift"], 1),
                "pose_tier": st["pose_tier"],
                "pre_shrink_side_px": st["pre_shrink_side_px"],
                "side_px": st["side_px"],
                "was_shrunk": st["was_shrunk"],
                "scene": st["scene"],
                "enhanced": st["enhanced"],
                "unsharp": st["unsharp"],
                "q_median": st["q_median"],
                "q_std": st["q_std"],
                "pred_cls": st["pred_cls"],
                "pred_label": st["pred_label"],
                "confidence": st["conf"],
                "p_helmet": st["p_helmet"],
                "p_nohelmet": st["p_nohelmet"],
                "p_nohelmet_orig": st["p_nohelmet_orig"],
                "p_nohelmet_flip": st["p_nohelmet_flip"],
                "steps": [
                    {
                        "step": "01",
                        "title": "1. Định vị Rider (Zoom)",
                        "subtitle": f"dx={st['dx_shift']:+.1f}px | Cyan=Default, Vàng=Pose+Shrink",
                        "image": _encode_png_data_url(zoom_crop),
                    },
                    {
                        "step": "02",
                        "title": "2. Default SquareHeadROI",
                        "subtitle": f"Tâm ngang 0.5*(x1+x2) ({st['def_side_px']}×{st['def_side_px']}px)",
                        "image": _encode_png_data_url(st["def_crop"]),
                    },
                    {
                        "step": "03",
                        "title": "3. YOLOv8n-pose 3-Tier ROI",
                        "subtitle": f"[{st['pose_tier']}] trước thu gọn ({st['pre_shrink_side_px']}×{st['pre_shrink_side_px']}px)",
                        "image": _encode_png_data_url(st["pose_raw_crop"]),
                    },
                    {
                        "step": "04",
                        "title": f"4. Thu gọn HeadROI (>{self.head_shrink_min_px}px)",
                        "subtitle": shrink_sub,
                        "image": _encode_png_data_url(st["pose_crop"]),
                    },
                    {
                        "step": "05",
                        "title": "5. Đo sáng Env (+50% Box)",
                        "subtitle": f"{st['scene']} (med={st['q_median']:.0f}, std={st['q_std']:.0f})",
                        "image": _encode_png_data_url(st["env_crop"]),
                    },
                    {
                        "step": "06",
                        "title": "6. Enhance + 224 + Adaptive Unsharp",
                        "subtitle": f"CLAHE={st['enhanced']} · Unsharp={st['unsharp']} (ngưỡng ≥{self.unsharp_min_side_px}px)",
                        "image": _encode_png_data_url(st["head_224"]),
                    },
                    {
                        "step": "07",
                        "title": "7. Upper-Dome Mask (7×7 & 14×14)",
                        "subtitle": dome_sub,
                        "image": _encode_png_data_url(st["dome_vis_bgr"]),
                    },
                    {
                        "step": "08",
                        "title": f"8. HiResCAM ({st['pred_label']})",
                        "subtitle": f"ResNet-18 {l3_tag} · Lớp {st['pred_label']}",
                        "image": _encode_png_data_url(st["gradcam_overlay_bgr"]),
                    },
                ],
            })

        return {
            "mode": "cnn",
            "available": True,
            "model_name": self.model_name,
            "tau_nohelmet": tau,
            "use_tta": self.use_tta,
            "prior_logit_shift": round(self.prior_logit_shift, 4),
            "top_frame_dark": top_dark,
            "top_frame_median": round(top_median, 1),
            "summary": {
                "total_riders_classified": len(rider_results),
                "helmet": n_helmet,
                "no_helmet": n_nohelmet,
            },
            "riders": rider_results,
        }
