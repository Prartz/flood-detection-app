import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

st.set_page_config(page_title="FloodSight AI — Sen1Floods11", layout="wide")

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "web_assets"
METRICS_PATH = ASSETS_DIR / "metrics.json"
CKPT_PATH = BASE_DIR / "best_unet_flood.pt"


def double_conv(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.enc1 = double_conv(in_channels, 16)
        self.enc2 = double_conv(16, 32)
        self.enc3 = double_conv(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(64, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = double_conv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = double_conv(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = double_conv(32, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


@st.cache_resource
def load_model():
    if not CKPT_PATH.exists():
        return None
    model = UNet(in_channels=2)
    state = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess_uploaded_image(uploaded_file) -> tuple[torch.Tensor, np.ndarray, str]:
    suffix = Path(uploaded_file.name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if suffix in {".tif", ".tiff"}:
        try:
            import rasterio
            from rasterio.io import MemoryFile

            with MemoryFile(raw_bytes) as memfile:
                with memfile.open() as src:
                    arr = src.read().astype(np.float32)

            if arr.ndim == 2:
                arr = np.stack([arr, arr], axis=0)
            elif arr.shape[0] == 1:
                arr = np.repeat(arr, 2, axis=0)
            else:
                arr = arr[:2]

            arr = np.nan_to_num(arr, nan=-35.0, posinf=0.0, neginf=-35.0)
            norm = np.clip((arr + 35.0) / 35.0, 0.0, 1.0)
            vis = (norm[0] * 255).astype(np.uint8)
            mode_note = "GeoTIFF SAR input detected (2-band VV/VH normalized via rasterio)."
        except Exception:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
            arr_gray = np.asarray(pil_img, dtype=np.float32) / 255.0
            norm = np.stack([arr_gray, arr_gray], axis=0)
            vis = (arr_gray * 255).astype(np.uint8)
            mode_note = (
                "GeoTIFF fallback: rasterio unavailable on this deployment, so the file was read "
                "as a grayscale image via Pillow (georeferencing and multi-band dB scaling skipped)."
            )
    else:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        arr_gray = np.asarray(pil_img, dtype=np.float32) / 255.0
        norm = np.stack([arr_gray, arr_gray], axis=0)
        vis = (arr_gray * 255).astype(np.uint8)
        mode_note = (
            "Standard image (PNG/JPG) converted to grayscale proxy channels. "
            "Accuracy is only validated on Sentinel-1 SAR tiles."
        )

    tensor = torch.from_numpy(norm).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(128, 128), mode="bilinear", align_corners=False)
    return tensor, vis, mode_note


def make_overlay(vis_gray: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    base_rgb = np.stack([vis_gray, vis_gray, vis_gray], axis=-1).astype(np.float32)
    overlay = base_rgb.copy()
    overlay[mask_bool] = [255.0, 70.0, 70.0]
    blended = np.where(mask_bool[..., None], 0.55 * base_rgb + 0.45 * overlay, base_rgb)
    return np.clip(blended, 0, 255).astype(np.uint8)


st.title("AI-Based Satellite Flood Detection (Sentinel-1 + U-Net)")
st.caption(
    "Final-year academic prototype trained on Sen1Floods11. Not a replacement for official flood maps, "
    "government alerts, or on-ground verification."
)

tab_upload, tab_bench = st.tabs(["Upload & Detect Flood", "Test Set Benchmarks"])

with tab_upload:
    st.subheader("Upload an Image to Check for Flood")
    model = load_model()
    if model is None:
        st.error("Missing `best_unet_flood.pt` in the repository root. Upload it to GitHub to run live inference.")
    else:
        uploaded = st.file_uploader(
            "Upload a Sentinel-1 GeoTIFF (.tif/.tiff) or demo image (.png/.jpg/.jpeg)",
            type=["tif", "tiff", "png", "jpg", "jpeg"],
        )
        threshold = st.slider("Flood Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

        if uploaded is not None:
            try:
                x, vis_gray, mode_note = preprocess_uploaded_image(uploaded)
                with torch.no_grad():
                    probs = torch.sigmoid(model(x)).squeeze().numpy()

                probs_vis = (
                    np.asarray(
                        Image.fromarray((probs * 255).astype(np.uint8)).resize(vis_gray.shape[::-1], Image.BILINEAR),
                        dtype=np.float32,
                    )
                    / 255.0
                )
                mask_bool = probs_vis >= threshold
                flood_pct = float(mask_bool.mean() * 100.0)

                st.info(mode_note)
                verdict = "Flood Detected" if flood_pct >= 1.0 else "Minimal / No Flood Detected"
                k1, k2, k3 = st.columns(3)
                k1.metric("Prediction Status", verdict)
                k2.metric("Estimated Flooded Area", f"{flood_pct:.2f}%")
                k3.metric("Max Flood Probability", f"{probs_vis.max():.2f}")

                overlay_img = make_overlay(vis_gray, mask_bool)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Input Image**")
                    st.image(vis_gray, use_container_width=True)
                with c2:
                    st.markdown("**Predicted Flood Mask**")
                    st.image((mask_bool.astype(np.uint8) * 255), use_container_width=True)
                with c3:
                    st.markdown("**Flood Overlay**")
                    st.image(overlay_img, use_container_width=True)
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

with tab_bench:
    if not METRICS_PATH.exists():
        st.warning(f"Missing {METRICS_PATH}.")
    else:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        base = data["baseline_vv_threshold"]
        unet = data["unet"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("U-Net IoU", f"{unet['iou']:.4f}", f"{unet['iou'] - base['iou']:+.4f}")
        c2.metric("U-Net F1-Score", f"{unet['f1']:.4f}", f"{unet['f1'] - base['f1']:+.4f}")
        c3.metric("U-Net Precision", f"{unet['precision']:.4f}", f"{unet['precision'] - base['precision']:+.4f}")
        c4.metric("U-Net Recall", f"{unet['recall']:.4f}", f"{unet['recall'] - base['recall']:+.4f}")

        st.subheader("Model Comparison (Held-Out Test Set)")
        df = pd.DataFrame(
            {
                "Baseline (VV < -17 dB)": [base["precision"], base["recall"], base["f1"], base["iou"]],
                "U-Net": [unet["precision"], unet["recall"], unet["f1"], unet["iou"]],
            },
            index=["Precision", "Recall", "F1-Score", "IoU"],
        )
        st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
        st.bar_chart(df)

        st.subheader("Test Tile Inspector")
        samples = data.get("samples", [])
        if samples:
            selected_id = st.selectbox("Choose a Sen1Floods11 test tile", [s["id"] for s in samples])
            sample = next(s for s in samples if s["id"] == selected_id)
            st.info(
                f"Tile **{selected_id}** — Estimated flooded pixel share: "
                f"**{sample['flood_pixel_ratio'] * 100:.2f}%** (model-derived estimate)"
            )
            col_sar, col_pred, col_gt = st.columns(3)
            for col, key, label in [
                (col_sar, "sar_file", "Sentinel-1 SAR (VV normalized)"),
                (col_pred, "pred_file", "U-Net Predicted Mask"),
                (col_gt, "gt_file", "Reference LabelHand"),
            ]:
                img_path = ASSETS_DIR / sample[key]
                with col:
                    st.markdown(f"**{label}**")
                    if img_path.exists():
                        st.image(Image.open(img_path), use_container_width=True)
                    else:
                        st.warning(f"Missing {sample[key]}")
