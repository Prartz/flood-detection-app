import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

st.set_page_config(page_title="FloodSight AI", page_icon="🌊", layout="wide")

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "web_assets"
METRICS_PATH = ASSETS_DIR / "metrics.json"
CKPT_PATH = BASE_DIR / "best_unet_flood.pt"
HERO_IMG_PATH = ASSETS_DIR / "hero_flood.jpg"

# Ocean Depths palette
NAVY = "#1a2332"
SURFACE = "#223049"
LINE = "#31425c"
TEAL = "#2d8b8b"
SEAFOAM = "#a8dadc"
CREAM = "#f1faee"
MUTED = "#9fb3c8"
FLOOD_RGB = (64, 224, 230)  # overlay colour for flooded pixels


# ---------- Assets ----------
@st.cache_data
def get_hero_data_uri() -> str | None:
    candidates = [HERO_IMG_PATH, ASSETS_DIR / "hero_flood.png"]
    if ASSETS_DIR.exists():
        for path in sorted(ASSETS_DIR.iterdir()):
            if path.is_file() and path.stem.lower() == "hero_flood" and path not in candidates:
                candidates.append(path)

    for candidate in candidates:
        if candidate.exists():
            suffix = candidate.suffix.lower()
            mime = "image/png" if suffix == ".png" else "image/jpeg"
            encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
    return None


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- Styling ----------
hero_uri = get_hero_data_uri()
# Soft veil so the colorful flood photo stays visible while keeping text legible
page_bg = (
    f"linear-gradient(rgba(26,35,50,0.68), rgba(26,35,50,0.86)), url('{hero_uri}')"
    if hero_uri
    else f"linear-gradient(135deg, {NAVY}, #0f3b57)"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Sora:wght@600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', 'DejaVu Sans', sans-serif; }
h1, h2, h3 { font-family: 'Sora', 'DejaVu Sans', sans-serif; letter-spacing: -0.01em; }
.stApp {
    background-image: __PAGE__;
    background-size: cover;
    background-position: center top;
    background-repeat: no-repeat;
    background-color: __NAVY__;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
footer, #MainMenu { visibility: hidden; }

/* Hero */
.hero {
    background: rgba(34,48,73,0.72);
    backdrop-filter: blur(6px);
    border: 1px solid __LINE__;
    border-bottom: 3px solid __TEAL__;
    border-radius: 12px;
    padding: 2.4rem 2.2rem 2rem;
    margin-bottom: 1.4rem;
}
.hero h1 { margin: 0 0 .5rem; font-size: 2.2rem; color: __CREAM__; }
.hero p { margin: 0; max-width: 620px; color: __SEAFOAM__; font-size: 1.05rem; line-height: 1.5; }
.tags { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1rem; }
.tag {
    border: 1px solid rgba(168,218,220,0.35);
    background: rgba(34,48,73,0.55);
    color: __SEAFOAM__;
    padding: .15rem .65rem; border-radius: 6px; font-size: .82rem;
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(34,48,73,0.92); border: 1px solid __LINE__;
    border-radius: 10px; padding: .9rem 1.1rem;
}
[data-testid="stMetricLabel"] { color: __MUTED__; }
[data-testid="stMetricValue"] { font-family: 'Sora', sans-serif; }

/* Status block */
.status {
    background: rgba(34,48,73,0.92); border: 1px solid __LINE__;
    border-radius: 10px; padding: .9rem 1.1rem; height: 100%;
}
.status .label { color: __MUTED__; font-size: .875rem; margin-bottom: .45rem; }
.pill { display: inline-block; padding: .2rem .8rem; border-radius: 999px; font-weight: 600; font-size: .95rem; }
.pill.flood { background: rgba(233,162,59,0.16); color: #f3b95f; border: 1px solid rgba(233,162,59,0.55); }
.pill.clear { background: rgba(168,218,220,0.14); color: __SEAFOAM__; border: 1px solid rgba(168,218,220,0.42); }

/* Legend */
.legend { display: flex; flex-wrap: wrap; gap: 1.2rem; color: __MUTED__; font-size: .9rem; margin: .2rem 0 .8rem; }
.swatch { display: inline-block; width: .8rem; height: .8rem; border-radius: 3px; margin-right: .4rem; vertical-align: -1px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid __LINE__; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: .6rem 0; }

/* Notices */
.hint { color: __MUTED__; font-size: .92rem; line-height: 1.55; }

@media (max-width: 768px) {
    .hero { padding: 1.5rem 1.25rem 1.35rem; }
    .hero h1 { font-size: 1.65rem; }
    .block-container { padding-top: 1.1rem; }
}
</style>
"""
for key, val in {
    "__PAGE__": page_bg,
    "__NAVY__": NAVY,
    "__LINE__": LINE,
    "__TEAL__": TEAL,
    "__CREAM__": CREAM,
    "__SEAFOAM__": SEAFOAM,
    "__SURFACE__": SURFACE,
    "__MUTED__": MUTED,
}.items():
    CSS = CSS.replace(key, val)
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Model ----------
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
    try:
        state = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# ---------- Preprocessing & rendering ----------
def preprocess_image(raw_bytes: bytes, filename: str) -> tuple[torch.Tensor, np.ndarray, str, bool]:
    """Returns (tensor, grayscale preview, note, is_validated_input)."""
    suffix = Path(filename).suffix.lower()

    if suffix in {".tif", ".tiff"}:
        try:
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
            note = "Sentinel-1 GeoTIFF read as two bands (VV, VH) in dB."
            validated = True
        except Exception as exc:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
            gray = np.asarray(pil_img, dtype=np.float32) / 255.0
            norm = np.stack([gray, gray], axis=0)
            vis = (gray * 255).astype(np.uint8)
            note = (
                f"GeoTIFF fallback via Pillow ({type(exc).__name__}): rasterio could not read "
                "this file directly, so georeferencing and multi-band dB scaling were skipped. "
                "Treat the result as a demo only."
            )
            validated = False
    else:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        gray = np.asarray(pil_img, dtype=np.float32) / 255.0
        norm = np.stack([gray, gray], axis=0)
        vis = (gray * 255).astype(np.uint8)
        note = (
            "PNG/JPG converted to grayscale and copied into both channels. "
            "The model was only validated on Sentinel-1 SAR, so treat this as a demo."
        )
        validated = False

    tensor = torch.from_numpy(norm).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(128, 128), mode="bilinear", align_corners=False)
    return tensor, vis, note, validated


def make_overlay(vis_gray: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    base = np.stack([vis_gray] * 3, axis=-1).astype(np.float32)
    colour = np.array(FLOOD_RGB, dtype=np.float32)
    out = base.copy()
    out[mask_bool] = 0.45 * base[mask_bool] + 0.55 * colour
    return np.clip(out, 0, 255).astype(np.uint8)


def make_mask_image(mask_bool: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_bool.shape, 3), dtype=np.uint8)
    out[:] = (26, 35, 50)
    out[mask_bool] = FLOOD_RGB
    return out


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <div class="tags">
            <span class="tag">Sentinel-1 SAR</span>
            <span class="tag">U-Net</span>
            <span class="tag">Sen1Floods11</span>
        </div>
        <h1>FloodSight AI</h1>
        <p>Maps flooded areas from satellite radar, which sees through cloud. Upload a tile,
        adjust the threshold, and compare the U-Net against a simple backscatter baseline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("About this project"):
    st.markdown(
        """
        <div class="hint">
        A final-year academic prototype. A 2-channel U-Net is trained on Sen1Floods11 Sentinel-1 tiles
        (VV and VH bands) to segment flooded pixels. The upload tab runs the model on your image.
        The benchmark tab shows results on a held-out test set against a VV &lt; -17 dB threshold baseline.
        PNG and JPG uploads are converted to grayscale and are not a valid test of accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

data = load_metrics()
tab_upload, tab_bench = st.tabs(["Detect flood", "Test-set results"])

# ---------- Tab 1: live inference ----------
with tab_upload:
    model = load_model()
    if model is None:
        st.error("`best_unet_flood.pt` is missing from the repository root. Add it to run predictions.")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left:
            uploaded = st.file_uploader(
                "Sentinel-1 GeoTIFF (.tif, .tiff) or demo image (.png, .jpg)",
                type=["tif", "tiff", "png", "jpg", "jpeg"],
            )
        with right:
            threshold = st.slider(
                "Flood probability threshold",
                0.10,
                0.90,
                0.50,
                0.05,
                help="Pixels at or above this probability are marked as flooded.",
            )
            samples = (data or {}).get("samples", [])
            sample_id = None
            if samples:
                choice = st.selectbox(
                    "Or try a test tile",
                    ["None"] + [s["id"] for s in samples],
                    key="upload_tile_picker",
                )
                sample_id = None if choice == "None" else choice

        source = None  # (bytes, filename)
        if uploaded is not None:
            source = (uploaded.getvalue(), uploaded.name)
        elif sample_id:
            sample = next(s for s in samples if s["id"] == sample_id)
            sar_path = ASSETS_DIR / sample["sar_file"]
            if sar_path.exists():
                source = (sar_path.read_bytes(), sar_path.name)
            else:
                st.warning(f"Missing sample file: {sample['sar_file']}")

        if source is None:
            st.markdown(
                '<p class="hint">Upload a file or pick a test tile to see the predicted flood mask. '
                "Best results come from two-band Sentinel-1 GeoTIFFs in dB.</p>",
                unsafe_allow_html=True,
            )
        else:
            try:
                x, vis_gray, note, validated = preprocess_image(*source)
                with torch.no_grad():
                    probs = torch.sigmoid(model(x)).squeeze().numpy()

                probs_vis = (
                    np.asarray(
                        Image.fromarray((probs * 255).astype(np.uint8)).resize(
                            vis_gray.shape[::-1], Image.BILINEAR
                        ),
                        dtype=np.float32,
                    )
                    / 255.0
                )
                mask_bool = probs_vis >= threshold
                flood_pct = float(mask_bool.mean() * 100.0)
                flooded = flood_pct >= 1.0

                (st.success if validated else st.warning)(note)

                k1, k2, k3 = st.columns(3)
                k1.metric("Flooded area", f"{flood_pct:.2f}%")
                k2.metric("Highest flood probability", f"{probs_vis.max():.2f}")
                k3.markdown(
                    f"""<div class="status"><div class="label">Result</div>
                    <span class="pill {'flood' if flooded else 'clear'}">
                    {'Flood detected' if flooded else 'Little or no flood'}</span></div>""",
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""<div class="legend">
                    <span><span class="swatch" style="background:rgb{FLOOD_RGB}"></span>Predicted flood</span>
                    <span>Status shows "Flood detected" when 1% or more of pixels are flooded.</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

                overlay_img = make_overlay(vis_gray, mask_bool)
                c1, c2, c3 = st.columns(3)
                c1.image(vis_gray, caption="Input", use_container_width=True, clamp=True)
                c2.image(make_mask_image(mask_bool), caption="Predicted mask", use_container_width=True)
                c3.image(overlay_img, caption="Overlay on input", use_container_width=True)

                st.download_button(
                    "Download mask (PNG)",
                    data=to_png_bytes(make_mask_image(mask_bool)),
                    file_name="flood_mask.png",
                    mime="image/png",
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

# ---------- Tab 2: benchmarks ----------
with tab_bench:
    if data is None:
        st.warning(f"`{METRICS_PATH}` is missing. Add it to see benchmark results.")
    else:
        base = data["baseline_vv_threshold"]
        unet = data["unet"]

        st.caption("Change shown under each value is U-Net minus the VV threshold baseline.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("IoU", f"{unet['iou']:.4f}", f"{unet['iou'] - base['iou']:+.4f}")
        c2.metric("F1 score", f"{unet['f1']:.4f}", f"{unet['f1'] - base['f1']:+.4f}")
        c3.metric("Precision", f"{unet['precision']:.4f}", f"{unet['precision'] - base['precision']:+.4f}")
        c4.metric("Recall", f"{unet['recall']:.4f}", f"{unet['recall'] - base['recall']:+.4f}")

        st.subheader("U-Net vs baseline")
        df = pd.DataFrame(
            {
                "Baseline (VV < -17 dB)": [base["precision"], base["recall"], base["f1"], base["iou"]],
                "U-Net": [unet["precision"], unet["recall"], unet["f1"], unet["iou"]],
            },
            index=["Precision", "Recall", "F1 score", "IoU"],
        )
        t1, t2 = st.columns([2, 3], gap="large")
        with t1:
            st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
        with t2:
            st.bar_chart(df, color=["#64788f", SEAFOAM])

        st.subheader("Inspect a test tile")
        samples = data.get("samples", [])
        if samples:
            selected_id = st.selectbox("Sen1Floods11 test tile", [s["id"] for s in samples], key="inspect")
            sample = next(s for s in samples if s["id"] == selected_id)
            st.markdown(
                f'<p class="hint">Estimated flooded share of this tile: '
                f'<strong>{sample["flood_pixel_ratio"] * 100:.2f}%</strong> (from the model, not the reference label).</p>',
                unsafe_allow_html=True,
            )
            cols = st.columns(3)
            for col, key, label in [
                (cols[0], "sar_file", "Sentinel-1 (VV, normalised)"),
                (cols[1], "pred_file", "U-Net prediction"),
                (cols[2], "gt_file", "Reference label (hand-labelled)"),
            ]:
                img_path = ASSETS_DIR / sample[key]
                if img_path.exists():
                    col.image(Image.open(img_path), caption=label, use_container_width=True)
                else:
                    col.warning(f"Missing {sample[key]}")
