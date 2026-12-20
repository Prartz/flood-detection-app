import json
from pathlib import Path
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(page_title="FloodSight AI — Sen1Floods11", layout="wide")

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "web_assets"
METRICS_PATH = ASSETS_DIR / "metrics.json"

st.title("AI-Based Satellite Flood Detection (Sentinel-1 + U-Net)")
st.caption(
    "Academic prototype trained on Sen1Floods11. Not a replacement for official flood maps, "
    "government alerts, or on-ground verification."
)

if not METRICS_PATH.exists():
    st.error(f"Missing {METRICS_PATH}. Extract flood_website_bundle.zip inside this folder first.")
    st.stop()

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
sample_ids = [s["id"] for s in samples]
selected_id = st.selectbox("Choose a Sen1Floods11 test tile", sample_ids)
sample = next(s for s in samples if s["id"] == selected_id)

flood_pct = sample["flood_pixel_ratio"] * 100
st.info(f"Tile **{selected_id}** — Estimated flooded pixel share: **{flood_pct:.2f}%** (model-derived estimate)")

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