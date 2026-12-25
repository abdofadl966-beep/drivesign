import io
import os
import sys
from pathlib import Path
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# Let this file find the code in src and the models in models
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
os.chdir(ROOT)

from predict import predict
from detect import detect
from labels import NAMES

st.set_page_config(page_title="DriveSign", page_icon="🚦", layout="centered")

# Header banner
st.markdown("""
<div style="background:linear-gradient(90deg,#1E293B,#334155); padding:22px 28px;
            border-radius:14px; border-left:6px solid #F4B400; margin-bottom:20px;">
  <h1 style="margin:0; padding:0; color:#F8FAFC;">🚦 DriveSign</h1>
  <p style="margin:6px 0 0; color:#CBD5E1;">Traffic sign detection and recognition</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Model performance")
    st.metric("Classification accuracy", "97.23%")
    st.metric("Detection IoU (synthetic)", "0.838")
    st.metric("Sign classes", "43")
    st.caption("Both CNNs were built and trained by our team using PyTorch.")

mode = st.radio("Image type", ["Road photo", "Close-up sign"], horizontal=True)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if not file:
    st.info("Upload a photo to start. Works best when the sign is clear and close.")
    st.stop()

image = Image.open(file).convert("RGB")
sign = image

with st.spinner("Analyzing..."):
    if mode == "Road photo":
        box, index, conf = detect(image)
        sign = image.crop(box)
        draw = ImageDraw.Draw(image)
        draw.rectangle(box, outline="#00FF66", width=max(3, image.width // 150))

        # Write the sign name above the box
        font = ImageFont.load_default(size=max(16, image.width // 30))
        label = f"{NAMES[index]} {conf:.0%}" if conf >= 0.9 else "Not sure"
        position = (box[0], max(0, box[1] - font.size - 12))
        draw.rectangle(draw.textbbox(position, label, font=font), fill="#00FF66")
        draw.text(position, label, fill="black", font=font)
    else:
        file.seek(0)
        index, conf = predict(file)

left, right = st.columns([3, 2], gap="large")

with left:
    st.image(image, width=400)

with right:
    with st.container(border=True):
        st.image(sign, width=150)
        st.caption("Result")
        st.subheader(NAMES[index])
        st.progress(conf, text=f"Confidence: {conf:.1%}")
        if conf >= 0.9:
            st.success("High confidence")
        else:
            st.warning("Not sure, check the image")

# Save the result
buffer = io.BytesIO()
image.save(buffer, format="PNG")
st.download_button("Download result", buffer.getvalue(), "drivesign_result.png", "image/png")