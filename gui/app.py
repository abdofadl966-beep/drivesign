import io
import os
import subprocess
import sys
import time
from pathlib import Path
import cv2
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


def speak(text):
    # Windows built-in voice, runs in the background
    command = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"
    return subprocess.Popen(["powershell", "-NoProfile", "-Command", command])


def analyze_image(file):
    image = Image.open(file).convert("RGB")
    box, index, conf = detect(image)

    sign = image.crop(box)
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline="#00FF66", width=max(3, image.width // 150))
    font = ImageFont.load_default(size=max(16, image.width // 30))
    label = f"{NAMES[index]} {conf:.0%}" if conf >= 0.9 else "Not sure"
    position = (box[0], max(0, box[1] - font.size - 12))
    draw.rectangle(draw.textbbox(position, label, font=font), fill="#00FF66")
    draw.text(position, label, fill="black", font=font)
    return image, sign, index, conf


def run_camera(guide_box):
    video = cv2.VideoCapture(0)
    screen, result = st.empty(), st.empty()
    history = []                      # predictions of the last 15 frames
    voice, spoken_index, spoken_time = None, -1, 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                st.error("Camera not available")
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if guide_box:                      # fixed box in the middle, classifier only
                h, w = frame.shape[:2]
                s = h // 2
                box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
                buffer = io.BytesIO()
                image.crop(box).save(buffer, format="PNG")
                buffer.seek(0)
                index, conf = predict(buffer)
                cv2.rectangle(frame, box[:2], box[2:], (255, 255, 255), 1)
            else:                              # detector + classifier
                box, index, conf = detect(image)

            # Vote: a sign is accepted only if it wins 10 of the last 15 frames
            history = (history + [index if conf >= 0.9 else -1])[-15:]
            best = max(set(history), key=history.count)

            if best != -1 and history.count(best) >= 10:
                cv2.rectangle(frame, box[:2], box[2:], (0, 255, 0), 3)
                cv2.putText(frame, NAMES[best], (box[0], max(25, box[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                result.success(f"**{NAMES[best]}**")
                silent = voice is None or voice.poll() is not None
                if silent and (best != spoken_index or time.time() - spoken_time > 8):
                    voice = speak(NAMES[best])
                    spoken_index, spoken_time = best, time.time()
            else:
                result.empty()

            screen.image(frame, channels="BGR", width=600)
    finally:
        video.release()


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

image_tab, camera_tab = st.tabs(["🖼️ Image", "📷 Camera"])

with image_tab:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if file:
        with st.spinner("Analyzing..."):
            image, sign, index, conf = analyze_image(file)
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.image(image, width=400)
        with right:
            with st.container(border=True):
                st.image(sign, width=150)
                st.subheader(NAMES[index])
                st.progress(conf, text=f"Confidence: {conf:.1%}")
                if conf >= 0.9:
                    st.success("High confidence")
                else:
                    st.warning("Not sure, check the image")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        st.download_button("Download result", buffer.getvalue(), "drivesign_result.png", "image/png")
    else:
        st.info("Upload a photo to start. Works best when the sign is clear and close.")

with camera_tab:
    guide = st.checkbox("Use guide box (put the sign inside the white square)", value=True)
    if st.toggle("Start camera"):
        run_camera(guide)