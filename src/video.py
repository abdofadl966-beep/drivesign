import subprocess
import sys
import time
import cv2
import torch
from PIL import Image
from detect import detect
from predict import model, transform, device
from labels import NAMES

def speak(text):
    command = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"
    subprocess.Popen(["powershell", "-NoProfile", "-Command", command])

def classify(image):
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0).to(device)).softmax(1)[0]
    conf, index = probs.max(0)
    return index.item(), conf.item()

video = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
guide_mode = True
last_index, count = -1, 0
spoken_index, spoken_time = -1, 0

while True:
    ok, frame = video.read()
    if not ok:
        break
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if guide_mode:                 # fixed box in the middle, classifier only
        h, w = frame.shape[:2]
        s = h // 2
        box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        index, conf = classify(image.crop(box))
        cv2.rectangle(frame, box[:2], box[2:], (255, 255, 255), 1)
    else:                          # detector + classifier
        box, index, conf = detect(image)

    count = count + 1 if index == last_index and conf >= 0.95 else 0
    last_index = index

    if count >= 5:
        cv2.rectangle(frame, box[:2], box[2:], (0, 255, 0), 3)
        cv2.putText(frame, NAMES[index], (box[0], max(25, box[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if index != spoken_index or time.time() - spoken_time > 5:
            speak(NAMES[index])
            spoken_index, spoken_time = index, time.time()

    cv2.imshow("DriveSign (m: mode, q: quit)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("m"):
        guide_mode = not guide_mode

video.release()
cv2.destroyAllWindows()