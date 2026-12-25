import sys
import torch
from PIL import Image, ImageDraw
from detector_model import DetectorCNN
from predict import model as classifier, transform, device
from labels import NAMES

detector = DetectorCNN()
detector.load_state_dict(torch.load("models/detector.pt", map_location=device))
detector.to(device).eval()

def detect(image):
    with torch.no_grad():
        # 1) Where is the sign?
        small = transform.transforms[0](image.resize((128, 128)))
        small = transform.transforms[2](small).unsqueeze(0).to(device)
        x1, y1, x2, y2 = detector(small)[0].tolist()
        w, h = image.size
        box = (int(x1 * w), int(y1 * h), max(int(x2 * w), int(x1 * w) + 1), max(int(y2 * h), int(y1 * h) + 1))

        # 2) What is it?
        crop = transform(image.crop(box)).unsqueeze(0).to(device)
        conf, index = classifier(crop).softmax(1)[0].max(0)
    return box, index.item(), conf.item()

if __name__ == "__main__":
    image = Image.open(sys.argv[1]).convert("RGB")
    box, index, conf = detect(image)
    print(NAMES[index], f"{conf:.1%}")
    ImageDraw.Draw(image).rectangle(box, outline="lime", width=max(3, image.width // 150))
    image.save("results/detected.jpg")
    image.show()