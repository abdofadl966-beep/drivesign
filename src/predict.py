import torch
from PIL import Image
from torchvision.transforms import v2
from model import BetterCNN
from labels import NAMES

device = "cuda" if torch.cuda.is_available() else "cpu"

model = BetterCNN()
model.load_state_dict(torch.load("models/better_cnn.pt", map_location=device))
model.to(device).eval()

# Same preprocessing as validation and test
transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((48, 48)),
    v2.ToDtype(torch.float32, scale=True),
])

def predict(path):
    image = Image.open(path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)   # add batch dimension
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    conf, index = probs.max(0)
    return index.item(), conf.item()

if __name__ == "__main__":
    index, conf = predict("test_images/sign2.jpg")
    print(index, NAMES[index], f"{conf:.1%}")