from pathlib import Path
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import v2

SIZE = 128
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
jitter = v2.ColorJitter(brightness=0.5, contrast=0.5)

def rand(low, high):
    return torch.randint(low, high + 1, (1,)).item()

class SignScenes(Dataset):
    def __init__(self, split, length):
        self.signs = datasets.GTSRB("data", split=split, download=True)
        files = [f for f in Path("data/backgrounds").glob("*")
                 if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        self.backgrounds = [Image.open(f).convert("RGB").resize((256, 256)) for f in files]
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        # Random part of a random road photo
        background = self.backgrounds[rand(0, len(self.backgrounds) - 1)]
        x, y = rand(0, 256 - SIZE), rand(0, 256 - SIZE)
        scene = background.crop((x, y, x + SIZE, y + SIZE))

        # Paste a random sign with a random size and place
        
        sign, _ = self.signs[rand(0, len(self.signs) - 1)]
        w = rand(20, 80)
        h = min(int(w * rand(8, 20) / 10), SIZE)      # stretched signs too
        left, top = rand(0, SIZE - w), rand(0, SIZE - h)
        scene.paste(sign.resize((w, h)), (left, top))

        box = torch.tensor([left, top, left + w, top + h]) / SIZE   # values 0 to 1
        return jitter(to_tensor(scene)), box

if __name__ == "__main__":
    data = SignScenes("train", 8)
    for i in range(8):
        image, box = data[i]
        x1, y1, x2, y2 = (box * SIZE).tolist()
        plt.subplot(2, 4, i + 1)
        plt.imshow(image.permute(1, 2, 0))
        plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", linewidth=2))
        plt.axis("off")
    plt.show()