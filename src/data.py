import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((48, 48)),
    v2.ToDtype(torch.float32, scale=True),
])

# Training images only: random rotation and lighting changes
train_transform = v2.Compose([
    v2.RandomRotation(15),
    v2.ColorJitter(brightness=0.5, contrast=0.5),
    transform,
])

full_train = datasets.GTSRB("data", split="train", transform=train_transform, download=True)
full_val = datasets.GTSRB("data", split="train", transform=transform)
test_data = datasets.GTSRB("data", split="test", transform=transform, download=True)

# Every 30 images in a row are the same sign, so we split by sign (not by image)
torch.manual_seed(42)
signs = torch.randperm(len(full_train) // 30).tolist()
val_count = int(0.15 * len(signs))

val_index = [s * 30 + i for s in signs[:val_count] for i in range(30)]
train_index = [s * 30 + i for s in signs[val_count:] for i in range(30)]

train_data = Subset(full_train, train_index)
val_data = Subset(full_val, val_index)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
val_loader = DataLoader(val_data, batch_size=128)
test_loader = DataLoader(test_data, batch_size=128)

# Runs only when you run this file directly
if __name__ == "__main__":
    print("Train:", len(train_data), "| Val:", len(val_data), "| Test:", len(test_data))
    images, labels = next(iter(train_loader))
    print("Batch:", images.shape, labels.shape)