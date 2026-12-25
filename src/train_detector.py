import torch
from torch import nn
from torch.utils.data import DataLoader
from detector_data import SignScenes
from detector_model import DetectorCNN

# IoU: overlap between two boxes (0 = no overlap, 1 = perfect)
def iou(a, b):
    w = (torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0)
    h = (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a + area_b - w * h + 1e-6)

device = "cuda" if torch.cuda.is_available() else "cpu"

train_data = SignScenes("train", 8000)
val_data = SignScenes("test", 1000)
train_data.backgrounds = train_data.backgrounds[:500]   # different roads for validation
val_data.backgrounds = val_data.backgrounds[500:]

torch.manual_seed(0)
val_loader = DataLoader([val_data[i] for i in range(len(val_data))], batch_size=64)   # fixed set
train_loader = DataLoader(train_data, batch_size=64)

model = DetectorCNN().to(device)
loss_fn = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
best_iou = 0

for epoch in range(30):
    model.train()
    for images, boxes in train_loader:
        loss = loss_fn(model(images.to(device)), boxes.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    scores = []
    with torch.no_grad():
        for images, boxes in val_loader:
            scores.append(iou(model(images.to(device)).cpu(), boxes))
    mean_iou = torch.cat(scores).mean().item()
    print(f"Epoch {epoch + 1} | val IoU {mean_iou:.3f}")

    if mean_iou > best_iou:
        best_iou = mean_iou
        torch.save(model.state_dict(), "models/detector.pt")

print(f"Best IoU: {best_iou:.3f}")