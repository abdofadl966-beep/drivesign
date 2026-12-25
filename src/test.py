import torch
from data import test_loader
from model import SimpleCNN, BetterCNN

device = "cuda" if torch.cuda.is_available() else "cpu"

for name, model in [("simple_cnn", SimpleCNN()), ("better_cnn", BetterCNN())]:
    model.load_state_dict(torch.load(f"models/{name}.pt", map_location=device))
    model.to(device).eval()

    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += len(labels)

    print(f"{name}: test acc {correct / total:.2%}")