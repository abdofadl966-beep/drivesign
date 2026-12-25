import torch
from torch import nn
from data import train_loader, val_loader
from model import BetterCNN

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", device)

model = BetterCNN().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
best_acc = 0

for epoch in range(20):
    # Training
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += len(labels)

    acc = correct / total
    print(f"Epoch {epoch + 1} | loss {total_loss / len(train_loader):.3f} | val acc {acc:.2%}")

    # Keep only the best model
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "models/better_cnn.pt")

print(f"Best val acc: {best_acc:.2%}")