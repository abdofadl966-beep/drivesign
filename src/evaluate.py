import torch
import matplotlib.pyplot as plt
from data import test_loader
from model import BetterCNN
from labels import NAMES

device = "cuda" if torch.cuda.is_available() else "cpu"

model = BetterCNN()
model.load_state_dict(torch.load("models/better_cnn.pt", map_location=device))
model.to(device).eval()

# Confusion matrix: rows = true class, columns = predicted class
matrix = torch.zeros(43, 43, dtype=torch.int)
with torch.no_grad():
    for images, labels in test_loader:
        preds = model(images.to(device)).argmax(1).cpu()
        for true, pred in zip(labels, preds):
            matrix[true, pred] += 1

correct = matrix.diag()
precision = correct / matrix.sum(0).clamp(min=1)
recall = correct / matrix.sum(1).clamp(min=1)
f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)

print(f"Accuracy:  {correct.sum() / matrix.sum():.2%}")
print(f"Precision: {precision.mean():.2%}")
print(f"Recall:    {recall.mean():.2%}")
print(f"F1-score:  {f1.mean():.2%}")

print("\nMost common mistakes:")
mistakes = matrix.clone().fill_diagonal_(0)
counts, places = mistakes.flatten().topk(5)
for count, place in zip(counts.tolist(), places.tolist()):
    print(f"{NAMES[place // 43]} -> {NAMES[place % 43]}: {count} times")

plt.figure(figsize=(9, 8))
plt.imshow(matrix, cmap="Blues")
plt.colorbar()
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.show()