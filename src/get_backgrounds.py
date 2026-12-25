import shutil
from torchvision import datasets

data = datasets.Places365("data/places365", split="val", small=True, download=True)

# Keep only road scenes
roads = ["/h/highway", "/s/street", "/f/forest_road", "/f/field_road", "/d/desert_road", "/c/crosswalk"]
wanted = {data.class_to_idx[name] for name in roads}

count = 0
for path, label in data.imgs:
    if label in wanted:
        shutil.copy(path, f"data/backgrounds/road_{count}.jpg")
        count += 1
print("Road images:", count)
