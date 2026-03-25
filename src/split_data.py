import os
import shutil
import random

# Paths
SOURCE_DIR = "data"   # where current folders are
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"

SPLIT_RATIO = 0.8  # 80% train, 20% val

# Create train/val folders
for split in [TRAIN_DIR, VAL_DIR]:
    os.makedirs(split, exist_ok=True)

classes = [d for d in os.listdir(SOURCE_DIR) 
           if os.path.isdir(os.path.join(SOURCE_DIR, d)) 
           and d not in ["train", "val"]]

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(cls_path)
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    # Create class folders
    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)

    # Move images
    for img in train_imgs:
        shutil.move(os.path.join(cls_path, img),
                    os.path.join(TRAIN_DIR, cls, img))

    for img in val_imgs:
        shutil.move(os.path.join(cls_path, img),
                    os.path.join(VAL_DIR, cls, img))

    print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val")

print(" Dataset split complete!")