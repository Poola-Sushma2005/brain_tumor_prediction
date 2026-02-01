# preprocess.py

import os
import cv2
import numpy as np
from pathlib import Path

def preprocess_image(image_path, target_size=(224, 224)):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[WARNING] Skipping unreadable image: {image_path}")
        return None
    image = cv2.resize(image, target_size)
    image = image / 255.0  # Normalize to [0,1]
    return image

def load_dataset(dataset_path):
    images = []
    labels = []
    
    classes = ['no_tumor', 'tumor']
    
    for label, class_name in enumerate(classes):
        class_dir = Path(dataset_path) / class_name
        if not class_dir.exists():
            print(f"[ERROR] Folder not found: {class_dir}")
            continue
        for file_name in os.listdir(class_dir):
            file_path = class_dir / file_name
            if file_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            img = preprocess_image(file_path)
            if img is not None:
                images.append(img)
                labels.append(label)

    return np.array(images), np.array(labels)

if __name__ == "__main__":
    dataset_path = "dataset"  # root dataset folder

    print("[INFO] Loading and preprocessing images...")
    X, y = load_dataset(dataset_path)

    print(f"[INFO] Dataset loaded: {X.shape[0]} images")
    print(f"Image shape: {X.shape[1:]}, Labels shape: {y.shape}")

    # Save as .npy files for faster loading later
    np.save("X.npy", X)
    np.save("y.npy", y)
    print("[INFO] Saved preprocessed dataset to X.npy and y.npy")
