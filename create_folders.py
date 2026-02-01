# create_folders.py

import os

# Define the folders to be created
folders = [
    "dataset/tumor",
    "dataset/no_tumor"
]

# Create each folder if it doesn't already exist
for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"✅ Created: {folder}")
