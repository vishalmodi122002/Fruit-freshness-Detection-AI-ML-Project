import os
from PIL import Image

# ---------- CONFIG ----------
DATA_DIR = "Food_Freshness_Dataset"
# Set SAVE_DIR to None to overwrite original images
SAVE_DIR = None  # e.g., "Food_Freshness_Dataset_RGB" to save separately
# ----------------------------

def convert_image(path, save_path=None):
    img = Image.open(path)
    img = img.convert("RGB")  # Convert to RGB
    if save_path:
        img.save(save_path)
    else:
        img.save(path)  # Overwrite original
    print(f"Converted: {path}")

def convert_dataset(data_dir, save_dir=None):
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp")):
                full_path = os.path.join(root, file)
                if save_dir:
                    rel_path = os.path.relpath(full_path, data_dir)
                    save_path = os.path.join(save_dir, rel_path)
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    convert_image(full_path, save_path)
                else:
                    convert_image(full_path)

if __name__ == "__main__":
    if SAVE_DIR:
        os.makedirs(SAVE_DIR, exist_ok=True)
    convert_dataset(DATA_DIR, SAVE_DIR)
    print("All images converted to RGB!")
