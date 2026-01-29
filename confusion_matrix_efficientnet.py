import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix

# =========================
# PATHS (EDIT IF NEEDED)
# =========================
DATASET_DIR = "Food_Freshness_Dataset"
MODEL_PATH = "efficientnet_multiclass.h5"   # or .keras
OUTPUT_PATH = "EfficientNet_Confusion_Matrix.png"

# =========================
# IMAGE SETTINGS
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# =========================
# DATA GENERATOR (20% validation)
# =========================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

class_names = list(val_data.class_indices.keys())

# =========================
# LOAD MODEL
# =========================
model = load_model(MODEL_PATH)

# =========================
# PREDICTIONS
# =========================
predictions = model.predict(val_data)
y_pred = np.argmax(predictions, axis=1)
y_true = val_data.classes

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true, y_pred)

# =========================
# PLOT CONFUSION MATRIX
# =========================
plt.figure(figsize=(18, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix - EfficientNet", fontsize=16)
plt.xlabel("Predicted", fontsize=12)
plt.ylabel("Actual", fontsize=12)
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print(f"✅ Confusion matrix saved as: {OUTPUT_PATH}")
