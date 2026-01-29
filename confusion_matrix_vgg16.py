import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix

# ===============================
# PATHS (EDIT IF NEEDED)
# ===============================
MODEL_PATH = "vgg16_multiclass.keras"   # your trained VGG16 model
DATASET_DIR = "Food_Freshness_Dataset"  # main dataset folder
OUTPUT_IMAGE = "VGG16_Confusion_Matrix.png"

# ===============================
# IMAGE SETTINGS
# ===============================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ===============================
# DATA GENERATOR
# ===============================
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

test_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

class_names = list(test_data.class_indices.keys())

# ===============================
# LOAD MODEL
# ===============================
model = load_model(MODEL_PATH)

# ===============================
# PREDICTIONS
# ===============================
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_true, y_pred)

# ===============================
# PLOT & SAVE
# ===============================
plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    cbar=True
)

plt.title("Confusion Matrix – VGG16 Model")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(OUTPUT_IMAGE, dpi=300)
plt.show()

print(f"✅ Confusion matrix saved as: {OUTPUT_IMAGE}")
