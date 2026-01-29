import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix

# ===============================
# PATH SETTINGS
# ===============================
DATASET_DIR = "Food_Freshness_Dataset"   # main dataset folder
MODEL_PATH = "resnet50_multiclass.keras" # trained ResNet50 model
OUTPUT_DIR = "confusion_matrices"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# IMAGE PARAMETERS
# ===============================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ===============================
# LOAD TEST DATA (20%)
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
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix – ResNet50", fontsize=16)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

save_path = os.path.join(OUTPUT_DIR, "ResNet50_Confusion_Matrix.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"✅ Confusion matrix saved at: {save_path}")
