import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix

# =============================
# PATHS
# =============================
DATASET_DIR = "Food_Freshness_Dataset"
OUTPUT_DIR = "confusion_matrices"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# IMAGE SETTINGS
# =============================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# =============================
# DATA GENERATOR
# =============================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

test_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

class_names = list(test_gen.class_indices.keys())

# =============================
# MODEL FILES
# =============================
models = {
    "Custom_CNN": "freshness_multiclass.keras",
    "MobileNetV2": "mobilenet_food_freshness.keras",
    "EfficientNet": "efficientnet_multiclass.h5",
    "VGG16": "vgg16_multiclass.keras",
    "ResNet50": "resnet50_multiclass.keras"
}

# =============================
# PLOT FUNCTION
# =============================
def save_confusion_matrix(cm, model_name):
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=90)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"✅ Saved: {save_path}")

# =============================
# RUN ALL MODELS
# =============================
for model_name, model_path in models.items():
    print(f"\n🔍 Processing {model_name}")

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        continue

    model = load_model(model_path)

    predictions = model.predict(test_gen)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    cm = confusion_matrix(y_true, y_pred)
    save_confusion_matrix(cm, model_name)

print("\n🎉 ALL CONFUSION MATRICES GENERATED AND SAVED!")
