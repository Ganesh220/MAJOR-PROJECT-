# ======================================================
# IMPORTS
# ======================================================
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import seaborn as sns
import collections
from matplotlib import cm

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# ======================================================
# PERFORMANCE BOOST SETTINGS (VERY IMPORTANT)
# ======================================================
tf.config.optimizer.set_jit(True)  # XLA speedup
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)

# ======================================================
# CONFIGURATION
# ======================================================
TRAIN_MODEL = False

BASE_DIR = r"C:\Users\ganes\OneDrive\Desktop\plant_disease_detection\plant_leaf_disease_detection\plantvillage_dataset\color"

IMG_SIZE = 128        # 🔥 reduced from 160 → MUCH faster
BATCH_SIZE = 32       # 🔥 doubled batch size
EPOCHS_WARMUP = 8
EPOCHS_FINETUNE = 20

MODEL_NAME = "tomato_resnet50"

# ======================================================
# DATA GENERATORS (LIGHT AUGMENTATION = FASTER)
# ======================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    BASE_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    BASE_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ======================================================
# CLASS INFO
# ======================================================
NUM_CLASSES = train_gen.num_classes
CLASS_NAMES = list(train_gen.class_indices.keys())

print("\n📊 Class Distribution:")
print(collections.Counter(train_gen.classes))

with open("class_names.pkl", "wb") as f:
    pickle.dump(CLASS_NAMES, f)

print("✅ class_names.pkl saved")
print("Number of classes:", NUM_CLASSES)

# ======================================================
# CLASS WEIGHTS (CRITICAL FOR IMBALANCE)
# ======================================================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))

# ======================================================
# MODEL — RESNET50 (FASTER + STABLE)
# ======================================================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"]
)

model.summary()

# ======================================================
# CALLBACKS (AUTO OPTIMIZATION)
# ======================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

# ======================================================
# TRAINING
# ======================================================
if TRAIN_MODEL:
    print("\n🔹 Phase 1: Warm-up")
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_WARMUP,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr]
    )

    print("\n🔹 Phase 2: Fine-tuning")
    for layer in base_model.layers[-40:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"]
    )

    h2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINETUNE,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr]
    )

# ======================================================
# SAVE MODEL
# ======================================================
model.save(f"{MODEL_NAME}.h5")
model.save_weights(f"{MODEL_NAME}_weights.h5")
print("✅ Model saved")

# ======================================================
# SAVE HISTORY
# ======================================================

history = {}

if TRAIN_MODEL:
    if "h2" in locals():   # warm-up + fine-tuning
        history["accuracy"] = h1.history["accuracy"] + h2.history["accuracy"]
        history["val_accuracy"] = h1.history["val_accuracy"] + h2.history["val_accuracy"]
        history["loss"] = h1.history["loss"] + h2.history["loss"]
        history["val_loss"] = h1.history["val_loss"] + h2.history["val_loss"]
    else:                  # only one phase
        history["accuracy"] = h1.history["accuracy"]
        history["val_accuracy"] = h1.history["val_accuracy"]
        history["loss"] = h1.history["loss"]
        history["val_loss"] = h1.history["val_loss"]

    pd.DataFrame(history).to_csv("training_history.csv", index=False)
    with open("training_history.pkl", "wb") as f:
        pickle.dump(history, f)



# ======================================================
# TRAINING CURVES 
# ======================================================
if TRAIN_MODEL and "accuracy" in history:

    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history["accuracy"], lw=2.5, color="#2ca02c", label="Train")
    plt.plot(history["val_accuracy"], lw=2.5, color="#ff7f0e", label="Validation")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history["loss"], lw=2.5, color="#1f77b4", label="Train")
    plt.plot(history["val_loss"], lw=2.5, color="#d62728", label="Validation")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=300)
    plt.close()

    print("✅ training_curves.png saved")
else:
    print("ℹ️ Training curves skipped (no training history)")


# ======================================================
# CONFUSION MATRIX (NORMALIZED)
# ======================================================
val_gen.reset()
y_prob = model.predict(val_gen)
y_pred = np.argmax(y_prob, axis=1)
y_true = val_gen.classes

# Confusion matrix
conf_mat = confusion_matrix(y_true, y_pred)

# Normalize row-wise (per class)
conf_mat_norm = conf_mat.astype("float") / conf_mat.sum(axis=1, keepdims=True)

# Save CSV (percentage)
cm_df = pd.DataFrame(
    conf_mat_norm * 100,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)
cm_df.to_csv("confusion_matrix_normalized.csv")

# Plot
plt.figure(figsize=(12, 10))
sns.heatmap(
    conf_mat_norm,
    annot=True,
    fmt=".1%",
    cmap="YlGnBu",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    cbar_kws={"label": "Percentage"}
)

plt.title("Normalized Confusion Matrix (Tomato Diseases)", fontsize=14)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix_normalized.png", dpi=300)
plt.close()

print("✅ Normalized confusion matrix saved")

# ======================================================
# ROC CURVE (MACRO + PER-CLASS)
# ======================================================
y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))

fpr, tpr, roc_auc = {}, {}, {}

for i in range(NUM_CLASSES):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Macro-average ROC
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(NUM_CLASSES)]))
mean_tpr = np.zeros_like(all_fpr)

for i in range(NUM_CLASSES):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

mean_tpr /= NUM_CLASSES
macro_auc = auc(all_fpr, mean_tpr)

# ===============================
# Plot
# ===============================
plt.figure(figsize=(9, 7))

# 🔥 Correct colormap usage
colors = cm.tab20(np.linspace(0, 1, NUM_CLASSES))

# Per-class ROC curves
for i, color in zip(range(NUM_CLASSES), colors):
    plt.plot(
        fpr[i],
        tpr[i],
        color=color,
        lw=1.5,
        alpha=0.6,
        label=f"{CLASS_NAMES[i]} (AUC={roc_auc[i]:.2f})"
    )

# Macro ROC (bold)
plt.plot(
    all_fpr,
    mean_tpr,
    color="black",
    lw=3,
    label=f"Macro Average (AUC={macro_auc:.3f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Macro + Per-Class)")
plt.legend(fontsize=7, loc="lower right")
plt.grid(True)

plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.close()

print("✅ ROC curve saved")



print("\n✅ TRAINING COMPLETE (FAST + STABLE)")
