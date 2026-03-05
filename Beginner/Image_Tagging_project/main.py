"""
Image Tagging with TensorFlow - Task 1
=======================================
A practical CNN-based image classification system that categorizes images
into classes like cat, dog, car, etc. using TensorFlow's Keras API.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CONFIG = {
    "img_size": (128, 128),       # Input image dimensions
    "batch_size": 32,              # Training batch size
    "epochs": 30,                  # Max training epochs
    "learning_rate": 1e-3,         # Initial learning rate
    "val_split": 0.2,              # Validation split ratio
    "num_classes": 10,             # Number of output classes
    "dataset": "cifar10",          # Use built-in CIFAR-10 for demo
    "model_save_path": "image_tagger_model.keras",
    "results_dir": "results",
}

# CIFAR-10 class labels (elementary image categories)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ─────────────────────────────────────────────
# 1. DATA PREPARATION
# ─────────────────────────────────────────────
def load_and_prepare_data():
    """Load CIFAR-10 dataset and normalize pixel values."""
    print("\n[1/5] Loading and preparing dataset...")

    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # Normalize pixel values to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    # Convert labels to one-hot encoding
    y_train = keras.utils.to_categorical(y_train, CONFIG["num_classes"])
    y_test  = keras.utils.to_categorical(y_test,  CONFIG["num_classes"])

    print(f"  Train samples : {x_train.shape[0]:,}")
    print(f"  Test  samples : {x_test.shape[0]:,}")
    print(f"  Image shape   : {x_train.shape[1:]}")
    print(f"  Classes       : {CLASS_NAMES}")
    return x_train, y_train, x_test, y_test


# ─────────────────────────────────────────────
# 2. DATA AUGMENTATION
# ─────────────────────────────────────────────
def build_augmentation_pipeline():
    """Create an ImageDataGenerator with rotation, flipping, zoom, etc."""
    print("\n[2/5] Building data augmentation pipeline...")

    datagen = ImageDataGenerator(
        rotation_range=15,          # Random rotation ±15°
        width_shift_range=0.1,      # Horizontal shift
        height_shift_range=0.1,     # Vertical shift
        horizontal_flip=True,       # Random left-right flip
        zoom_range=0.1,             # Random zoom in/out
        shear_range=0.1,            # Shear transformation
        fill_mode="nearest",        # Fill strategy for empty pixels
        validation_split=CONFIG["val_split"],
    )

    print("  Augmentations : rotation, shift, flip, zoom, shear")
    return datagen


# ─────────────────────────────────────────────
# 3. MODEL ARCHITECTURE (CNN)
# ─────────────────────────────────────────────
def build_cnn_model(input_shape, num_classes):
    """
    Design a CNN model for image classification.
    Architecture: 3 × Conv blocks → GlobalAvgPool → Dense head
    """
    print("\n[3/5] Building CNN model architecture...")

    inputs = keras.Input(shape=input_shape, name="input_image")

    # ── Block 1 ──────────────────────────────
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1_1")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 2 ──────────────────────────────
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 3 ──────────────────────────────
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv3_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv3_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, name="pool3")(x)
    x = layers.Dropout(0.40)(x)

    # ── Classification Head ───────────────────
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.50)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="ImageTagger_CNN")
    model.summary()
    return model


# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
def train_model(model, x_train, y_train, datagen):
    """Compile and train the model using Keras API with callbacks."""
    print("\n[4/5] Training model...")

    # ── Compile ───────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ── Callbacks ─────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy", patience=7,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-6, verbose=1
        ),
        ModelCheckpoint(
            CONFIG["model_save_path"], monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
    ]

    # ── Split train/validation ─────────────────
    n_val = int(len(x_train) * CONFIG["val_split"])
    x_val, y_val     = x_train[:n_val],  y_train[:n_val]
    x_tr,  y_tr      = x_train[n_val:],  y_train[n_val:]

    # ── Fit with augmented data ────────────────
    train_gen = datagen.flow(x_tr, y_tr, batch_size=CONFIG["batch_size"])

    history = model.fit(
        train_gen,
        epochs=CONFIG["epochs"],
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ─────────────────────────────────────────────
# 5. MODEL EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, x_test, y_test):
    """Assess model accuracy, precision, recall, and F1-score."""
    print("\n[5/5] Evaluating model...")

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {accuracy * 100:.2f}%")

    # Detailed per-class metrics
    y_pred  = np.argmax(model.predict(x_test, verbose=0), axis=1)
    y_true  = np.argmax(y_test, axis=1)

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    return y_true, y_pred, accuracy


# ─────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────
def plot_training_history(history, save_dir):
    """Plot accuracy and loss curves."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=16, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Accuracy",  color="#7C3AED")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",    color="#F59E0B")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", color="#7C3AED")
    axes[1].plot(history.history["val_loss"], label="Val Loss",   color="#F59E0B")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"), dpi=150)
    plt.close()
    print(f"  Saved: {save_dir}/training_history.png")


def plot_confusion_matrix(y_true, y_pred, save_dir):
    """Plot normalized confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Purples",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        ax=ax, linewidths=0.5
    )
    ax.set_title("Normalized Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"  Saved: {save_dir}/confusion_matrix.png")


def plot_sample_predictions(model, x_test, y_test, save_dir, n=16):
    """Visualize sample predictions with confidence scores."""
    indices  = np.random.choice(len(x_test), n, replace=False)
    images   = x_test[indices]
    true_lbl = np.argmax(y_test[indices], axis=1)
    preds    = model.predict(images, verbose=0)
    pred_lbl = np.argmax(preds, axis=1)
    confs    = np.max(preds, axis=1)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle("Sample Predictions", fontsize=16, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        color  = "green" if pred_lbl[i] == true_lbl[i] else "red"
        title  = f"Pred: {CLASS_NAMES[pred_lbl[i]]} ({confs[i]*100:.1f}%)\nTrue: {CLASS_NAMES[true_lbl[i]]}"
        ax.set_title(title, color=color, fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "sample_predictions.png"), dpi=150)
    plt.close()
    print(f"  Saved: {save_dir}/sample_predictions.png")


# ─────────────────────────────────────────────
# DEPLOYMENT / INFERENCE HELPER
# ─────────────────────────────────────────────
def tag_image(model, image_array):
    """
    Deployment helper: tag a single image.
    Args:
        model       : Trained Keras model
        image_array : NumPy array of shape (H, W, 3), pixel values [0, 1]
    Returns:
        dict with top-3 tags and their confidence scores
    """
    img = tf.image.resize(image_array, CONFIG["img_size"])
    img = tf.expand_dims(img, 0)          # Add batch dimension
    probs = model.predict(img, verbose=0)[0]

    top3_idx   = np.argsort(probs)[::-1][:3]
    top3_tags  = [
        {"tag": CLASS_NAMES[i], "confidence": float(probs[i])}
        for i in top3_idx
    ]
    return {"tags": top3_tags, "primary_tag": CLASS_NAMES[top3_idx[0]]}


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("   IMAGE TAGGING WITH TENSORFLOW  –  Task 1")
    print("=" * 55)

    # Step 1 – Data preparation
    x_train, y_train, x_test, y_test = load_and_prepare_data()

    # Step 2 – Data augmentation
    datagen = build_augmentation_pipeline()

    # Step 3 – Model architecture
    input_shape = x_train.shape[1:]   # (32, 32, 3) for CIFAR-10
    model = build_cnn_model(input_shape, CONFIG["num_classes"])

    # Step 4 – Model training (Hyperparameter tuning via callbacks)
    history = train_model(model, x_train, y_train, datagen)

    # Step 5 – Model evaluation
    y_true, y_pred, accuracy = evaluate_model(model, x_test, y_test)

    # Visualizations
    print("\n[Plots] Generating result visualizations...")
    save_dir = CONFIG["results_dir"]
    plot_training_history(history, save_dir)
    plot_confusion_matrix(y_true, y_pred, save_dir)
    plot_sample_predictions(model, x_test, y_test, save_dir)

    # Demo: tag a random test image
    print("\n[Demo] Tagging a random test image...")
    result = tag_image(model, x_test[42])
    print(f"  Primary tag : {result['primary_tag']}")
    for t in result["tags"]:
        print(f"  {t['tag']:<12} {t['confidence']*100:5.1f}%")

    print(f"\n✅ Pipeline complete! Model saved to: {CONFIG['model_save_path']}")
    print(f"   Test Accuracy: {accuracy*100:.2f}%")
    print(f"   Results saved in: {save_dir}/")


if __name__ == "__main__":
    main()