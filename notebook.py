"""
Klasifikasi gambar sampah daur ulang.
CNN Sequential dan MobileNetV2, disimpan sebagai SavedModel, TFLite, dan TFJS.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from dataset_prep import (
    CLASS_MAP,
    CLASS_NAMES,
    audit_resolutions,
    download_dataset,
    prepare_all,
    remap_to_six_classes,
    stratified_split,
)

# ---------------------------------------------------------------------------
# Konfigurasi global
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = len(CLASS_NAMES)
TARGET_ACCURACY = 0.95
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def split_dirs_from_stats(stats: Dict[str, Any]) -> Dict[str, Path]:
    """Derive train/val/test directory paths from prepare_all summary."""
    splits_root = Path(stats["splits_dir"])
    return {
        "train": splits_root / "train",
        "val": splits_root / "val",
        "test": splits_root / "test",
    }


def collect_labeled_samples(
    split_dir: Path,
    max_samples: Optional[int] = None,
) -> List[Tuple[str, int]]:
    """Collect (path, class_index) pairs from a split directory tree."""
    samples: List[Tuple[str, int]] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((str(path), class_idx))
    if max_samples is not None:
        return samples[:max_samples]
    return samples


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def check_gpu() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU tersedia:", gpus)
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass


def build_augmentation_layers() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )


def build_datasets(
    split_dirs: Dict[str, Path],
    batch_size: int = BATCH_SIZE,
    cache_train: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, tf.keras.Sequential]:
    """Bangun tf.data train/val/test dari folder split. Augmentasi hanya pada train."""
    augment = build_augmentation_layers()

    def _normalize(x: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        x = tf.cast(x, tf.float32) / 255.0
        y = tf.one_hot(y, NUM_CLASSES)
        return x, y

    def _make_split(directory: Path, training: bool, shuffle: bool) -> tf.data.Dataset:
        ds = tf.keras.utils.image_dataset_from_directory(
            str(directory),
            labels="inferred",
            label_mode="int",
            class_names=CLASS_NAMES,
            color_mode="rgb",
            batch_size=batch_size,
            image_size=IMG_SIZE,
            shuffle=shuffle,
            seed=SEED,
            interpolation="bilinear",
        )
        ds = ds.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.map(
                lambda x, y: (augment(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        if cache_train and training:
            ds = ds.cache()
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = _make_split(split_dirs["train"], training=True, shuffle=True)
    val_ds = _make_split(split_dirs["val"], training=False, shuffle=False)
    test_ds = _make_split(split_dirs["test"], training=False, shuffle=False)
    return train_ds, val_ds, test_ds, augment


def compute_class_weights(split_counts: Dict[str, Dict[str, int]]) -> Dict[int, float]:
    labels: List[int] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        count = split_counts.get("train", {}).get(class_name, 0)
        labels.extend([class_idx] * count)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=labels,
    )
    return {i: float(w) for i, w in enumerate(weights)}


def build_cnn(
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Sequential:
    """Model A: CNN Sequential dari nol (Conv2D + MaxPooling2D)."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_from_scratch",
    )
    return model


def build_mobilenet(
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    trainable_base: bool = False,
    fine_tune_at: Optional[int] = None,
) -> tf.keras.Sequential:
    """Model B: MobileNetV2 transfer + Conv2D + MaxPooling2D eksplisit."""
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base.trainable = trainable_base
    if fine_tune_at is not None:
        base.trainable = True
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False

    model = tf.keras.Sequential(
        [
            base,
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="mobilenet_transfer",
    )
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class StopAtAccuracyCallback(tf.keras.callbacks.Callback):
    """Hentikan training jika train accuracy DAN val accuracy >= target."""

    def __init__(self, target: float = TARGET_ACCURACY):
        super().__init__()
        self.target = target

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        train_acc = logs.get("accuracy", 0.0)
        val_acc = logs.get("val_accuracy", 0.0)
        if train_acc >= self.target and val_acc >= self.target:
            print(
                f"\n[StopAtAccuracy] Target tercapai — "
                f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}"
            )
            self.model.stop_training = True


def make_callbacks(checkpoint_path: Path) -> List[tf.keras.callbacks.Callback]:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        StopAtAccuracyCallback(target=TARGET_ACCURACY),
    ]


def evaluate_model(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    loss, acc = model.evaluate(dataset, verbose=0)
    y_true: List[int] = []
    y_pred: List[int] = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
    return float(loss), float(acc), np.array(y_true), np.array(y_pred)


def merge_histories(*histories: tf.keras.callbacks.History) -> Dict[str, List[float]]:
    """Gabungkan metrik dari beberapa fase training (mis. MobileNet phase1 + fine-tune)."""
    merged: Dict[str, List[float]] = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_history(
    history: Union[tf.keras.callbacks.History, Dict[str, List[float]]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    hist = history.history if hasattr(history, "history") else history
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist.get("accuracy", []), label="Train Accuracy")
    ax.plot(hist.get("val_accuracy", []), label="Val Accuracy")
    ax.set_title("Akurasi Train vs Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_plot.png", dpi=120)
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist.get("loss", []), label="Train Loss")
    ax.plot(hist.get("val_loss", []), label="Val Loss")
    ax.set_title("Loss Train vs Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_plot.png", dpi=120)
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix — Test Set")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=120)
    plt.show()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


def train_and_select(
    split_dirs: Dict[str, Path],
    split_counts: Dict[str, Dict[str, int]],
    epochs: int = 25,
    output_dir: Optional[Path] = None,
) -> Tuple[tf.keras.Model, str, Dict[str, Any]]:
    """
    Latih Model A; jika test acc < 0.95, latih Model B (fine-tune).
    Mengembalikan model terpilih, nama model, dan metrik evaluasi.
    """
    output_dir = output_dir or SCRIPT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, _ = build_datasets(split_dirs, cache_train=False)
    class_weight = compute_class_weights(split_counts)

    # --- Model A: CNN from scratch ---
    print("\n=== Melatih Model A: CNN Sequential ===")
    model_a = build_cnn()
    compile_model(model_a)
    model_a.summary()

    history_a = model_a.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=make_callbacks(output_dir / "checkpoints" / "cnn_best.keras"),
        verbose=1,
    )

    _, train_acc_a, _, _ = evaluate_model(model_a, train_ds)
    _, test_acc_a, y_true, y_pred_a = evaluate_model(model_a, test_ds)
    print(f"\nModel A — Train Accuracy: {train_acc_a:.4f}")
    print(f"Model A — Test Accuracy:  {test_acc_a:.4f}")

    if test_acc_a >= TARGET_ACCURACY and train_acc_a >= TARGET_ACCURACY:
        print("\nCNN sudah cukup. Pakai model ini.")
        plot_history(history_a, output_dir)
        plot_confusion_matrix(y_true, y_pred_a, output_dir)
        return model_a, "cnn", {
            "train_acc": train_acc_a,
            "test_acc": test_acc_a,
            "history": history_a,
            "y_true": y_true,
            "y_pred": y_pred_a,
        }

    # --- Model B: MobileNetV2 transfer + fine-tune ---
    print("\nCNN masih kurang. Lanjut MobileNetV2 ...")
    model_b = build_mobilenet(trainable_base=False)
    compile_model(model_b, learning_rate=1e-3)
    model_b.summary()

    history_b1 = model_b.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(10, epochs // 2),
        class_weight=class_weight,
        callbacks=make_callbacks(output_dir / "checkpoints" / "mobilenet_phase1.keras"),
        verbose=1,
    )

    # Fine-tune: unfreeze layer terakhir base MobileNetV2 (pertahankan bobot fase 1)
    fine_tune_at = len(model_b.layers[0].layers) - 30
    model_b.layers[0].trainable = True
    for layer in model_b.layers[0].layers[:fine_tune_at]:
        layer.trainable = False
    compile_model(model_b, learning_rate=1e-5)
    print(f"\nFine-tuning dari layer index {fine_tune_at} ...")

    history_b2 = model_b.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=make_callbacks(output_dir / "checkpoints" / "mobilenet_best.keras"),
        verbose=1,
        initial_epoch=len(history_b1.history.get("loss", [])),
    )

    _, train_acc_b, _, _ = evaluate_model(model_b, train_ds)
    _, test_acc_b, y_true, y_pred_b = evaluate_model(model_b, test_ds)
    print(f"\nModel B — Train Accuracy: {train_acc_b:.4f}")
    print(f"Model B — Test Accuracy:  {test_acc_b:.4f}")

    combined_history = merge_histories(history_b1, history_b2)
    plot_history(combined_history, output_dir)
    plot_confusion_matrix(y_true, y_pred_b, output_dir)

    return model_b, "mobilenet", {
        "train_acc": train_acc_b,
        "test_acc": test_acc_b,
        "history": combined_history,
        "y_true": y_true,
        "y_pred": y_pred_b,
    }


def export_models(model: tf.keras.Model, export_dir: Optional[Path] = None) -> None:
    """Export SavedModel, TFLite, label.txt, dan TFJS (Keras 2 dan Keras 3)."""
    import shutil
    import subprocess
    import sys

    export_dir = export_dir or SCRIPT_DIR
    saved_model_dir = export_dir / "saved_model"
    tflite_dir = export_dir / "tflite"
    tfjs_dir = export_dir / "tfjs_model"

    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    tflite_dir.mkdir(parents=True, exist_ok=True)
    if tfjs_dir.exists():
        shutil.rmtree(tfjs_dir)
    tfjs_dir.mkdir(parents=True)

    print(f"Menyimpan SavedModel ke {saved_model_dir} ...")
    if hasattr(model, "export"):
        model.export(str(saved_model_dir))
    else:
        tf.saved_model.save(model, str(saved_model_dir))

    print("Mengonversi ke TFLite ...")
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        tflite_bytes = converter.convert()
    except Exception as exc:
        print("from_saved_model gagal, coba from_keras_model:", exc)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_bytes = converter.convert()
    tflite_path = tflite_dir / "model.tflite"
    tflite_path.write_bytes(tflite_bytes)

    label_path = tflite_dir / "label.txt"
    label_path.write_text("\n".join(CLASS_NAMES), encoding="utf-8")
    print(f"TFLite: {tflite_path}")
    print(f"Label:  {label_path}")

    print("Mengonversi ke TensorFlow.js ...")
    # Jangan import tensorflowjs di proses yang sudah load TF 2.20.
    # pip install penuh menarik tensorflow-decision-forests dan merusak binary TF.
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "tensorflowjs", "--no-deps"]
    )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "packaging", "six"]
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "tensorflowjs.converters.converter",
            "--input_format=tf_saved_model",
            "--output_format=tfjs_graph_model",
            str(saved_model_dir),
            str(tfjs_dir),
        ]
    )
    print(f"TFJS model disimpan di {tfjs_dir}")


def _load_image_for_tflite(path: str) -> np.ndarray:
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()[np.newaxis, ...]


def run_tflite_inference(
    test_dir: Union[str, Path],
    tflite_path: Optional[Path] = None,
    num_samples: int = 8,
) -> None:
    """Jalankan inferensi TF-Lite pada beberapa gambar test."""
    tflite_path = tflite_path or (SCRIPT_DIR / "tflite" / "model.tflite")
    if not tflite_path.exists():
        print(f"TFLite model tidak ditemukan: {tflite_path}")
        return

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    samples = collect_labeled_samples(Path(test_dir), max_samples=num_samples)
    print(f"\n=== Inferensi TF-Lite ({len(samples)} gambar) ===")
    for path, true_label in samples:
        batch = _load_image_for_tflite(path).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], batch)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0]
        pred_idx = int(np.argmax(output))
        confidence = float(output[pred_idx])
        true_name = CLASS_NAMES[true_label]
        pred_name = CLASS_NAMES[pred_idx]
        mark = "✓" if pred_idx == true_label else "✗"
        print(
            f"{mark} {Path(path).name}: aktual={true_name}, "
            f"prediksi={pred_name}, confidence={confidence:.4f}"
        )


def show_class_counts(split_counts: Dict[str, Dict[str, int]]) -> None:
    for split_name in ("train", "val", "test"):
        counts = split_counts.get(split_name, {})
        print(f"\n{split_name.upper()} — jumlah per kelas:")
        for name in CLASS_NAMES:
            print(f"  {name}: {counts.get(name, 0)}")
        total = sum(counts.get(name, 0) for name in CLASS_NAMES)
        print(f"  Total: {total}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Klasifikasi gambar sampah daur ulang")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Direktori dataset (default: data/ di folder script)",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Jumlah epoch (default: 25)")
    args = parser.parse_args()

    set_seed()
    check_gpu()

    data_dir = Path(args.data_dir) if args.data_dir else SCRIPT_DIR / "data"
    print(f"Menyiapkan data dari {data_dir} ...")
    stats = prepare_all(str(data_dir))
    split_dirs = split_dirs_from_stats(stats)
    show_class_counts(stats["split_counts"])

    print("\nAudit resolusi gambar (six_class) ...")
    audit_resolutions(stats["six_class_dir"])

    model, model_name, metrics = train_and_select(
        split_dirs,
        stats["split_counts"],
        epochs=args.epochs,
    )
    print(f"\nModel terpilih: {model_name}")
    print(f"Train Accuracy: {metrics['train_acc']:.4f}")
    print(f"Test Accuracy:  {metrics['test_acc']:.4f}")

    export_models(model)
    run_tflite_inference(split_dirs["test"], num_samples=8)


if __name__ == "__main__":
    main()
