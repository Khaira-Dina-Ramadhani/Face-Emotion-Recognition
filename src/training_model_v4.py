import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ==========================================
# 1. PENGATURAN DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset_v3" / "train"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (48, 48)
BATCH_SIZE = 32
EPOCHS = 50
SEED = 42

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# ==========================================
# 2. MEMUAT DATA TRAINING
# ==========================================

print("Memuat dataset V3...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=SEED
)

print("Urutan kelas:", train_ds.class_names)

# ==========================================
# 3. MENGHITUNG CLASS WEIGHT
# ==========================================

print("\nMenghitung Class Weight...")

jumlah_kelas = np.zeros(len(CLASS_NAMES), dtype=np.int64)

for _, labels in train_ds:
    jumlah_kelas += np.bincount(
        labels.numpy(),
        minlength=len(CLASS_NAMES)
    )

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=np.repeat(
        np.arange(len(CLASS_NAMES)),
        jumlah_kelas
    )
)

class_weight_dict = {
    i: float(weight)
    for i, weight in enumerate(class_weights)
}

print("\nJumlah gambar setiap kelas:")
for i, nama in enumerate(CLASS_NAMES):
    print(f"{nama}: {jumlah_kelas[i]} gambar")

print("\nBobot setiap kelas:")
for i, nama in enumerate(CLASS_NAMES):
    print(f"{nama}: {class_weight_dict[i]:.3f}")

# ==========================================
# 4. NORMALISASI DATA
# ==========================================

normalisasi = layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(
    lambda x, y: (normalisasi(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
)

val_ds = val_ds.map(
    lambda x, y: (normalisasi(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 5. MEMBUAT ARSITEKTUR CNN
# ==========================================

print("\nMembuat model CNN V4...")

model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(7, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 6. CALLBACKS
# ==========================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        filepath=str(MODEL_DIR / "model_emosi_v4.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]

# ==========================================
# 7. TRAINING MODEL V4
# ==========================================

print("\nMemulai training model V4...")
print("Metode: CNN + Class Weight")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

print("\nTraining V4 selesai!")
print("Model tersimpan di:", MODEL_DIR / "model_emosi_v4.keras")
