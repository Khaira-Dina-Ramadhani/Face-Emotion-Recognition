
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from pathlib import Path

# ==========================================
# 1. PERSIAPAN
# ==========================================

print("=" * 50)
print("TRAINING MODEL DETEKSI EMOSI V3")
print("=" * 50)

dataset_path = Path("dataset_v3/train")
model_path = Path("models/model_emosi_v3.keras")

kelas = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

if not dataset_path.exists():
    raise FileNotFoundError("Folder dataset_v3/train tidak ditemukan!")

model_path.parent.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("\nMemuat dataset...")

train_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=32,
    class_names=kelas
)

val_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=32,
    class_names=kelas
)

print("\nUrutan kelas:", train_data.class_names)

# Normalisasi gambar
normalisasi = layers.Rescaling(1.0 / 255)

train_data = train_data.map(
    lambda gambar, label: (normalisasi(gambar), label)
)

val_data = val_data.map(
    lambda gambar, label: (normalisasi(gambar), label)
)

# Optimasi pemuatan data
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)

# ==========================================
# 3. MEMBUAT ARSITEKTUR CNN
# ==========================================

print("\nMembuat arsitektur CNN...")

model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),

    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(7, activation="softmax")
])

model.summary()

# ==========================================
# 4. KOMPILASI MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================================
# 5. CALLBACK TRAINING
# ==========================================

callbacks = [
    ModelCheckpoint(
        filepath=str(model_path),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
]

# ==========================================
# 6. PROSES TRAINING
# ==========================================

print("\nMemulai training model V3...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=50,
    callbacks=callbacks
)

# ==========================================
# 7. MENYIMPAN MODEL
# ==========================================

model.save(model_path)

print("\n" + "=" * 50)
print("TRAINING MODEL V3 SELESAI!")
print("=" * 50)
print("Model tersimpan di:", model_path)

# Menampilkan akurasi terbaik
akurasi_terbaik = max(history.history["val_accuracy"])

print(f"Akurasi validasi terbaik: {akurasi_terbaik * 100:.2f}%")