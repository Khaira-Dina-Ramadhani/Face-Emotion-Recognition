import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. PENGATURAN
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset_v3", "train")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_emosi_v5.keras")

IMG_SIZE = (48, 48)
BATCH_SIZE = 32

print("Memuat model V5...")

model = load_model(MODEL_PATH)

print("Model berhasil dimuat!")

# ==========================================
# 2. MEMUAT DATA VALIDATION
# ==========================================

print("\nMemuat ulang data validation V5...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = val_ds.class_names

print("\nUrutan kelas:", class_names)

# ==========================================
# 3. MENGAMBIL LABEL ASLI
# ==========================================

y_true = np.concatenate([
    labels.numpy() for _, labels in val_ds
])

# ==========================================
# 4. PREDIKSI MODEL
# ==========================================

print("\nMelakukan prediksi validation...")

prediksi = model.predict(val_ds, verbose=1)

y_pred = np.argmax(prediksi, axis=1)

# ==========================================
# 5. HASIL EVALUASI
# ==========================================

akurasi = accuracy_score(y_true, y_pred)

laporan = classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
)

matriks = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

print("\n================================")
print(" HASIL EVALUASI VALIDATION V5")
print("================================")

print(f"Jumlah gambar: {len(y_true)}")
print(f"Akurasi validation: {akurasi * 100:.2f}%")

print("\nLAPORAN KLASIFIKASI")
print(laporan)

print("\nCONFUSION MATRIX")
print(matriks)

# ==========================================
# 6. MENYIMPAN HASIL
# ==========================================

HASIL_DIR = os.path.join(BASE_DIR, "hasil")
os.makedirs(HASIL_DIR, exist_ok=True)

np.save(
    os.path.join(HASIL_DIR, "confusion_matrix_validation_v5.npy"),
    matriks
)

with open(
    os.path.join(HASIL_DIR, "laporan_validation_v5.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write("HASIL EVALUASI VALIDATION V5\n\n")
    file.write(f"Akurasi: {akurasi * 100:.2f}%\n\n")
    file.write("LAPORAN KLASIFIKASI\n")
    file.write(laporan)
    file.write("\nCONFUSION MATRIX\n")
    file.write(str(matriks))

print("\nEvaluasi validation selesai!")
print("Hasil tersimpan di folder hasil.")
