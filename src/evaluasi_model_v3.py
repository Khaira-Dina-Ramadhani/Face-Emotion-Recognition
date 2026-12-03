
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PERSIAPAN
# ==========================================

print("=" * 50)
print("EVALUASI MODEL EMOSI V3")
print("=" * 50)

model_path = "models/model_emosi_v3.keras"
dataset_path = "dataset_v3/test"

kelas = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

Path("hasil").mkdir(exist_ok=True)

# ==========================================
# 2. MEMUAT MODEL
# ==========================================

print("\nMemuat model V3...")

model = tf.keras.models.load_model(model_path)

print("Model berhasil dimuat!")

# ==========================================
# 3. MEMUAT DATA TEST
# ==========================================

print("\nMemuat dataset test...")

test_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=32,
    shuffle=False,
    class_names=kelas
)

# Normalisasi gambar
test_data = test_data.map(
    lambda gambar, label: (gambar / 255.0, label)
)

# ==========================================
# 4. PREDIKSI MODEL
# ==========================================

print("\nMelakukan prediksi...")

hasil_prediksi = model.predict(test_data)

prediksi = np.argmax(hasil_prediksi, axis=1)

label_asli = np.concatenate([
    label.numpy() for gambar, label in test_data
])

# ==========================================
# 5. MENGHITUNG AKURASI
# ==========================================

akurasi = accuracy_score(label_asli, prediksi)

print("\nAKURASI MODEL V3")
print("=" * 40)
print(f"Akurasi: {akurasi * 100:.2f}%")

# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\nLAPORAN KLASIFIKASI")
print("=" * 60)

laporan = classification_report(
    label_asli,
    prediksi,
    target_names=kelas,
    digits=4,
    zero_division=0
)

print(laporan)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    label_asli,
    prediksi
)

print("\nCONFUSION MATRIX")
print("=" * 60)
print(cm)

# Simpan confusion matrix
np.save("hasil/confusion_matrix_v3.npy", cm)

# Simpan laporan evaluasi
with open(
    "hasil/laporan_evaluasi_v3.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("HASIL EVALUASI MODEL V3\n")
    file.write("=" * 50 + "\n")
    file.write(f"Akurasi: {akurasi * 100:.2f}%\n\n")
    file.write(laporan)
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

print("\nEvaluasi V3 selesai!")
print("Laporan tersimpan di hasil/laporan_evaluasi_v3.txt")
print("Confusion matrix tersimpan di hasil/confusion_matrix_v3.npy")
