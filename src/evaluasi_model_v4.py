import numpy as np
import cv2
from pathlib import Path

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ==========================================
# 1. PENGATURAN DATASET DAN MODEL
# ==========================================

MODEL_PATH = "models/model_emosi_v4.keras"
TEST_PATH = Path("dataset/test")

kategori = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

print("Memuat model CNN V4...")

model = load_model(MODEL_PATH)

print("Model berhasil dimuat!")


# ==========================================
# 2. MEMBACA DATA TEST
# ==========================================

data_gambar = []
label_asli = []

print("\nMembaca dataset test...")

for indeks, nama_kelas in enumerate(kategori):

    folder = TEST_PATH / nama_kelas

    for file in folder.iterdir():

        gambar = cv2.imread(str(file))

        if gambar is None:
            continue

        gambar_gray = cv2.cvtColor(
            gambar,
            cv2.COLOR_BGR2GRAY
        )

        gambar_resize = cv2.resize(
            gambar_gray,
            (48, 48)
        )

        gambar_normalisasi = (
            gambar_resize.astype("float32") / 255.0
        )

        data_gambar.append(
            gambar_normalisasi
        )

        label_asli.append(indeks)

    print(f"{nama_kelas}: selesai dibaca")


# ==========================================
# 3. MENGUBAH DATA MENJADI ARRAY
# ==========================================

X_test = np.array(data_gambar)

X_test = np.expand_dims(
    X_test,
    axis=-1
)

y_test = np.array(label_asli)

print("\nJumlah data test:", len(X_test))
print("Ukuran input:", X_test.shape)


# ==========================================
# 4. MELAKUKAN PREDIKSI
# ==========================================

print("\nSedang melakukan prediksi...")

prediksi = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(
    prediksi,
    axis=1
)


# ==========================================
# 5. MENGHITUNG AKURASI
# ==========================================

akurasi = accuracy_score(
    y_test,
    y_pred
)

print("\n================================")
print(" HASIL EVALUASI MODEL CNN V4")
print("================================")

print(f"Akurasi: {akurasi * 100:.2f}%")


# ==========================================
# 6. LAPORAN KLASIFIKASI
# ==========================================

print("\nLAPORAN KLASIFIKASI")

print(
    classification_report(
        y_test,
        y_pred,
        labels=range(len(kategori)),
        target_names=kategori,
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

matriks = confusion_matrix(
    y_test,
    y_pred,
    labels=range(len(kategori))
)

print("\nCONFUSION MATRIX")
print(matriks)


# ==========================================
# 8. MENYIMPAN HASIL EVALUASI
# ==========================================

np.save(
    "hasil/confusion_matrix_v4.npy",
    matriks
)

print("\nEvaluasi selesai!")
print("Confusion matrix V4 disimpan di folder hasil.")
