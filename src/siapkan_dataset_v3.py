
import shutil
from pathlib import Path

dataset_lama = Path("dataset")
dataset_ck = Path("dataset_tambahan/CK48/CK+48")
dataset_baru = Path("dataset_v3")

kelas_model = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

kelas_ck = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sadness": "sad",
    "surprise": "surprise"
}

ekstensi = {".jpg", ".jpeg", ".png"}

# Periksa folder sumber
if not dataset_lama.exists() or not dataset_ck.exists():
    raise FileNotFoundError("Folder dataset lama atau CK+ tidak ditemukan!")

# Buat folder tujuan
for bagian in ["train", "test"]:
    for kelas in kelas_model:
        (dataset_baru / bagian / kelas).mkdir(
            parents=True,
            exist_ok=True
        )

# Salin FER2013 dengan melewati file yang sudah ada
for bagian in ["train", "test"]:
    for kelas in kelas_model:
        sumber = dataset_lama / bagian / kelas
        tujuan = dataset_baru / bagian / kelas

        for file in sumber.iterdir():
            if file.is_file() and file.suffix.lower() in ekstensi:
                file_tujuan = tujuan / file.name

                if not file_tujuan.exists():
                    shutil.copy2(file, file_tujuan)

# Tambahkan CK+ ke data train saja
for kelas_asal, kelas_tujuan in kelas_ck.items():
    sumber = dataset_ck / kelas_asal
    tujuan = dataset_baru / "train" / kelas_tujuan

    for file in sumber.iterdir():
        if file.is_file() and file.suffix.lower() in ekstensi:
            nama_baru = f"ckplus_{file.name}"
            file_tujuan = tujuan / nama_baru

            if not file_tujuan.exists():
                shutil.copy2(file, file_tujuan)

# Tampilkan hasil
print("\nPERSIAPAN DATASET V3 SELESAI")
print("=" * 40)

for bagian in ["train", "test"]:
    print(f"\nDATA {bagian.upper()}")
    total = 0

    for kelas in kelas_model:
        folder = dataset_baru / bagian / kelas
        jumlah = sum(
            1 for file in folder.iterdir()
            if file.is_file() and file.suffix.lower() in ekstensi
        )

        total += jumlah
        print(f"{kelas:10s}: {jumlah} gambar")

    print(f"Total: {total} gambar")

print("\nDataset lama tetap aman.")
