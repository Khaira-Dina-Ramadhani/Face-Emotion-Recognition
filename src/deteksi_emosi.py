import cv2
import numpy as np
import mediapipe as mp

from tensorflow.keras.models import load_model
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. MEMUAT MODEL
# ==========================================

print("Memuat model CNN...")

model = load_model("models/model_emosi_v4.keras")

print("Model CNN berhasil dimuat!")


print("Memuat model MediaPipe...")

base_options = python.BaseOptions(
    model_asset_path="models/blaze_face_short_range.tflite"
)

options = vision.FaceDetectorOptions(
    base_options=base_options
)

detector = vision.FaceDetector.create_from_options(options)

print("Model MediaPipe berhasil dimuat!")


# ==========================================
# 2. DAFTAR KATEGORI EMOSI
# ==========================================

kategori = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]


# ==========================================
# 3. FUNGSI DETEKSI DAN PREDIKSI EMOSI
# ==========================================

def deteksi_emosi(gambar):

    hasil_gambar = gambar.copy()

    # Mengubah BGR menjadi RGB
    gambar_rgb = cv2.cvtColor(
        gambar,
        cv2.COLOR_BGR2RGB
    )

    # Membuat objek MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=gambar_rgb
    )

    # Mendeteksi wajah
    hasil = detector.detect(mp_image)

    jumlah_wajah = len(hasil.detections)

    daftar_hasil = []

    # Memproses setiap wajah
    for deteksi in hasil.detections:

        kotak = deteksi.bounding_box

        x1 = max(0, kotak.origin_x)
        y1 = max(0, kotak.origin_y)

        x2 = min(
            gambar.shape[1],
            kotak.origin_x + kotak.width
        )

        y2 = min(
            gambar.shape[0],
            kotak.origin_y + kotak.height
        )

        # Memotong area wajah
        wajah = gambar[y1:y2, x1:x2]

        if wajah.size == 0:
            continue

        # Mengubah wajah menjadi grayscale
        wajah_gray = cv2.cvtColor(
            wajah,
            cv2.COLOR_BGR2GRAY
        )

        # Resize menjadi 48 x 48
        wajah_resize = cv2.resize(
            wajah_gray,
            (48, 48)
        )

        # Normalisasi piksel
        wajah_normalisasi = (
            wajah_resize.astype("float32") / 255.0
        )

        # Menyesuaikan bentuk input CNN
        wajah_input = np.expand_dims(
            wajah_normalisasi,
            axis=(0, -1)
        )

        # Prediksi emosi
        prediksi = model.predict(
            wajah_input,
            verbose=0
        )[0]

        indeks = np.argmax(prediksi)

        emosi = kategori[indeks]

        confidence = float(
            prediksi[indeks] * 100
        )

        # Menyimpan hasil prediksi
        daftar_hasil.append({
            "emosi": emosi,
            "confidence": round(confidence, 2)
        })

        # Menggambar kotak wajah
        cv2.rectangle(
            hasil_gambar,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Menampilkan hasil emosi
        teks = f"{emosi}: {confidence:.2f}%"

        cv2.putText(
            hasil_gambar,
            teks,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return hasil_gambar, jumlah_wajah, daftar_hasil


# ==========================================
# 4. PROGRAM UTAMA
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print(" SISTEM DETEKSI EKSPRESI WAJAH")
    print("================================")

    kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():

        print("Kamera tidak dapat dibuka!")
        detector.close()
        exit()

    print("Kamera berhasil dibuka!")
    print("Tekan Q untuk keluar.")

    while kamera.isOpened():

        ret, frame = kamera.read()

        if not ret:
            print("Gagal membaca frame kamera.")
            break

        hasil_gambar, jumlah_wajah, daftar_hasil = deteksi_emosi(frame)

        cv2.putText(
            hasil_gambar,
            f"Jumlah Wajah: {jumlah_wajah}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            "Face Emotion Recognition",
            hasil_gambar
        )

        # Menampilkan hasil prediksi di terminal
        if daftar_hasil:

            for i, data in enumerate(daftar_hasil):

                print(
                    f"Wajah {i + 1}: "
                    f"{data['emosi']} "
                    f"({data['confidence']}%)"
                )

        # Keluar dengan tombol Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kamera.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Program selesai.")
