import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Membaca gambar
gambar = cv2.imread("gambar/wajah.jpg")

if gambar is None:
    print("Gambar tidak ditemukan!")
    exit()

# 2. Mengubah BGR menjadi RGB
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

# 3. Membuat objek MediaPipe Image
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=gambar_rgb
)

# 4. Mengatur model Face Detector
base_options = python.BaseOptions(
    model_asset_path="models/blaze_face_short_range.tflite"
)

options = vision.FaceDetectorOptions(
    base_options=base_options
)

# 5. Membuat Face Detector
with vision.FaceDetector.create_from_options(options) as detector:

    # Melakukan deteksi wajah
    hasil = detector.detect(mp_image)

    # Menghitung jumlah wajah
    jumlah_wajah = len(hasil.detections)

    print("Jumlah wajah terdeteksi:", jumlah_wajah)

    # 6. Menggambar kotak pada wajah
    for deteksi in hasil.detections:

        kotak = deteksi.bounding_box

        x = kotak.origin_x
        y = kotak.origin_y
        w = kotak.width
        h = kotak.height

        cv2.rectangle(
            gambar,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        skor = deteksi.categories[0].score

        cv2.putText(
            gambar,
            f"Wajah: {skor:.2f}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # 7. Menampilkan hasil
    cv2.imshow("Deteksi Wajah MediaPipe", gambar)

    cv2.waitKey(0)
    cv2.destroyAllWindows()