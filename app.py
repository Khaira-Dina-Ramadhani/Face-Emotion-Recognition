import os
import uuid
import cv2
import numpy as np
import threading
import tensorflow as tf
from tensorflow.keras.models import load_model
import mediapipe as mp
import subprocess
import imageio_ffmpeg

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model


# ==========================================
# 1. PENGATURAN APLIKASI
# ==========================================

# Mengatur agar pesan informasi TensorFlow tidak terlalu banyak ditampilkan.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Membuat aplikasi menggunakan framework Flask.
app = Flask(__name__)

# Menentukan folder untuk menyimpan file yang diunggah pengguna.
app.config["UPLOAD_FOLDER"] = "uploads"

# Menentukan folder untuk menyimpan hasil pengenalan gambar dan video.
app.config["RESULT_FOLDER"] = "static/hasil"

# Membuat folder secara otomatis jika belum tersedia.
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

# Daftar tujuh kategori ekspresi yang dapat dikenali oleh model CNN.
# Urutan kategori harus sesuai dengan urutan kelas saat model dilatih.
kategori = [
    "Angry", "Disgust", "Fear", "Happy",
    "Neutral", "Sad", "Surprise"
]

# Membatasi penggunaan thread OpenCV agar penggunaan sumber daya lebih ringan.
cv2.setNumThreads(1)

# Mengatur jumlah thread TensorFlow agar proses lebih terkendali.
try:
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# ==========================================
# 2. MEMUAT MODEL CNN
# ==========================================

print("Sedang memuat model emosi V4...")

# Menentukan lokasi file model CNN yang sudah dilatih sebelumnya.
MODEL_PATH = "models/model_emosi_v4.keras"

# Memuat model CNN V4 untuk melakukan klasifikasi ekspresi wajah.
model = load_model(MODEL_PATH)

# Melakukan pemanggilan awal model menggunakan data kosong.
# Tujuannya agar model siap digunakan ketika ada gambar yang diproses.
model(
    np.zeros((1, 48, 48, 1), dtype=np.float32),
    training=False
)

print("Model emosi V4 berhasil dimuat!")


# ==========================================
# 3. MEMUAT MODEL MEDIAPIPE
# ==========================================

print("Sedang memuat model MediaPipe...")

# Memanggil file BlazeFace yang digunakan untuk mendeteksi lokasi wajah.
base_options = python.BaseOptions(
    model_asset_path="models/blaze_face_short_range.tflite"
)

# Mengatur konfigurasi pendeteksi wajah.
# min_detection_confidence 0.3 merupakan batas minimal keyakinan deteksi.
detector_options = vision.FaceDetectorOptions(
    base_options=base_options,
    min_detection_confidence=0.3
)

# Membuat objek pendeteksi wajah berdasarkan konfigurasi sebelumnya.
detector = vision.FaceDetector.create_from_options(
    detector_options
)

# Membuat pengunci agar proses deteksi tidak berjalan bersamaan
# ketika beberapa permintaan diproses.
detector_lock = threading.Lock()

print("Model MediaPipe berhasil dimuat!")


# ==========================================
# 4. FUNGSI PENGENALAN EKSPRESI WAJAH
# ==========================================

# Fungsi utama untuk mendeteksi wajah dan mengenali ekspresinya.
# Parameter gambar berisi citra yang akan diproses.
# ukuran_deteksi digunakan jika gambar perlu diperkecil terlebih dahulu.

def deteksi_emosi(gambar, ukuran_deteksi=None):

    # Mengambil ukuran asli gambar, yaitu tinggi dan lebar.
    tinggi_asli, lebar_asli = gambar.shape[:2]

    # Mengubah ukuran gambar jika ukuran deteksi ditentukan.
    if ukuran_deteksi is not None:

        lebar_deteksi, tinggi_deteksi = ukuran_deteksi

        gambar_deteksi = cv2.resize(
            gambar,
            (lebar_deteksi, tinggi_deteksi),
            interpolation=cv2.INTER_AREA
        )

    else:
        # Jika tidak ada ukuran khusus, gunakan gambar asli.
        gambar_deteksi = gambar

    # Mengambil ukuran gambar yang digunakan untuk proses deteksi.
    tinggi_deteksi, lebar_deteksi = gambar_deteksi.shape[:2]

    # Menghitung perbandingan ukuran asli dan ukuran deteksi.
    # Digunakan untuk mengembalikan koordinat wajah ke ukuran asli.
    skala_x = lebar_asli / lebar_deteksi
    skala_y = tinggi_asli / tinggi_deteksi

    # Mengubah format warna gambar dari BGR menjadi RGB.
    # MediaPipe membutuhkan format RGB.
    gambar_rgb = cv2.cvtColor(
        gambar_deteksi,
        cv2.COLOR_BGR2RGB
    )

    # Mengubah gambar menjadi format yang dapat diterima MediaPipe.
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=gambar_rgb
    )

    # Menjalankan proses deteksi wajah menggunakan MediaPipe.
    with detector_lock:
        hasil = detector.detect(mp_image)

    # Jika tidak ada wajah yang terdeteksi, kembalikan gambar asli.
    if not hasil.detections:
        return gambar, None

    # Membuat salinan gambar untuk menampilkan kotak hasil deteksi.
    hasil_gambar = gambar.copy()

    # Menyiapkan daftar untuk menyimpan hasil pengenalan setiap wajah.
    daftar_hasil = []

    # Melakukan proses untuk setiap wajah yang berhasil terdeteksi.
    for deteksi in hasil.detections:

        # Mengambil informasi lokasi kotak wajah dari MediaPipe.
        bbox = deteksi.bounding_box

        # Menghitung koordinat kiri atas wajah.
        # Koordinat dikalikan skala agar sesuai ukuran gambar asli.
        x1 = int(bbox.origin_x * skala_x)
        y1 = int(bbox.origin_y * skala_y)

        # Menghitung koordinat kanan bawah wajah.
        x2 = int(
            (bbox.origin_x + bbox.width) * skala_x
        )

        y2 = int(
            (bbox.origin_y + bbox.height) * skala_y
        )

        # Membatasi koordinat agar tidak keluar dari batas gambar.
        x1 = max(0, min(lebar_asli, x1))
        y1 = max(0, min(tinggi_asli, y1))
        x2 = max(0, min(lebar_asli, x2))
        y2 = max(0, min(tinggi_asli, y2))

        # Memastikan koordinat wajah memiliki ukuran yang valid.
        if x2 <= x1 or y2 <= y1:
            continue

        # Memotong bagian gambar yang hanya berisi wajah.
        wajah = gambar[y1:y2, x1:x2]

        # Melewati proses jika hasil potongan wajah kosong.
        if wajah.size == 0:
            continue

        # --------------------------------------
        # PREPROCESSING GAMBAR WAJAH
        # --------------------------------------

        # Mengubah gambar wajah dari BGR menjadi grayscale.
        # Model CNN menggunakan gambar satu kanal warna.
        wajah_gray = cv2.cvtColor(
            wajah,
            cv2.COLOR_BGR2GRAY
        )

        # Mengubah ukuran gambar wajah menjadi 48 x 48 piksel.
        # Ukuran ini disesuaikan dengan input model CNN.
        wajah_resize = cv2.resize(
            wajah_gray,
            (48, 48),
            interpolation=cv2.INTER_AREA
        )

        # Mengubah tipe data menjadi float32 dan melakukan normalisasi.
        # Nilai piksel yang awalnya 0-255 diubah menjadi 0-1.
        wajah_input = (
            wajah_resize.astype("float32") / 255.0
        )

        # Menambahkan dimensi batch dan channel.
        # Bentuk data menjadi (1, 48, 48, 1).
        wajah_input = np.expand_dims(
            wajah_input,
            axis=(0, -1)
        )

        # --------------------------------------
        # PROSES PREDIKSI CNN
        # --------------------------------------

        # Memasukkan gambar wajah yang sudah diproses ke model CNN.
        # Model menghasilkan probabilitas untuk tujuh kategori ekspresi.
        prediksi = model(
            wajah_input,
            training=False
        ).numpy()[0]

        # Mengambil indeks dengan nilai probabilitas paling tinggi.
        indeks = np.argmax(prediksi)

        # Mengubah indeks hasil prediksi menjadi nama ekspresi.
        emosi = kategori[indeks]

        # Mengubah nilai probabilitas menjadi persentase confidence.
        confidence = float(prediksi[indeks] * 100)

        # ======================================
        # MENYESUAIKAN UKURAN KOTAK WAJAH
        # ======================================

        # Menghitung lebar dan tinggi wajah yang terdeteksi.
        lebar_wajah = x2 - x1
        tinggi_wajah = y2 - y1

        # Menambahkan ruang sebesar 25% di sekitar wajah.
        padding_x = int(lebar_wajah * 0.25)
        padding_y = int(tinggi_wajah * 0.25)

        # Menghitung koordinat kotak yang sudah diperbesar.
        kotak_x1 = max(0, x1 - padding_x)
        kotak_y1 = max(0, y1 - padding_y)
        kotak_x2 = min(lebar_asli, x2 + padding_x)
        kotak_y2 = min(tinggi_asli, y2 + padding_y)

        # Menyimpan koordinat kotak wajah dalam bentuk daftar.
        kotak_tampil = [
            kotak_x1,
            kotak_y1,
            kotak_x2,
            kotak_y2
        ]

        # --------------------------------------
        # MENYIMPAN HASIL PENGENALAN
        # --------------------------------------

        # Menyimpan nama ekspresi, confidence, koordinat kotak,
        # serta probabilitas dari seluruh kategori ekspresi.
        daftar_hasil.append({
            "emosi": emosi,
            "confidence": round(confidence, 2),
            "kotak": kotak_tampil,
            "semua_prediksi": {
                nama: round(float(nilai * 100), 2)
                for nama, nilai in zip(kategori, prediksi)
            }
        })

        # Menggambar kotak berwarna hijau pada wajah yang terdeteksi.
        cv2.rectangle(
            hasil_gambar,
            (kotak_x1, kotak_y1),
            (kotak_x2, kotak_y2),
            (0, 255, 0),
            2
        )

        # Menampilkan nama ekspresi dan persentase confidence.
        cv2.putText(
            hasil_gambar,
            f"{emosi}: {confidence:.2f}%",
            (kotak_x1, max(kotak_y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Jika tidak ada hasil pengenalan yang valid, kembalikan gambar asli.
    if not daftar_hasil:
        return gambar, None

    # Mengembalikan gambar yang sudah diberi kotak dan daftar hasil.
    return hasil_gambar, daftar_hasil


# ==========================================
# 5. HALAMAN UTAMA WEBSITE
# ==========================================

# Mengatur alamat utama website.
# Ketika alamat "/" dibuka, Flask menjalankan fungsi index.

@app.route("/")
def index():

    # Menampilkan halaman utama yang berada di folder templates.
    return render_template("index.html")


# ==========================================
# 6. PENGENALAN GAMBAR
# ==========================================

# Route untuk menerima gambar yang dikirim dari frontend.
# Metode POST digunakan untuk mengirim data ke server.

@app.route("/deteksi-gambar", methods=["POST"])
def deteksi_gambar():

    # Memeriksa apakah pengguna sudah mengirim file gambar.
    if "gambar" not in request.files:
        return jsonify({
            "error": "Silakan pilih gambar terlebih dahulu."
        }), 400

    # Mengambil file gambar dari permintaan frontend.
    file = request.files["gambar"]

    # Memeriksa apakah nama file kosong.
    if file.filename == "":
        return jsonify({
            "error": "File gambar belum dipilih."
        }), 400

    # Mengamankan nama file agar tidak mengandung karakter berbahaya.
    nama_file = secure_filename(file.filename)

    # Memeriksa apakah nama file valid.
    if not nama_file:
        return jsonify({
            "error": "Nama file tidak valid."
        }), 400

    # Membuat nama file unik menggunakan UUID agar tidak bertabrakan.
    nama_unik = str(uuid.uuid4()) + "_" + nama_file

    # Menentukan lokasi penyimpanan gambar yang diunggah.
    path_upload = os.path.join(
        app.config["UPLOAD_FOLDER"],
        nama_unik
    )

    # Menyimpan gambar ke dalam folder uploads.
    file.save(path_upload)

    # Membaca file gambar menggunakan OpenCV.
    gambar = cv2.imread(path_upload)

    # Memeriksa apakah file berhasil dibaca sebagai gambar.
    if gambar is None:
        return jsonify({
            "error": "File yang diunggah bukan gambar yang valid."
        }), 400

    # Memanggil fungsi utama untuk mendeteksi wajah dan mengenali ekspresi.
    hasil_gambar, hasil_deteksi = deteksi_emosi(gambar)

    # Jika wajah tidak ditemukan, kirim pesan kesalahan ke frontend.
    if not hasil_deteksi:
        return jsonify({
            "error": "Wajah tidak berhasil terdeteksi."
        }), 400

    # Membuat nama unik untuk gambar hasil pengenalan.
    nama_hasil = "gambar_" + str(uuid.uuid4()) + ".jpg"

    # Menentukan lokasi penyimpanan gambar hasil.
    path_hasil = os.path.join(
        app.config["RESULT_FOLDER"],
        nama_hasil
    )

    # Menyimpan gambar yang sudah diberi kotak dan hasil ekspresi.
    cv2.imwrite(path_hasil, hasil_gambar)

    # Mengirim hasil pengenalan dalam format JSON ke frontend.
    return jsonify({
        "pesan": "Pengenalan gambar berhasil!",
        "hasil": hasil_deteksi,
        "gambar": url_for(
            "static",
            filename="hasil/" + nama_hasil
        )
    })


# ==========================================
# 7. PENGENALAN VIDEO
# ==========================================

# Route untuk menerima video yang dikirim dari frontend.
@app.route("/deteksi-video", methods=["POST"])
def deteksi_video():

    # Memeriksa apakah file video dikirim oleh pengguna.
    if "video" not in request.files:
        return jsonify({
            "error": "Silakan pilih video terlebih dahulu."
        }), 400

    # Mengambil file video dari permintaan frontend.
    file = request.files["video"]

    # Memeriksa apakah file video sudah dipilih.
    if file.filename == "":
        return jsonify({
            "error": "File video belum dipilih."
        }), 400

    # Mengamankan nama file video.
    nama_file = secure_filename(file.filename)

    # Memeriksa apakah nama file valid.
    if not nama_file:
        return jsonify({
            "error": "Nama file tidak valid."
        }), 400

    # Membuat nama unik untuk video yang diunggah.
    nama_unik = str(uuid.uuid4()) + "_" + nama_file

    # Menentukan lokasi penyimpanan video.
    path_video = os.path.join(
        app.config["UPLOAD_FOLDER"],
        nama_unik
    )

    # Menyimpan video ke dalam folder uploads.
    file.save(path_video)

    # Membuka video menggunakan OpenCV.
    kamera = cv2.VideoCapture(path_video)

    # Memeriksa apakah video berhasil dibuka.
    if not kamera.isOpened():
        return jsonify({
            "error": "Video tidak dapat dibuka."
        }), 400

    # Mengambil informasi FPS, lebar, dan tinggi video.
    fps = kamera.get(cv2.CAP_PROP_FPS)
    lebar = int(kamera.get(cv2.CAP_PROP_FRAME_WIDTH))
    tinggi = int(kamera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Jika FPS tidak valid, gunakan nilai default 25.
    if fps <= 0:
        fps = 25

    # Memeriksa apakah ukuran video valid.
    if lebar <= 0 or tinggi <= 0:
        kamera.release()
        return jsonify({
            "error": "Ukuran video tidak valid."
        }), 400

    # Membuat nama untuk video hasil pengenalan.
    nama_hasil = "video_" + str(uuid.uuid4()) + ".mp4"

    # Menentukan lokasi penyimpanan video hasil akhir.
    path_hasil = os.path.join(
        app.config["RESULT_FOLDER"],
        nama_hasil
    )

    # Menentukan lokasi video sementara sebelum dikonversi.
    path_sementara = os.path.join(
        app.config["RESULT_FOLDER"],
        "sementara_" + nama_hasil
    )

    # Menentukan codec sementara yang digunakan OpenCV.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Membuat objek untuk menulis frame menjadi video.
    penulis_video = cv2.VideoWriter(
        path_sementara,
        fourcc,
        fps,
        (lebar, tinggi)
    )

    # Memeriksa apakah video sementara berhasil dibuat.
    if not penulis_video.isOpened():
        kamera.release()
        return jsonify({
            "error": "Gagal membuat video hasil sementara."
        }), 500

    # Menghitung jumlah frame yang diproses.
    jumlah_frame = 0

    # Menghitung total wajah yang berhasil dideteksi.
    total_deteksi = 0

    # Menyimpan hasil frame terakhir yang sudah diproses.
    hasil_terakhir = None

    # Melakukan pembacaan video frame demi frame.
    while True:

        # Membaca satu frame dari video.
        ret, frame = kamera.read()

        # Menghentikan perulangan jika frame sudah habis.
        if not ret:
            break

        # Memproses setiap dua frame untuk mengurangi beban pemrosesan.
        if jumlah_frame % 2 == 0:

            # Mendeteksi wajah dan mengenali ekspresi pada frame.
            hasil_terakhir, hasil_deteksi = deteksi_emosi(frame)

            # Menambahkan jumlah wajah jika ada yang terdeteksi.
            if hasil_deteksi:
                total_deteksi += len(hasil_deteksi)

        # Jika sudah ada hasil pemrosesan, gunakan hasil tersebut.
        if hasil_terakhir is not None:
            hasil_frame = hasil_terakhir.copy()
        else:
            # Jika belum ada hasil, gunakan frame asli.
            hasil_frame = frame.copy()

        # Menulis frame ke dalam video sementara.
        penulis_video.write(hasil_frame)

        # Menambah jumlah frame yang telah dibaca.
        jumlah_frame += 1

    # Menutup pembacaan video setelah seluruh frame selesai diproses.
    kamera.release()

    # Menutup proses penulisan video sementara.
    penulis_video.release()

    # Memeriksa apakah video sementara berhasil dibuat.
    if not os.path.exists(path_sementara):
        return jsonify({
            "error": "Video hasil sementara gagal dibuat."
        }), 500

    # ======================================
    # KONVERSI VIDEO MENGGUNAKAN FFMPEG
    # ======================================

    # Mengubah video sementara menjadi format H.264
    # agar lebih kompatibel ketika diputar di browser.
    try:

        # Mengambil lokasi program FFmpeg dari imageio_ffmpeg.
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        # Menyusun perintah untuk melakukan konversi video.
        perintah = [
            ffmpeg_exe,
            "-y",
            "-i", path_sementara,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            path_hasil
        ]

        # Menjalankan proses konversi video.
        subprocess.run(
            perintah,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    except subprocess.CalledProcessError as error:

        # Menampilkan informasi kesalahan jika konversi gagal.
        print("FFmpeg Error:", error.stderr)

        return jsonify({
            "error": "Gagal mengubah video ke format H.264."
        }), 500

    finally:

        # Menghapus video sementara setelah proses konversi selesai.
        if os.path.exists(path_sementara):
            os.remove(path_sementara)

    # Memeriksa apakah file video hasil akhir berhasil disimpan.
    if (
        not os.path.exists(path_hasil)
        or os.path.getsize(path_hasil) == 0
    ):
        return jsonify({
            "error": "File video hasil gagal disimpan."
        }), 500

    # Mengirim informasi hasil pengenalan video ke frontend.
    return jsonify({
        "pesan": "Pengenalan video berhasil!",
        "jumlah_frame": jumlah_frame,
        "total_deteksi_wajah": total_deteksi,
        "video": url_for(
            "static",
            filename="hasil/" + nama_hasil
        )
    })


# ==========================================
# 8. PENGENALAN WEBCAM
# ==========================================

# Route untuk menerima frame gambar dari webcam secara langsung.
@app.route("/deteksi-webcam", methods=["POST"])
def deteksi_webcam():

    # Memeriksa apakah frame webcam dikirim oleh frontend.
    if "gambar" not in request.files:
        return jsonify({
            "error": "Frame webcam tidak ditemukan."
        }), 400

    # Mengambil file frame webcam.
    file = request.files["gambar"]

    # Mengubah data file menjadi array NumPy.
    data = np.frombuffer(
        file.read(),
        np.uint8
    )

    # Mengubah data array menjadi gambar menggunakan OpenCV.
    gambar = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    # Memeriksa apakah frame berhasil dibaca.
    if gambar is None:
        return jsonify({
            "error": "Frame webcam tidak valid."
        }), 400

    # Memproses pengenalan menggunakan ukuran deteksi 256 x 192.
    # Ukuran kecil digunakan agar pemrosesan webcam lebih ringan.
    _, hasil_deteksi = deteksi_emosi(
        gambar,
        ukuran_deteksi=(256, 192)
    )

    # Jika wajah tidak terdeteksi, kirim pesan kesalahan.
    if not hasil_deteksi:
        return jsonify({
            "error": "Wajah tidak terdeteksi."
        }), 400

    # Mengambil ukuran asli frame webcam.
    tinggi, lebar = gambar.shape[:2]

    # Mengirim hasil deteksi dan ukuran frame ke JavaScript.
    # JavaScript menggunakan data ini untuk menampilkan hasil
    # serta menggambar kotak wajah pada tampilan webcam.
    return jsonify({
        "hasil": hasil_deteksi,
        "lebar_frame": lebar,
        "tinggi_frame": tinggi
    })


# ==========================================
# 9. MENJALANKAN WEBSITE
# ==========================================

# Memastikan server dijalankan ketika file app.py dieksekusi langsung.
if __name__ == "__main__":

    # Menampilkan informasi alamat website di terminal.
    print("\n================================")
    print(" WEBSITE PENGENALAN EKSPRESI WAJAH")
    print("================================")
    print("Buka browser: http://127.0.0.1:5000")

    # Menjalankan server Flask.
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
