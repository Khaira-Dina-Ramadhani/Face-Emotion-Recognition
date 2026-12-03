# Face Emotion Recognition

Aplikasi pengenalan ekspresi wajah yang dapat mendeteksi emosi melalui gambar, video, dan webcam secara langsung.

## Fitur
- Deteksi ekspresi wajah melalui gambar.
- Deteksi ekspresi wajah melalui video.
- Deteksi ekspresi wajah melalui webcam.
- Menampilkan hasil prediksi emosi.

## Kelas Emosi
Aplikasi dapat mengenali 7 ekspresi:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Teknologi yang Digunakan
- Python
- Flask
- TensorFlow
- MediaPipe
- OpenCV
- NumPy

## Model
Aplikasi menggunakan model CNN (Convolutional Neural Network) dengan input citra wajah grayscale berukuran 48 × 48 piksel.

Model utama yang digunakan: `models/model_emosi_v4.keras`.

## Dataset
Dataset yang digunakan dalam proses pelatihan:
- FER2013
- CK+48

## Cara Menjalankan
1. Clone repository ini.
2. Masuk ke folder project.
3. Buat dan aktifkan virtual environment.
4. Install library yang dibutuhkan.
5. Jalankan aplikasi dengan perintah:
python app.py

7. Buka alamat lokal yang muncul di terminal pada browser.

## Pengembang
Project Face Emotion Recognition dibuat sebagai project mata kuliah Pengolahan Citra Digital (PCD).
