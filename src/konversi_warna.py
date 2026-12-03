import cv2

# Membaca gambar
gambar = cv2.imread("gambar/wajah.jpg")

if gambar is None:
    print("Gambar tidak ditemukan!")

else:
    # Konversi BGR ke RGB
    rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

    # Menampilkan gambar
    cv2.imshow("Gambar Asli (BGR)", gambar)

    # OpenCV tetap menampilkan array sebagai BGR.
    # Konversi RGB ke BGR agar tampilannya benar.
    cv2.imshow("Gambar RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    print("Konversi BGR ke RGB berhasil!")
    print("Ukuran gambar:", rgb.shape)

    cv2.waitKey(0)
    cv2.destroyAllWindows()