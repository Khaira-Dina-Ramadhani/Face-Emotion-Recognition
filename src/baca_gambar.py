import cv2

# Membaca gambar
gambar = cv2.imread("gambar/wajah.jpg")

if gambar is None:
    print("Gambar tidak ditemukan!")

else:
    # Menampilkan ukuran gambar asli
    print("Ukuran gambar asli:", gambar.shape)

    # Mengubah gambar menjadi grayscale
    grayscale = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

    # Mengubah ukuran gambar
    resize = cv2.resize(gambar, (300, 300))

    # Menampilkan semua gambar
    cv2.imshow("Gambar Asli", gambar)
    cv2.imshow("Grayscale", grayscale)
    cv2.imshow("Resize 300x300", resize)

    print("Pengolahan citra berhasil!")

    cv2.waitKey(0)
    cv2.destroyAllWindows()