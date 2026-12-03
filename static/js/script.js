// ==========================================
// 1. VARIABEL WEBCAM
// ==========================================

let webcamStream = null;
let webcamInterval = null;
let sedangMemproses = false;
let webcamBerjalan = false;

let animasiKotakId = null;
let kotakSaatIni = [];
let kotakTarget = [];

let waktuUpdateDetail = 0;


// ==========================================
// 2. MEMILIH MODE PENGENALAN
// ==========================================

function pilihMode(mode) {

    const area = document.getElementById("area-" + mode);

    if (!area) {
        alert("Mode pengenalan tidak ditemukan!");
        return;
    }

    if (mode !== "webcam" && webcamStream) {
        berhentiWebcam();
    }

    document.querySelectorAll(".mode-area").forEach(item => {
        item.hidden = true;
    });

    area.hidden = false;

    const judul = document.getElementById("judul-mode");
    const deskripsi = document.getElementById("deskripsi-mode");

    if (mode === "gambar") {
        judul.textContent = "Pengenalan Ekspresi dari Gambar";
        deskripsi.textContent =
            "Unggah foto wajah untuk mengenali ekspresinya.";
    }

    else if (mode === "video") {
        judul.textContent = "Pengenalan Ekspresi dari Video";
        deskripsi.textContent =
            "Unggah video untuk mengenali ekspresi wajah.";
    }

    else if (mode === "webcam") {
        judul.textContent = "Pengenalan Ekspresi melalui Webcam";
        deskripsi.textContent =
            "Gunakan kamera untuk mengenali ekspresi secara langsung.";
    }

    document.getElementById("workspace").scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}


// ==========================================
// 3. MENAMPILKAN HASIL PENGENALAN
// ==========================================

function tampilkanHasil(hasil) {

    if (!hasil || hasil.length === 0) {
        return "<p>Tidak ada wajah yang berhasil dikenali.</p>";
    }

    let html = "";

    hasil.forEach((data, index) => {

        html += `
            <div class="hasil-prediksi">
                <h3>Wajah ${index + 1}</h3>
                <h2>${data.emosi}</h2>
                <p>Nilai Keyakinan: ${data.confidence}%</p>
        `;

        if (data.semua_prediksi) {

            for (const [nama, nilai] of Object.entries(data.semua_prediksi)) {

                html += `
                    <p>${nama}: ${nilai}%</p>

                    <div style="
                        background: #eeeeee;
                        width: 100%;
                        height: 9px;
                        border-radius: 10px;
                        margin-bottom: 10px;
                    ">
                        <div style="
                            background: #8065dc;
                            width: ${nilai}%;
                            height: 9px;
                            border-radius: 10px;
                        "></div>
                    </div>
                `;
            }
        }

        html += "</div>";
    });

    return html;
}


// ==========================================
// 4. PENGENALAN EKSPRESI DARI GAMBAR
// ==========================================

async function prosesGambar() {

    const input = document.getElementById("input-gambar");
    const hasilArea = document.getElementById("hasil-gambar");

    if (!input.files || !input.files.length) {
        alert("Silakan pilih gambar terlebih dahulu!");
        return;
    }

    const formData = new FormData();
    formData.append("gambar", input.files[0]);

    hasilArea.innerHTML =
        "<p>Sedang mengenali ekspresi wajah...</p>";

    try {

        const response = await fetch("/deteksi-gambar", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Pengenalan gambar gagal."
            );
        }

        hasilArea.innerHTML = `
            <h3>${data.pesan}</h3>
            <img src="${data.gambar}" alt="Hasil Pengenalan">
            ${tampilkanHasil(data.hasil)}
        `;

    } catch (error) {

        hasilArea.innerHTML = `
            <p style="color:red;">${error.message}</p>
        `;
    }
}


// ==========================================
// 5. PENGENALAN EKSPRESI DARI VIDEO
// ==========================================

async function prosesVideo() {

    const input = document.getElementById("input-video");
    const hasilArea = document.getElementById("hasil-video");

    if (!input.files || !input.files.length) {
        alert("Silakan pilih video terlebih dahulu!");
        return;
    }

    const formData = new FormData();
    formData.append("video", input.files[0]);

    hasilArea.innerHTML = `
        <p>Sedang memproses dan mengenali ekspresi wajah...</p>
        <p>Mohon tunggu sampai proses selesai.</p>
    `;

    try {

        const response = await fetch("/deteksi-video", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Pengenalan video gagal."
            );
        }

        hasilArea.innerHTML = `
            <h3>${data.pesan}</h3>
            <p>Jumlah frame diproses: ${data.jumlah_frame}</p>
            <p>Total wajah yang dikenali: ${data.total_deteksi_wajah}</p>

            <video controls style="
                width: 70%;
                max-width: 650px;
                display: block;
                margin: 20px auto;
            ">
                <source src="${data.video}" type="video/mp4">
                Browser tidak mendukung pemutaran video.
            </video>
        `;

    } catch (error) {

        hasilArea.innerHTML = `
            <p style="color:red;">${error.message}</p>
        `;
    }
}


// ==========================================
// 6. MENYIAPKAN LAPISAN KOTAK WAJAH
// ==========================================

function siapkanLapisanKamera(kamera, canvas) {

    let pembungkus = document.getElementById(
        "pembungkus-kamera-overlay"
    );

    if (!pembungkus) {

        pembungkus = document.createElement("div");

        pembungkus.id = "pembungkus-kamera-overlay";

        kamera.parentNode.insertBefore(pembungkus, kamera);

        pembungkus.appendChild(kamera);
        pembungkus.appendChild(canvas);
    }

    pembungkus.style.position = "relative";
    pembungkus.style.display = "block";
    pembungkus.style.width = "100%";
    pembungkus.style.maxWidth = "650px";
    pembungkus.style.height = "auto";
    pembungkus.style.margin = "0 auto";
    pembungkus.style.padding = "0";
    pembungkus.style.overflow = "hidden";
    pembungkus.style.borderRadius = "12px";
    pembungkus.style.lineHeight = "0";

    kamera.style.display = "block";
    kamera.style.width = "100%";
    kamera.style.maxWidth = "100%";
    kamera.style.height = "auto";
    kamera.style.margin = "0";
    kamera.style.padding = "0";
    kamera.style.objectFit = "contain";
    kamera.style.transform = "scaleX(-1)";

    canvas.hidden = false;
    canvas.style.position = "absolute";
    canvas.style.left = "0";
    canvas.style.top = "0";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.margin = "0";
    canvas.style.padding = "0";
    canvas.style.transform = "none";
    canvas.style.pointerEvents = "none";
    canvas.style.zIndex = "2";

    return pembungkus;
}


// ==========================================
// 7. MEMULAI WEBCAM
// ==========================================

async function mulaiWebcam() {

    const kamera = document.getElementById("kamera");
    const canvas = document.getElementById("canvas");
    const hasilArea = document.getElementById("hasil-webcam");

    try {

        if (
            !navigator.mediaDevices ||
            !navigator.mediaDevices.getUserMedia
        ) {
            throw new Error(
                "Browser tidak mendukung akses webcam. Gunakan localhost."
            );
        }

        if (webcamStream) {
            return;
        }

        sedangMemproses = false;
        webcamBerjalan = true;

        kotakSaatIni = [];
        kotakTarget = [];

        webcamStream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 30 }
            },

            audio: false
        });

        kamera.srcObject = webcamStream;

        await kamera.play();

        siapkanLapisanKamera(kamera, canvas);

        canvas.width = kamera.videoWidth;
        canvas.height = kamera.videoHeight;

        hasilArea.innerHTML = `
            <div id="status-webcam" style="margin-top:12px;">
                Kamera aktif. Sedang mengenali ekspresi wajah...
            </div>

            <div id="detail-hasil-webcam"></div>
        `;

        mulaiAnimasiKotak();
        kirimFrameWebcam();

    } catch (error) {

        webcamBerjalan = false;

        if (webcamStream) {

            webcamStream.getTracks().forEach(track => {
                track.stop();
            });

            webcamStream = null;
        }

        hasilArea.innerHTML = `
            <p style="color:red;">${error.message}</p>
            <p>Pastikan izin kamera sudah diberikan.</p>
        `;
    }
}


// ==========================================
// 8. MEMPERBARUI TARGET KOTAK WAJAH
// ==========================================

function gambarHasilWebcam(hasil, lebarFrame, tinggiFrame) {

    const kamera = document.getElementById("kamera");

    const videoWidth = kamera.videoWidth;
    const videoHeight = kamera.videoHeight;

    if (
        !videoWidth ||
        !videoHeight ||
        !lebarFrame ||
        !tinggiFrame
    ) {
        return;
    }

    const scaleX = videoWidth / lebarFrame;
    const scaleY = videoHeight / tinggiFrame;

    kotakTarget = hasil.map(data => {

        if (!data.kotak || data.kotak.length !== 4) {
            return null;
        }

        const [x1, y1, x2, y2] = data.kotak;

        // Mengubah koordinat ke ukuran asli webcam
        const kiriAsli = x1 * scaleX;
        const kananAsli = x2 * scaleX;
        const atasAsli = y1 * scaleY;
        const bawahAsli = y2 * scaleY;

        // Memastikan koordinat berada dalam batas video
        const kiri = Math.max(
            0,
            Math.min(videoWidth, kiriAsli)
        );

        const kanan = Math.max(
            0,
            Math.min(videoWidth, kananAsli)
        );

        const atas = Math.max(
            0,
            Math.min(videoHeight, atasAsli)
        );

        const bawah = Math.max(
            0,
            Math.min(videoHeight, bawahAsli)
        );

        if (kanan <= kiri || bawah <= atas) {
            return null;
        }

        // Membalik posisi horizontal mengikuti video
        return {

            kiri: videoWidth - kanan,
            atas: atas,
            kanan: videoWidth - kiri,
            bawah: bawah,

            emosi: data.emosi,
            confidence: data.confidence
        };

    }).filter(Boolean);
}


// ==========================================
// 9. ANIMASI KOTAK AGAR LEBIH HALUS
// ==========================================

function mulaiAnimasiKotak() {

    if (animasiKotakId !== null) return;

    function animasikan() {

        if (!webcamBerjalan) {
            animasiKotakId = null;
            return;
        }

        const kamera = document.getElementById("kamera");
        const canvas = document.getElementById("canvas");

        if (
            !kamera ||
            !canvas ||
            !kamera.videoWidth ||
            !kamera.videoHeight
        ) {
            animasiKotakId = requestAnimationFrame(animasikan);
            return;
        }

        const videoWidth = kamera.videoWidth;
        const videoHeight = kamera.videoHeight;

        if (
            canvas.width !== videoWidth ||
            canvas.height !== videoHeight
        ) {
            canvas.width = videoWidth;
            canvas.height = videoHeight;
        }

        const context = canvas.getContext("2d");

        context.clearRect(0, 0, videoWidth, videoHeight);

        const faktorHalus = 0.30;

        const sebelumnya = kotakSaatIni.map(data => ({ ...data }));
        const sudahDipakai = new Set();

        const kotakBaru = kotakTarget.map(target => {

            const tengahTargetX =
                (target.kiri + target.kanan) / 2;

            const tengahTargetY =
                (target.atas + target.bawah) / 2;

            let indeksTerdekat = -1;
            let jarakTerdekat = Infinity;

            sebelumnya.forEach((lama, index) => {

                if (sudahDipakai.has(index)) return;

                const tengahLamaX =
                    (lama.kiri + lama.kanan) / 2;

                const tengahLamaY =
                    (lama.atas + lama.bawah) / 2;

                const jarak = Math.sqrt(
                    Math.pow(tengahTargetX - tengahLamaX, 2) +
                    Math.pow(tengahTargetY - tengahLamaY, 2)
                );

                if (jarak < jarakTerdekat) {
                    jarakTerdekat = jarak;
                    indeksTerdekat = index;
                }
            });

            const batasJarak = Math.min(
                videoWidth,
                videoHeight
            ) * 0.30;

            if (
                indeksTerdekat === -1 ||
                jarakTerdekat > batasJarak
            ) {
                return { ...target };
            }

            sudahDipakai.add(indeksTerdekat);

            const lama = sebelumnya[indeksTerdekat];

            return {

                kiri: lama.kiri +
                    (target.kiri - lama.kiri) * faktorHalus,

                atas: lama.atas +
                    (target.atas - lama.atas) * faktorHalus,

                kanan: lama.kanan +
                    (target.kanan - lama.kanan) * faktorHalus,

                bawah: lama.bawah +
                    (target.bawah - lama.bawah) * faktorHalus,

                emosi: target.emosi,
                confidence: target.confidence
            };
        });

        kotakSaatIni = kotakBaru;

        kotakSaatIni.forEach(data => {

            const kiri = data.kiri;
            const atas = data.atas;
            const lebar = data.kanan - data.kiri;
            const tinggi = data.bawah - data.atas;

            if (lebar <= 0 || tinggi <= 0) return;

            context.strokeStyle = "#00ff00";
            context.lineWidth = Math.max(2, videoWidth / 320);

            context.strokeRect(
                kiri,
                atas,
                lebar,
                tinggi
            );

            const ukuranFont = Math.max(
                13,
                Math.min(19, lebar * 0.12)
            );

            context.font = `bold ${ukuranFont}px Arial`;
            context.fillStyle = "#00ff00";
            context.textBaseline = "bottom";

            context.fillText(
                `${data.emosi}: ${data.confidence}%`,
                kiri,
                Math.max(ukuranFont, atas - 6)
            );
        });

        animasiKotakId = requestAnimationFrame(animasikan);
    }

    animasiKotakId = requestAnimationFrame(animasikan);
}


// ==========================================
// 10. MENGIRIM FRAME WEBCAM KE FLASK
// ==========================================

async function kirimFrameWebcam() {

    if (
        !webcamStream ||
        !webcamBerjalan ||
        sedangMemproses
    ) {
        return;
    }

    const kamera = document.getElementById("kamera");

    const statusWebcam = document.getElementById(
        "status-webcam"
    );

    if (!kamera.videoWidth || !kamera.videoHeight) {
        jadwalkanFrameBerikutnya();
        return;
    }

    sedangMemproses = true;

    try {

        const batasLebar = 480;
        const batasTinggi = 360;

        const skala = Math.min(
            batasLebar / kamera.videoWidth,
            batasTinggi / kamera.videoHeight,
            1
        );

        const lebarFrame = Math.round(
            kamera.videoWidth * skala
        );

        const tinggiFrame = Math.round(
            kamera.videoHeight * skala
        );

        const canvasPengiriman = document.createElement("canvas");

        canvasPengiriman.width = lebarFrame;
        canvasPengiriman.height = tinggiFrame;

        const contextPengiriman =
            canvasPengiriman.getContext("2d");

        contextPengiriman.drawImage(
            kamera,
            0,
            0,
            lebarFrame,
            tinggiFrame
        );

        const blob = await new Promise(resolve => {

            canvasPengiriman.toBlob(
                resolve,
                "image/jpeg",
                0.6
            );
        });

        if (!blob) {
            throw new Error(
                "Gagal mengambil gambar dari webcam."
            );
        }

        const formData = new FormData();

        formData.append(
            "gambar",
            blob,
            "webcam.jpg"
        );

        const response = await fetch("/deteksi-webcam", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!webcamStream || !webcamBerjalan) return;

        if (!response.ok) {

            if (data.error === "Wajah tidak terdeteksi.") {

                kotakTarget = [];
                kotakSaatIni = [];

                if (statusWebcam) {
                    statusWebcam.textContent =
                        "Posisikan wajah di depan kamera.";
                }

            } else {

                throw new Error(
                    data.error || "Pengenalan webcam gagal."
                );
            }

        } else {

            gambarHasilWebcam(
                data.hasil,
                data.lebar_frame,
                data.tinggi_frame
            );

            const sekarang = performance.now();

            if (sekarang - waktuUpdateDetail > 700) {

                const detailHasil = document.getElementById(
                    "detail-hasil-webcam"
                );

                if (detailHasil) {
                    detailHasil.innerHTML =
                        tampilkanHasil(data.hasil);
                }

                waktuUpdateDetail = sekarang;
            }

            if (statusWebcam) {
                statusWebcam.textContent =
                    "Pengenalan ekspresi sedang berjalan.";
            }
        }

    } catch (error) {

        if (statusWebcam && webcamStream) {
            statusWebcam.textContent = error.message;
        }

    } finally {

        sedangMemproses = false;
        jadwalkanFrameBerikutnya();
    }
}


// ==========================================
// 11. MENJADWALKAN FRAME BERIKUTNYA
// ==========================================

function jadwalkanFrameBerikutnya() {

    if (webcamStream && webcamBerjalan) {

        webcamInterval = setTimeout(
            kirimFrameWebcam,
            120
        );
    }
}


// ==========================================
// 12. MEMATIKAN WEBCAM
// ==========================================

function berhentiWebcam() {

    webcamBerjalan = false;

    if (webcamInterval) {
        clearTimeout(webcamInterval);
        webcamInterval = null;
    }

    if (animasiKotakId !== null) {
        cancelAnimationFrame(animasiKotakId);
        animasiKotakId = null;
    }

    if (webcamStream) {

        webcamStream.getTracks().forEach(track => {
            track.stop();
        });

        webcamStream = null;
    }

    const kamera = document.getElementById("kamera");
    const canvas = document.getElementById("canvas");

    if (kamera) {
        kamera.srcObject = null;
    }

    if (canvas) {

        const context = canvas.getContext("2d");

        context.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );
    }

    kotakSaatIni = [];
    kotakTarget = [];

    sedangMemproses = false;

    const hasilArea = document.getElementById("hasil-webcam");

    if (hasilArea) {
        hasilArea.innerHTML =
            "<p>Webcam telah dimatikan.</p>";
    }
}
