# Website Klasifikasi Visual Daun Kelapa Sawit

Aplikasi Streamlit untuk inferensi gambar dengan model MobileNetV2 yang sudah tersimpan. Aplikasi ini **tidak menjalankan training**.

## File model dan bukti evaluasi

Website memakai model dan hasil evaluasi yang ditemukan dalam arsip `hasil_training_sawit_final_drive.zip`:
- `models/model_final_untuk_demo.keras`
- `assets/ringkasan_evaluasi_4fold.csv`
- `assets/fold_metrics.csv`
- `assets/prediksi_oof_18_foto.csv`
- `assets/classification_report_oof.csv`
- `assets/confusion_matrix_oof.png`
- `assets/kurva_akurasi_4fold.png`

Ringkasan dari arsip tersebut:
- OOF accuracy: **94,44% (17/18)**
- OOF balanced accuracy: **87,50%**
- Rata-rata akurasi validasi fold: **93,75%**
- Rata-rata akurasi training per sumber: **94,37%**
- Recall hijau terbuka: **100% (14/14)**
- Recall pucat/kering: **75% (3/4)**
- Salah prediksi OOF: `IMG_0374.jpg` (pucat/kering diprediksi hijau terbuka).

## Catatan penting tentang notebook yang baru diperiksa

Notebook `Klasifikasi_Visual_Daun_Sawit.ipynb` yang dikirim terpisah mempunyai output evaluasi tertanam **83,33% (15/18)** dan menggunakan model dua-kelas sigmoid dengan `preprocess_input` di pipeline dataset. Itu bukan angka dan bukan arsitektur yang sama dengan bundle model deploy di atas.

Bundle `hasil_training_sawit_final_drive.zip` berisi model final dua-output softmax dan file hasil 4-fold yang saling cocok (17/18 benar). Website menggunakan bundle tersebut. **Jangan menimpa model ini dengan `model_final_mobilenetv2.keras` dari notebook berbeda.** Jangan jalankan cell training notebook untuk keperluan website.

OOF adalah evaluasi dari model fold yang bergantian menahan foto sumber. Model demo di website adalah model final terpisah yang dilatih setelah proses CV, bukan salah satu model fold. Skor OOF tidak berarti setiap prediksi website memiliki akurasi yang sama.

## Preprocessing yang dipakai website

Model `.keras` ini sudah memiliki layer `Rescaling(1/127.5, offset=-1)` di dalam arsitekturnya. Oleh karena itu website melakukan:

1. Koreksi orientasi EXIF.
2. Konversi gambar ke RGB.
3. `tf.image.resize_with_pad(..., 224, 224, antialias=True)`.
4. Konversi ke `float32` dengan rentang piksel 0–255.
5. Kirim langsung ke model; **jangan** menjalankan `preprocess_input` di luar model karena akan menormalisasi dua kali.

## Menjalankan di komputer

Disarankan Python 3.11.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Menyimpan model di Google Drive

Model juga disertakan di folder `models/` untuk uji lokal. Untuk memakai Google Drive saat online:

1. Upload `models/model_final_untuk_demo.keras` ke Google Drive.
2. Pada file model, ubah General access menjadi **Anyone with the link — Viewer**.
3. Salin File ID dari alamat Drive. Contoh bentuk URL: `https://drive.google.com/file/d/FILE_ID/view`.
4. Isi Streamlit Secrets dengan:

```toml
MODEL_GDRIVE_FILE_ID = "GANTI_DENGAN_FILE_ID_MODEL"
```

Aplikasi akan mengutamakan model dari Google Drive bila File ID disetel. Jika tidak disetel, aplikasi memakai model lokal dalam `models/`.

## Upload ke GitHub

1. Buat repository GitHub baru.
2. Upload isi folder project ini (bukan folder pembungkus ZIP).
3. Jangan upload `.streamlit/secrets.toml`. File tersebut bersifat lokal dan sudah masuk `.gitignore`.
4. File model 10 MB disertakan sebagai fallback. Kamu boleh menyimpannya di repository atau hanya di Google Drive.

## Deploy ke Streamlit Community Cloud

1. Buka `https://share.streamlit.io/` dan masuk menggunakan GitHub.
2. Pilih **Create app**.
3. Pilih repository, branch `main`, dan file utama `app.py`.
4. Pada Advanced settings, pilih Python **3.11**.
5. Masukkan isi `MODEL_GDRIVE_FILE_ID = "..."` pada bagian Secrets bila model akan diambil dari Google Drive.
6. Klik Deploy.

Jika menggunakan model lokal dalam repository, bagian Secrets boleh dikosongkan.

## Batasan

- Dataset evaluasi OOF berisi 18 foto sumber berlabel; ukuran sampel kecil.
- Label adalah kategori tampilan visual sementara, bukan validasi umur biologis pelepah.
- Skor probabilitas pada satu foto bukan akurasi model dan bukan jaminan kebenaran.
- Aplikasi ini untuk demonstrasi akademik, bukan keputusan agronomis.
