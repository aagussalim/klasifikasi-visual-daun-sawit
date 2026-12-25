# Catatan pemeriksaan berkas project

## Notebook terbaru yang dikirim
`Klasifikasi_Visual_Daun_Sawit.ipynb`
- 23 cell.
- Pipeline input di notebook: decode JPEG, resize langsung ke 224×224, `preprocess_input`.
- Arsitektur utama di Cell 10/12: MobileNetV2 dengan output sigmoid satu unit.
- Output Cell 14 yang tertanam: OOF 83,33% (15/18), balanced accuracy 71,43%, rata-rata validasi fold 81,25%.
- Cell 18 melakukan satu putaran training CV tambahan; Cell 19 melatih model final dan menyimpannya. Cell 18/19 adalah training dan tidak boleh dijalankan hanya untuk membangun website.

## Bundle deploy yang tersedia
`hasil_training_sawit_final_drive.zip`
- Memiliki `model_final_untuk_demo.keras`.
- Model punya input 224×224×3 dan output Softmax dua kelas.
- Model punya layer Rescaling internal (1/127.5, offset -1).
- Hasil 4-fold di bundle: OOF 94,44% (17/18), balanced accuracy 87,50%, mean validation accuracy 93,75%.
- Tabel prediksi, classification report, confusion matrix, kurva akurasi dan model final tersedia bersama.
- Satu salah prediksi: IMG_0374.jpg.

## Keputusan implementasi
Website menggunakan pasangan model + hasil evaluasi dari `hasil_training_sawit_final_drive.zip` karena hasil evaluasi OOF dan daftar prediksi di bundle tersebut konsisten secara internal. Website tidak menjalankan ulang training.

Catatan: Notebook terbaru dan bundle deploy menunjukkan eksperimen/model yang berbeda. Jangan menggabungkan metrik dari notebook dengan model pada bundle deploy.
