# Thallus · Kelompok 7
**UAS Pengolahan Citra Digital**
Syafiatul Adawiah (E1E124017)
Gilang Syah Fitrah Ramadhan (E1E124037)
Elda Indah Sanda Langi (E1E124032)

Klasifikasi kondisi rumput laut budidaya melalui segmentasi dan fusi fitur warna, tekstur, serta bentuk menggunakan Support Vector Machine (SVM).

[Dashboard Streamlit](https://thallus-seaweed.streamlit.app/) · [Notebook eksperimen](notebooks/PCD_KELOMPOK_7.ipynb) · [Catatan pengembangan](docs/PENGEMBANGAN.md) · [Penggunaan AI](docs/PENGGUNAAN_AI.md)

## Data dan pelaksanaan eksperimen

[Berkas dataset dan manifest di Google Drive](https://drive.google.com/drive/folders/1D6YpQ-lTE9g-2sKwMlfiACyrk9QbTu-2?usp=sharing). Koleksi memuat 965 citra, terdiri dari 226 sehat dan 739 tidak sehat. Kelas tidak sehat mencakup 415 citra ice-ice dan 324 citra kerak bryozoan. Metadata sumber per citra tersedia pada manifest. Tautan ini menunjukkan lokasi berkas. Informasi asal pengambilan dan izin penggunaan perlu didokumentasikan sesuai sumber masing-masing.

1. Unduh notebook melalui tautan di atas lalu buka melalui File → Upload notebook di Google Colab.
2. Siapkan folder atau pintasan `MyDrive/CITRA DIGITAL FINAL/dataset_bersih` yang berisi `sehat/`, `tidak_sehat/` dan `manifest_bersih.csv`. Jika lokasinya berbeda, sesuaikan `SHARED_FOLDER` dan `DATASET_DIR` di bagian A1.
3. Pilih Runtime → Run all dan hubungkan Google Drive. Simpan salinan hasil lama jika diperlukan karena notebook menulis ulang hasil ke lokasi tetap.
4. Periksa keluaran di `MyDrive/Seaweed_SVM_PCD_Audit/hasil_revisi_audit.zip`. Dashboard memakai paket ringkas `model.zip` tersendiri. Berkas tersebut tidak berubah ketika notebook dijalankan.

## Hasil pada eksekusi yang tersimpan

Model SVM RBF tanpa bobot kelas memakai 39 fitur, C = 1 dan gamma = 0,01. Tahap pengembangan menggunakan 783 citra dengan 5 lipatan luar dan 3 lipatan dalam berdasarkan grup sumber. Versi pustaka dapat memengaruhi pembagian grup saat eksperimen diulang.

| Evaluasi | Akurasi | F1 makro |
|---|---:|---:|
| Validasi silang, rerata ± simpangan baku | 98,37% ± 1,26% | 97,71% ± 1,74% |
| Uji internal, 180 benar dari 182 | 98,90% | 98,43% |

[Hasil praproses](docs/praproses.png) · [Perbandingan segmentasi](docs/segmentasi.png) · [Matriks klasifikasi](docs/matriks.png)

`app.py` mengatur antarmuka Streamlit. `pipeline.py` menjalankan pengolahan citra dan prediksi. Dependensi aplikasi tersedia di `requirements.txt`.

Aplikasi Streamlit untuk klasifikasi citra rumput laut sehat dan tidak sehat. Paket ini memuat model reproduksi dari 39 fitur dan tiga foto contoh dari bagian uji dataset kelompok. Arsip model diperkecil dengan membuang data yang tidak diperlukan aplikasi. Model SVM tetap sama. Gunakan hanya model.zip bawaan yang tepercaya.

## Menjalankan di Windows
1. Ekstrak ZIP paling luar. Pertahankan model.zip dalam bentuk ZIP di samping app.py.
2. Instal Python 3.12 64-bit dengan Python Launcher. Periksa dengan `py -3.12 --version`.
3. Klik dua kali Jalankan.bat. Instalasi awal memerlukan internet. Buka http://localhost:8501 dan pilih Foto 01 atau unggah foto JPG, PNG atau WebP.
4. Biarkan terminal terbuka selama demo. Tekan Ctrl+C untuk berhenti. Jika instalasi perlu diperbarui, hapus berkas .venv/thallus.ok lalu jalankan kembali.

## Menjalankan di macOS atau Linux
Dari folder yang berisi app.py, gunakan Python 3.12 dan terminal.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

## Berbagi
Kirim ZIP lengkap kepada teman untuk menjalankan salinan di laptopnya. Alamat localhost hanya berlaku di laptop yang menjalankan aplikasi.

Untuk berbagi lewat tautan, buat repositori GitHub privat. Unggah app.py, pipeline.py, style.css, requirements.txt, model.zip, folder assets beserta isinya dan .streamlit/config.toml. Letakkan app.py di tingkat teratas. Jangan unggah folder .venv. Jika .streamlit tersembunyi, buat berkas .streamlit/config.toml di GitHub dan salin isinya.

Masuk ke https://share.streamlit.io dengan GitHub, buat aplikasi dari repositori tersebut, pilih cabang yang sesuai dan app.py. Di pengaturan lanjutan pilih Python 3.12. Setelah deploy, periksa privasi aplikasi, undang email teman lewat Share dan kirim alamat streamlit.app. Untuk penggunaan publik pastikan hak berbagi foto dan model sudah sesuai. Gunakan foto yang boleh diproses oleh layanan tersebut. Dalam mode lokal, foto diproses di komputer sendiri. Program tidak menyimpan unggahan ke disk.

## Interpretasi
Foto contoh berasal dari set uji yang sudah dievaluasi. Coba juga foto baru. Perhatikan area putih pada mask dan hindari latar dominan. Skor SVM bukan probabilitas. Akurasi 98,90% berlaku untuk pengujian internal 182 citra. Kinerja lintas lokasi dan sesi belum dibuktikan.
