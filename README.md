# Thallus · Kelompok 7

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
