# Catatan pengembangan Thallus

Ringkasan ini disusun dari tahapan proyek yang sudah dilakukan. Waktu unggah dan perubahan berkas tercatat pada riwayat commit GitHub.

1. Pemeriksaan data. Pencocokan berkas dan manifest, pemeriksaan ukuran dan pemeriksaan kemiripan citra.
2. Revisi evaluasi. Pengelompokan foto asal dan gambar mirip, pemisahan grup uji sebelum eksplorasi utama, serta pemindahan imputasi dan standardisasi ke dalam pipeline.
3. Pengolahan citra. Penerapan median selektif dan CLAHE, standardisasi LAB untuk K-Means, pembandingan dengan Otsu, perbaikan mask dan penggunaan tepi Canny.
4. Eksperimen. Pengujian kombinasi fitur, SVM dengan dan tanpa pembobotan kelas, serta KNN. Analisis kesalahan OOF pada bagian E11 merujuk ke SVM berbobot. Hasil model terpilih tanpa bobot dilaporkan pada E12–E14.
5. Implementasi. Pengemasan model hasil reproduksi dan penyajian prediksi, contoh mask serta evaluasi melalui aplikasi Streamlit Thallus.

## Batasan

Mask manual belum tersedia pada eksekusi tersimpan. Luas mask tidak mengukur ketepatan segmentasi. Perbedaan skala dan latar dapat memengaruhi prediksi. Pengujian internal belum mengukur generalisasi lintas lokasi.
