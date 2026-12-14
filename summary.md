# Status proyek California Housing

Aplikasi memuat eksplorasi data, prapemrosesan, PCA, optimasi, validasi acak dan spasial, prediksi tunggal serta CSV. Tim menggunakan Python 3.13 dan versi dependensi dalam requirements.txt. Streamlit memuat model yang sudah dilatih agar tidak mengulang validasi silang setiap kali halaman dibuka.

## Pemeriksaan

HistGradientBoosting mencatat RMSE 47.788,73 USD dan R² 0,82835 pada validasi acak. R² spasial turun ke 0,67237. Pemeringkatan menggunakan skor Colab dan tabel reproduksi lokal tersedia untuk audit. Pengujian mencakup tujuh halaman, formulir prediksi, CSV, validasi input dan konsistensi metrik.

## Perbaikan

R² latih dihitung dari prediksi pada bagian latih agar fungsi penilaian pencarian parameter tidak mengembalikan RMSE negatif pada kolom R². Tata letak bertumpuk pada layar sempit.

## Penerapan

[Aplikasi publik](https://california-housing-k14.streamlit.app/) berjalan di Streamlit Community Cloud dari branch `main` dengan `app.py` dan Python 3.13.

Pada 15 Desember 2026, pengujian tanpa login mencakup tujuh halaman, filter dan unduhan EDA, pemeringkatan tiga metrik, serta prediksi satu wilayah dan unggahan CSV. Estimasi wilayah 9695 dari model akhir sebesar 156.963,48 USD. Templat sepuluh baris menghasilkan median prediksi sekitar 286.050 USD. Aplikasi menolak berkas dengan kolom tambahan.

Teks perbandingan memakai satuan USD agar Markdown tidak mengubah angka menjadi rumus. Unduhan estimasi tunggal tidak memicu penghitungan ulang. Setelah mengganti model, jalankan kembali pengujian sebelum menerbitkan perubahan.
