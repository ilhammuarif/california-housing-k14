# Status proyek California Housing

Aplikasi memuat eksplorasi data, prapemrosesan, PCA, optimasi, validasi acak dan spasial, prediksi tunggal serta CSV. Tim menggunakan Python 3.13 dan versi dependensi dalam requirements.txt. Streamlit memuat model yang sudah dilatih agar tidak mengulang validasi silang setiap kali halaman dibuka.

## Pemeriksaan

HistGradientBoosting mencatat RMSE 47.788,73 USD dan R² 0,82835 pada validasi acak. R² spasial turun ke 0,67237. Pemeringkatan menggunakan skor Colab dan tabel reproduksi lokal tersedia untuk audit. Pengujian mencakup tujuh halaman, formulir prediksi, CSV, validasi input dan konsistensi metrik.

## Perbaikan

R² latih dihitung dari prediksi pada bagian latih agar fungsi penilaian pencarian parameter tidak mengembalikan RMSE negatif pada kolom R². Tata letak bertumpuk pada layar sempit.

## Penerapan

Gunakan Streamlit Community Cloud dengan app.py dan Python 3.13. Setelah perubahan model, jalankan pengujian dan periksa contoh tunggal serta CSV pada versi daring.
