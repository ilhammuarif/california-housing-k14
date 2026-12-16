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

## Pembaruan antarmuka · 16 Desember 2026

Beranda dan Tentang proyek menampilkan anggota Kelompok 14 beserta kelas dan NIM sesuai laporan. Empat pintasan menghubungkan eksplorasi, persiapan, evaluasi, dan prediksi. Pilihan lokasi di beranda menyaring titik pada peta dan menyoroti median kategori pada grafik. Kartu metrik tetap merujuk pada seluruh data dan validasi acak. Grafik memakai semua wilayah dalam tiap kategori, sedangkan peta menampilkan paling banyak 4.500 titik.

Berkas style.css dan coast.svg disertakan bersama app.py. Tidak ada perubahan model, data, dependensi, atau alamat halaman. Pengujian lokal mencakup tujuh halaman, identitas tim, perpindahan kategori lokasi, pemeringkatan model, prediksi contoh, dan validasi CSV. Pemeriksaan browser pada lebar 360, 390, 1.024, dan 1.280 piksel membantu memperbaiki kontras tombol dan urutan filter pada layar kecil.

Saat memperbarui Streamlit, jalankan kembali `python -m unittest -v test_app` dan periksa tata letak navigasi serta kartu pada layar ponsel.

Bagian bawah sidebar menampilkan nama dan NIM kedua anggota di semua halaman. Identitas memakai daftar anggota yang sama dengan beranda dan halaman Tentang proyek. Uji halaman memeriksa sidebar dan konten utama secara terpisah.
