# California Housing · Kelompok 14

[Buka aplikasi di Streamlit Community Cloud](https://california-housing-k14.streamlit.app/)

Aplikasi Streamlit untuk menelusuri nilai median rumah per wilayah sensus California tahun 1990. Nilai dolar dalam aplikasi bersifat historis. Model tidak ditujukan untuk menilai properti saat ini.

## Menjalankan aplikasi

Gunakan Python 3.13 dan lingkungan virtual baru. Perintah berikut dijalankan dari direktori repositori.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka alamat yang tercetak di terminal. Data dan model sudah tersedia. Aplikasi tidak memerlukan API key. Pada Streamlit Community Cloud pilih repositori ini, branch `main`, berkas `app.py` dan Python 3.13 di Advanced settings.

## Skenario demonstrasi

1. Di **Beranda**, lihat nama dan NIM anggota Kelompok 14. Identitas juga muncul di bagian bawah panel kiri di ketujuh halaman. Di **Bandingkan lokasi**, pilih **Pulau** untuk menampilkan lima wilayah pada peta. Kartu ringkasan tetap memakai data keseluruhan.
2. Buka **Eksplorasi data (EDA)**. Pilih lokasi, ubah rentang usia, bandingkan histogram dengan korelasi, lalu aktifkan enam klaster di peta.
3. Buka **Persiapan data & PCA**. Periksa pembagian 80/20, imputasi median, standardisasi, pengodean kategori, PCA 95% dan optimasi Random Forest.
4. Di **Evaluasi model**, urutkan enam model menurut RMSE, MAE atau R². Bandingkan validasi acak dengan validasi berdasarkan wilayah.
5. Klik **Coba prediksi** di beranda atau pilih **Satu wilayah** di panel kiri. Hitung estimasi contoh 9695. Model aplikasi belajar dari semua baris, sedangkan model contoh notebook hanya belajar dari 80% data.
   Ubah pendapatan median dari 2,8542 menjadi 3,8542 lalu klik **Bandingkan skenario**. Perkiraan nilai rumah naik dari 156.963,48 USD menjadi 200.949,58 USD. Selisihnya 43.986,10 USD atau 28,02%. Angka **(1)** pada **Variabel yang diubah (1)** berarti hanya satu nilai yang diubah. Kedua perkiraan memakai model yang sama. Simulasi ini tidak membuktikan hubungan sebab akibat.
6. Di **Banyak wilayah (CSV)**, pilih **Coba dengan data templat** untuk menguji sepuluh wilayah. Untuk unggahan sendiri, gunakan CSV UTF-8 dengan pemisah koma, titik desimal, sembilan kolom, maksimum 2 MB dan 5.000 baris. Hanya total_bedrooms yang boleh kosong. Aplikasi memproses unggahan di memori.
7. Buka **Tentang proyek** untuk melihat anggota, kesimpulan, keterbatasan model dan penerapan Bab 3–7.

Saat menyalin aplikasi, sertakan `style.css` dan `coast.svg` di folder yang sama dengan `app.py`. Keduanya mengatur tampilan dan ilustrasi beranda.

## Reproduksi

```bash
python -m unittest -v test_app
python train.py
```

Perintah kedua bersifat opsional. Pelatihan ulang memerlukan beberapa menit dan mengganti model.joblib, evaluation.json serta folds.csv. Gunakan hanya artefak joblib dari sumber tepercaya. Model disimpan bersama pipeline dan diperiksa setelah dimuat ulang. colab.json memuat ringkasan skor dari eksekusi Master Notebook, dipisahkan dari perhitungan ulang lokal. Tabel utama mengutip hasil Colab. Nilai lokal SVR bisa berbeda sedikit. Model dipilih berdasarkan rata-rata RMSE lima lipatan. Data pernah digunakan dalam eksplorasi dan pemilihan model, sehingga skor merupakan validasi internal.

## Pemetaan Bab 3–7

| Bab | Implementasi |
|---|---|
| 3 | SVR dengan kernel RBF dan standardisasi target |
| 4 | Decision Tree Regressor sebagai pembanding pada pembagian 80/20 |
| 5 | Random Forest, optimasi dan evaluasi dengan PCA |
| 6 | K-Means pada koordinat, peta dan silhouette |
| 7 | Eksperimen klasifikasi Gaussian Naïve Bayes dengan ambang median latih, F1 dan matriks kebingungan |

Acuan pembelajaran berasal dari buku Abu Tholib, *Implementasi Machine Learning Berbasis Web dengan Framework Streamlit*. Inspirasi navigasi berasal dari [Telco Churn](https://telco-churn-web.streamlit.app/) dan [WDBC](https://wdbc-classification.streamlit.app/). Dataset [California Housing](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) mengacu pada data sensus yang dianalisis Pace dan Barry (1997).

## Pengembangan

Untuk mengaktifkan pemeriksaan sebelum commit, pasang Lefthook dan detect-secrets, lalu jalankan `lefthook install`. Jangan unggah kredensial atau informasi pribadi.
