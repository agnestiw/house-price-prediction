# Aplikasi Web Prediksi Harga Rumah Kota Surabaya

Aplikasi Flask untuk memprediksi harga rumah di 31 kecamatan Kota Surabaya (Random Forest, XGBoost, LightGBM) sekaligus menyediakan pencarian iklan rumah bagi pembeli, penjual, agen properti, dan admin.

Aplikasi ini berada di folder tersendiri (`app_web/`) agar skrip penelitian di root repositori (`1_merge_rumah123.py` s.d. `8c_pemodelan_lightgbm.py`) tetap dapat dijalankan secara terpisah.

## 1. Artefak & Dependensi yang Dibutuhkan

Pastikan file berikut tersedia (lokasi default relatif terhadap `app_web/`, dapat diubah lewat `.env`):

| Kebutuhan | Lokasi Default | Keterangan |
|---|---|---|
| Model Random Forest | `../output/pemodelan/model_random_forest.pkl` | Pipeline final (`predict()` -> Rupiah) |
| Model XGBoost | `../output/pemodelan/model_xgboost.pkl` | Pipeline final (`predict()` -> Rupiah) |
| Model LightGBM | `../output/pemodelan/model_lightgbm.pkl` | Pipeline final (`predict()` -> Rupiah, internal `log1p/expm1`) |
| Evaluasi Testing | `../output/pemodelan/hasil_evaluasi_*.csv` | R², MAE, RMSE, MAPE aktual |
| Data Eksternal | `../dataset_eksternal.csv` | Data 31 kecamatan Surabaya per tahun (2024–2026) |
| Dataset Latih & Uji | `../output/data_train.csv`, `../output/data_test.csv` | Untuk fitur pelatihan ulang kandidat di panel Admin |
| Dataset Preprocessed | `../output/preprocessing/hasil-preprocessed.csv` | Untuk impor awal tabel `rumah` |

### Kontrak Fitur Model Final
Ketiga model menerima **16 fitur mentah** dalam urutan berikut:
`kecamatan`, `KPR`, `luas tanah`, `luas bangunan`, `kamar tidur`, `kamar mandi`, `sertifikat`, `daya listrik`, `jumlah lantai`, `lebar jalan`, `Tahun`, `Wilayah`, `Jumlah Penduduk`, `UMK`, `Inflasi y-o-y`, `Nilai Tanah Zona`.
Seluruh `FeatureEngineer`, imputasi median (`SimpleImputer`), `OneHotEncoder`, dan inversi `expm1` (pada LightGBM) sudah tersimpan di dalam pipeline `.pkl`.

## 2. Instalasi & Konfigurasi

```bash
cd app_web
cp .env.example .env
# Edit .env dan isi MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE, SECRET_KEY
pip install -r requirements.txt
```

## 3. Setup Database MySQL & Impor Data

Database menggunakan **InnoDB** dan **utf8mb4** (`prediksi_harga_rumah`, 10 tabel pada `schema.sql`).

```bash
# 1. Buat skema database (aman, menggunakan CREATE IF NOT EXISTS)
flask --app app.py init-db

# (Jika database sudah dibuat sebelumnya, tambahkan kolom 3 model pada tabel iklan)
flask --app app.py migrate-iklan-prediksi

# 2. Impor data 31 kecamatan & indikator ekonomi dari dataset_eksternal.csv
flask --app app.py import-eksternal

# 3. (Opsional) Impor dataset awal rumah ke tabel `rumah` (hanya berjalan jika tabel `rumah` kosong)
flask --app app.py import-rumah

# 4. Buat akun Admin pertama
flask --app app.py create-admin
```

## 4. Menjalankan Aplikasi & Pengujian

```bash
cd app_web
python3 app.py
# atau: flask --app app.py run --debug
```

Menjalankan pengujian otomatis (verifikasi model `.pkl`, kontrak inferensi 31 kecamatan, aturan ambang 50%, dan seluruh route Flask):
```bash
cd app_web
python3 -m unittest test_app.py -v
```

## 5. Aturan Implementasi Bisnis

- **Ambang Verifikasi Iklan (50%)**: Semua iklan baru berstatus `menunggu` dan baru tayang setelah disetujui admin. Persentase selisih dihitung sebelum pembulatan:
  `abs(harga_iklan - harga_prediksi) / harga_prediksi * 100`.
  Iklan dengan selisih **lebih dari 50%** (`> 50%`) memperoleh penanda khusus pada antrean verifikasi admin. Selisih **tepat 50%** tidak memperoleh penanda.
- **Komisi Agen**: Iklan agen wajib memiliki `komisi_persen` antara `2.00` dan `5.00` inklusif. Iklan penjual memiliki `komisi_persen = NULL`.
- **Dokumen Agen Privat**: Berkas KTP dan lisensi agen disimpan di `app_web/instance/private_docs/` dan hanya dapat diakses melalui endpoint admin berwenang (`/admin/dokumen/<id_agen>/<jenis>`).
- **Sumber Data Tren Harga**: Halaman Tren Harga menghitung median per tahun dari tabel `rumah` (data observasi listing penelitian & pembaruan berkala admin). Tahun tanpa observasi ditampilkan sebagai *Data belum tersedia*.
