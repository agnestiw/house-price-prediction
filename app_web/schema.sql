-- Skema Database Aplikasi Prediksi Harga Rumah Kota Surabaya
-- Engine: InnoDB, Charset: utf8mb4

CREATE DATABASE IF NOT EXISTS prediksi_harga_rumah
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE prediksi_harga_rumah;

-- 1. Tabel admin
CREATE TABLE IF NOT EXISTS admin (
  id_admin INT AUTO_INCREMENT PRIMARY KEY,
  nama VARCHAR(150) NOT NULL,
  email VARCHAR(191) NOT NULL UNIQUE,
  password VARCHAR(255) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 2. Tabel penjual
CREATE TABLE IF NOT EXISTS penjual (
  id_penjual INT AUTO_INCREMENT PRIMARY KEY,
  nama VARCHAR(150) NOT NULL,
  email VARCHAR(191) NOT NULL UNIQUE,
  password VARCHAR(255) NOT NULL,
  no_hp VARCHAR(30) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Tabel agen_properti
CREATE TABLE IF NOT EXISTS agen_properti (
  id_agen INT AUTO_INCREMENT PRIMARY KEY,
  id_admin INT NULL,
  nama VARCHAR(150) NOT NULL,
  email VARCHAR(191) NOT NULL UNIQUE,
  password VARCHAR(255) NOT NULL,
  no_hp VARCHAR(30) NOT NULL,
  nama_perusahaan VARCHAR(200) NOT NULL,
  foto_ktp VARCHAR(500) NOT NULL,
  foto_lisensi VARCHAR(500) NOT NULL,
  status_verifikasi ENUM('menunggu', 'disetujui', 'ditolak') NOT NULL DEFAULT 'menunggu',
  tanggal_verifikasi DATETIME NULL,
  catatan_verifikasi TEXT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_agen_admin FOREIGN KEY (id_admin) REFERENCES admin(id_admin) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 4. Tabel kecamatan
CREATE TABLE IF NOT EXISTS kecamatan (
  id_kecamatan INT AUTO_INCREMENT PRIMARY KEY,
  nama_kecamatan VARCHAR(100) NOT NULL UNIQUE,
  wilayah VARCHAR(100) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. Tabel kecamatan_ekonomi
CREATE TABLE IF NOT EXISTS kecamatan_ekonomi (
  id_kecamatan_ekonomi INT AUTO_INCREMENT PRIMARY KEY,
  id_kecamatan INT NOT NULL,
  tahun SMALLINT NOT NULL,
  jumlah_penduduk INT NOT NULL,
  umk DECIMAL(15, 2) NOT NULL,
  inflasi DECIMAL(6, 3) NOT NULL,
  nilai_tanah_zona DECIMAL(15, 2) NOT NULL,
  UNIQUE KEY uq_kecamatan_tahun (id_kecamatan, tahun),
  CONSTRAINT fk_ekonomi_kecamatan FOREIGN KEY (id_kecamatan) REFERENCES kecamatan(id_kecamatan) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 6. Tabel iklan
CREATE TABLE IF NOT EXISTS iklan (
  id_iklan INT AUTO_INCREMENT PRIMARY KEY,
  id_kecamatan INT NOT NULL,
  id_penjual INT NULL,
  id_agen INT NULL,
  id_admin INT NULL,
  judul VARCHAR(255) NOT NULL,
  deskripsi TEXT NOT NULL,
  luas_tanah DECIMAL(10, 2) NOT NULL,
  luas_bangunan DECIMAL(10, 2) NOT NULL,
  jumlah_kamar_tidur INT NOT NULL,
  jumlah_kamar_mandi INT NOT NULL,
  jumlah_lantai INT NOT NULL,
  lebar_jalan_depan VARCHAR(50) NOT NULL,
  legalitas VARCHAR(50) NOT NULL,
  daya_listrik INT NULL,
  kpr VARCHAR(30) NOT NULL,
  harga_iklan DECIMAL(18, 2) NOT NULL,
  komisi_persen DECIMAL(4, 2) NULL,
  harga_prediksi DECIMAL(18, 2) NOT NULL,
  harga_prediksi_rf DECIMAL(18, 2) NULL,
  harga_prediksi_xgb DECIMAL(18, 2) NULL,
  harga_prediksi_lgbm DECIMAL(18, 2) NULL,
  versi_model INT NULL,
  status_verifikasi VARCHAR(20) NOT NULL DEFAULT 'menunggu',
  tanggal_verifikasi TIMESTAMP NULL DEFAULT NULL,
  catatan_verifikasi TEXT NULL,
  status_penjualan VARCHAR(20) NOT NULL DEFAULT 'tersedia',
  tanggal_iklan TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  tanggal_tayang TIMESTAMP NULL DEFAULT NULL,
  tanggal_terjual TIMESTAMP NULL DEFAULT NULL,
  harga_terjual DECIMAL(15, 2) NULL,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_iklan_kecamatan FOREIGN KEY (id_kecamatan) REFERENCES kecamatan(id_kecamatan),
  CONSTRAINT fk_iklan_penjual FOREIGN KEY (id_penjual) REFERENCES penjual(id_penjual) ON DELETE CASCADE,
  CONSTRAINT fk_iklan_agen FOREIGN KEY (id_agen) REFERENCES agen_properti(id_agen) ON DELETE CASCADE,
  CONSTRAINT fk_iklan_admin FOREIGN KEY (id_admin) REFERENCES admin(id_admin) ON DELETE SET NULL,
  CONSTRAINT chk_iklan_pemasang CHECK (
    (id_penjual IS NOT NULL AND id_agen IS NULL AND komisi_persen IS NULL) OR
    (id_penjual IS NULL AND id_agen IS NOT NULL AND komisi_persen >= 2.00 AND komisi_persen <= 5.00)
  )
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 7. Tabel foto_iklan
CREATE TABLE IF NOT EXISTS foto_iklan (
  id_foto INT AUTO_INCREMENT PRIMARY KEY,
  id_iklan INT NOT NULL,
  path_foto VARCHAR(500) NOT NULL,
  CONSTRAINT fk_foto_iklan FOREIGN KEY (id_iklan) REFERENCES iklan(id_iklan) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 8. Tabel riwayat_iklan
CREATE TABLE IF NOT EXISTS riwayat_iklan (
  id_riwayat INT AUTO_INCREMENT PRIMARY KEY,
  id_iklan INT NOT NULL,
  aktivitas VARCHAR(100) NOT NULL,
  harga DECIMAL(18, 2) NULL,
  status VARCHAR(50) NOT NULL,
  keterangan TEXT NULL,
  tanggal DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_riwayat_iklan FOREIGN KEY (id_iklan) REFERENCES iklan(id_iklan) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 9. Tabel rumah
CREATE TABLE IF NOT EXISTS rumah (
  id_rumah INT AUTO_INCREMENT PRIMARY KEY,
  id_admin INT NULL,
  id_kecamatan INT NOT NULL,
  id_iklan INT NULL UNIQUE,
  harga_rumah DECIMAL(18, 2) NOT NULL,
  luas_tanah DECIMAL(10, 2) NOT NULL,
  luas_bangunan DECIMAL(10, 2) NOT NULL,
  jumlah_kamar_tidur INT NOT NULL,
  jumlah_kamar_mandi INT NOT NULL,
  jumlah_lantai INT NOT NULL,
  lebar_jalan_depan VARCHAR(50) NOT NULL,
  legalitas VARCHAR(50) NOT NULL,
  daya_listrik INT NULL,
  kpr VARCHAR(20) NOT NULL,
  tahun INT NOT NULL,
  sumber VARCHAR(20) NOT NULL DEFAULT 'dataset_awal',
  tanggal_input TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_rumah_admin FOREIGN KEY (id_admin) REFERENCES admin(id_admin) ON DELETE SET NULL,
  CONSTRAINT fk_rumah_kecamatan FOREIGN KEY (id_kecamatan) REFERENCES kecamatan(id_kecamatan),
  CONSTRAINT fk_rumah_iklan FOREIGN KEY (id_iklan) REFERENCES iklan(id_iklan) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 10. Tabel model_prediksi
CREATE TABLE IF NOT EXISTS model_prediksi (
  id_model INT AUTO_INCREMENT PRIMARY KEY,
  versi INT NOT NULL DEFAULT 1,
  id_admin INT NULL,
  algoritma VARCHAR(20) NOT NULL,
  skenario VARCHAR(30) NULL,
  tanggal_pelatihan DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  jumlah_data INT NOT NULL,
  jumlah_data_uji INT NULL,
  mae DECIMAL(18, 2) NOT NULL,
  rmse DECIMAL(18, 2) NOT NULL,
  r2 DECIMAL(6, 4) NOT NULL,
  mape DECIMAL(10, 4) NULL,
  path_file VARCHAR(255) NOT NULL,
  parameter JSON NULL,
  status VARCHAR(12) NOT NULL DEFAULT 'arsip',
  aktif_key VARCHAR(20) GENERATED ALWAYS AS (IF(status = 'aktif', algoritma, NULL)) STORED,
  UNIQUE KEY uq_model_versi_algoritma (versi, algoritma),
  UNIQUE KEY uq_model_satu_aktif (aktif_key),
  CONSTRAINT fk_model_admin FOREIGN KEY (id_admin) REFERENCES admin(id_admin) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 11. Tabel pengaturan_sistem
CREATE TABLE IF NOT EXISTS pengaturan_sistem (
  kunci VARCHAR(50) PRIMARY KEY,
  nilai VARCHAR(100) NOT NULL,
  keterangan VARCHAR(255) NULL,
  id_admin INT NULL,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_pengaturan_admin FOREIGN KEY (id_admin) REFERENCES admin(id_admin) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
