"""
Perintah CLI eksplisit untuk inisialisasi database, pembuatan admin,
dan impor data eksternal serta data rumah awal secara aman (idempoten).
"""
import re
from pathlib import Path
import click
import pandas as pd
from flask import current_app

from auth import hash_password
from db import db_transaction, get_connection
from ml_service import WILAYAH_ALIAS


def _parse_angka_id(val):
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"-", "nan", "none", "null", "n/a"}:
        return None
    s = re.sub(r"^(rp|idr)\s*", "", s, flags=re.I).replace("%", "").strip()
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", s):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    elif "." in s and re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    return float(s)


def _normalize_wilayah(w: str) -> str:
    key = re.sub(r"\s+", " ", str(w).strip()).lower()
    return WILAYAH_ALIAS.get(key, str(w).strip())


def register_cli(app):
    @app.cli.command("init-db")
    def init_db_cmd():
        """Membuat database & tabel dari schema.sql (hanya CREATE IF NOT EXISTS)."""
        schema_path = Path(app.root_path) / "schema.sql"
        sql_text = schema_path.read_text(encoding="utf-8")
        conn = get_connection(use_database=False)
        cur = conn.cursor()
        try:
            for stmt in [s.strip() for s in sql_text.split(";") if s.strip()]:
                cur.execute(stmt)
            conn.commit()
            click.echo("Skema database berhasil diinisialisasi (CREATE IF NOT EXISTS).")
        finally:
            cur.close()
            conn.close()

    @app.cli.command("create-admin")
    @click.option("--nama", prompt=True)
    @click.option("--email", prompt=True)
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
    def create_admin_cmd(nama, email, password):
        """Membuat akun admin baru."""
        with db_transaction() as (cur, _):
            cur.execute("SELECT id_admin FROM admin WHERE email = %s", (email.strip().lower(),))
            if cur.fetchone():
                click.echo(f"Admin dengan email {email} sudah terdaftar.")
                return
            cur.execute(
                "INSERT INTO admin (nama, email, password) VALUES (%s, %s, %s)",
                (nama.strip(), email.strip().lower(), hash_password(password)),
            )
        click.echo(f"Admin '{nama}' ({email}) berhasil dibuat.")

    @app.cli.command("import-eksternal")
    @click.option("--csv-path", default=None, help="Path ke dataset_eksternal.csv")
    def import_eksternal_cmd(csv_path):
        """
        Mengimpor data kecamatan & indikator ekonomi tahunan dari dataset_eksternal.csv
        secara aman (idempoten). Melaporkan konflik jika satu (kecamatan, tahun) punya nilai berbeda.
        """
        path = Path(csv_path) if csv_path else Path(current_app.config["EKSTERNAL_CSV_PATH"])
        if not path.exists():
            raise click.ClickException(f"File eksternal tidak ditemukan: {path}")

        df = pd.read_csv(path, encoding="utf-8-sig")
        wajib = {"Tahun", "Wilayah", "Kecamatan", "Jumlah Penduduk", "UMK", "Inflasi y-o-y", "Nilai Tanah Zona"}
        hilang = wajib - set(df.columns)
        if hilang:
            raise click.ClickException(f"Kolom wajib tidak ditemukan di CSV: {sorted(hilang)}")

        conflicts = []
        seen_pairs = {}
        loaded_per_year = {}

        with db_transaction() as (cur, _):
            for idx, row in df.iterrows():
                kec = re.sub(r"\s+", " ", str(row["Kecamatan"]).strip())
                wil = _normalize_wilayah(row["Wilayah"])
                tahun = int(row["Tahun"])
                penduduk = int(_parse_angka_id(row["Jumlah Penduduk"]))
                umk = round(_parse_angka_id(row["UMK"]), 2)
                inflasi = round(_parse_angka_id(row["Inflasi y-o-y"]), 3)
                ntz = round(_parse_angka_id(row["Nilai Tanah Zona"]), 2)

                pair_key = (kec.lower(), tahun)
                val_tuple = (wil, penduduk, umk, inflasi, ntz)
                if pair_key in seen_pairs and seen_pairs[pair_key] != val_tuple:
                    conflicts.append(
                        f"Baris {idx + 2}: Konflik pada ({kec}, {tahun}): "
                        f"{seen_pairs[pair_key]} vs {val_tuple}"
                    )
                    continue
                seen_pairs[pair_key] = val_tuple

                cur.execute(
                    "SELECT id_kecamatan, wilayah FROM kecamatan WHERE nama_kecamatan = %s",
                    (kec,),
                )
                kec_row = cur.fetchone()
                if not kec_row:
                    cur.execute(
                        "INSERT INTO kecamatan (nama_kecamatan, wilayah) VALUES (%s, %s)",
                        (kec, wil),
                    )
                    id_kec = cur.lastrowid
                else:
                    id_kec = kec_row["id_kecamatan"]

                cur.execute(
                    """
                    SELECT jumlah_penduduk, umk, inflasi, nilai_tanah_zona
                    FROM kecamatan_ekonomi
                    WHERE id_kecamatan = %s AND tahun = %s
                    """,
                    (id_kec, tahun),
                )
                existing = cur.fetchone()
                if existing:
                    if (
                        int(existing["jumlah_penduduk"]) != penduduk
                        or abs(float(existing["umk"]) - umk) > 0.01
                        or abs(float(existing["inflasi"]) - inflasi) > 0.001
                        or abs(float(existing["nilai_tanah_zona"]) - ntz) > 0.01
                    ):
                        conflicts.append(
                            f"DB Konflik pada ({kec}, {tahun}): "
                            f"DB=({existing['jumlah_penduduk']}, {existing['umk']}, {existing['inflasi']}, {existing['nilai_tanah_zona']}) "
                            f"vs CSV=({penduduk}, {umk}, {inflasi}, {ntz})"
                        )
                    loaded_per_year.setdefault(tahun, set()).add(kec)
                    continue

                cur.execute(
                    """
                    INSERT INTO kecamatan_ekonomi
                      (id_kecamatan, tahun, jumlah_penduduk, umk, inflasi, nilai_tanah_zona)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (id_kec, tahun, penduduk, umk, inflasi, ntz),
                )
                loaded_per_year.setdefault(tahun, set()).add(kec)

        click.echo("Ringkasan kecamatan yang berhasil dimuat per tahun:")
        for t in sorted(loaded_per_year):
            click.echo(f"  - Tahun {t}: {len(loaded_per_year[t])} kecamatan")

        if conflicts:
            click.echo("\n[PERINGATAN KONFLIK DATA]")
            for c in conflicts:
                click.echo(f"  * {c}")
        else:
            click.echo("\nTidak ada konflik data yang ditemukan.")

    @app.cli.command("import-rumah")
    @click.option("--csv-path", default=None, help="Path ke hasil-preprocessed.csv")
    @click.option("--limit", default=0, type=int, help="Batasi jumlah baris (0 = semua)")
    def import_rumah_cmd(csv_path, limit):
        """
        Mengimpor dataset awal rumah ke tabel `rumah` hanya jika tabel `rumah` masih kosong,
        agar aman dijalankan ulang dan tidak menimpa data yang sudah ada.
        """
        path = Path(csv_path) if csv_path else Path(current_app.config["PREPROCESSED_CSV_PATH"])
        if not path.exists():
            raise click.ClickException(f"File preprocessed tidak ditemukan: {path}")

        from ml_service import KECAMATAN_SURABAYA, ENCODING

        inv_kec = {i: k for i, k in enumerate(KECAMATAN_SURABAYA)}
        inv_sert = {v: k for k, v in ENCODING["sertifikat"].items()}
        inv_kpr = {v: k for k, v in ENCODING["KPR"].items()}

        df = pd.read_csv(path, encoding="utf-8-sig")
        if limit > 0:
            df = df.head(limit)

        with db_transaction() as (cur, _):
            cur.execute("SELECT COUNT(*) AS c FROM rumah")
            existing_count = int(cur.fetchone()["c"])
            if existing_count > 0:
                click.echo(f"Tabel rumah sudah berisi {existing_count} baris. Impor dilewati agar tidak menimpa data.")
                return

            # Pastikan kolom daya_listrik pada tabel rumah mengizinkan NULL (sesuai missing value di dataset)
            cur.execute("SHOW COLUMNS FROM rumah LIKE 'daya_listrik'")
            col_info = cur.fetchone()
            if col_info and str(col_info.get("Null", "")).upper() == "NO":
                cur.execute("ALTER TABLE rumah MODIFY COLUMN daya_listrik INT NULL")
                click.echo("Migrasi otomatis: kolom `rumah.daya_listrik` diubah menjadi NULLable.")

            cur.execute("SELECT id_kecamatan, nama_kecamatan FROM kecamatan")
            kec_map = {r["nama_kecamatan"].lower(): r["id_kecamatan"] for r in cur.fetchall()}
            if not kec_map:
                raise click.ClickException("Tabel kecamatan kosong. Jalankan `flask import-eksternal` terlebih dahulu.")

            inserted = 0
            for _, row in df.iterrows():
                kec_name = inv_kec.get(int(row["kecamatan"]))
                if not kec_name or kec_name.lower() not in kec_map:
                    continue
                id_kec = kec_map[kec_name.lower()]
                lj_int = int(row["lebar jalan"])
                lj_str = "Tidak Diketahui" if lj_int == 0 else ("4 Mobil atau lebih" if lj_int >= 4 else f"{lj_int} Mobil")
                sert_str = inv_sert.get(int(row["sertifikat"]), "Lainnya")
                kpr_str = inv_kpr.get(int(row["KPR"]), "Tidak Diketahui")
                daya = None if pd.isna(row["daya listrik"]) else int(float(row["daya listrik"]))

                cur.execute(
                    """
                    INSERT INTO rumah (
                        id_admin, id_kecamatan, id_iklan, harga_rumah, luas_tanah,
                        luas_bangunan, jumlah_kamar_tidur, jumlah_kamar_mandi,
                        jumlah_lantai, lebar_jalan_depan, legalitas, daya_listrik, kpr, tahun, sumber
                    ) VALUES (NULL, %s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'dataset_awal')
                    """,
                    (
                        id_kec,
                        float(row["harga"]),
                        int(round(float(row["luas tanah"]))) if pd.notna(row["luas tanah"]) else 0,
                        int(round(float(row["luas bangunan"]))) if pd.notna(row["luas bangunan"]) else 0,
                        int(row["kamar tidur"]) if pd.notna(row["kamar tidur"]) else 1,
                        int(row["kamar mandi"]) if pd.notna(row["kamar mandi"]) else 1,
                        int(row["jumlah lantai"]) if pd.notna(row["jumlah lantai"]) else 1,
                        lj_str,
                        sert_str,
                        daya,
                        kpr_str,
                        int(row["Tahun"]),
                    ),
                )
                inserted += 1

        click.echo(f"Berhasil mengimpor {inserted} baris data rumah awal ke tabel `rumah`.")

    @app.cli.command("migrate-iklan-prediksi")
    def migrate_iklan_prediksi_cmd():
        """Menambahkan kolom harga_prediksi_rf, _xgb, _lgbm dan menyelaraskan daya_listrik NULLable."""
        cols = [
            ("harga_prediksi_rf", "DECIMAL(18, 2) NULL AFTER harga_prediksi"),
            ("harga_prediksi_xgb", "DECIMAL(18, 2) NULL AFTER harga_prediksi_rf"),
            ("harga_prediksi_lgbm", "DECIMAL(18, 2) NULL AFTER harga_prediksi_xgb"),
        ]
        with db_transaction() as (cur, _):
            cur.execute("SHOW COLUMNS FROM iklan")
            col_rows = {r["Field"]: r for r in cur.fetchall()}
            added = []
            for col_name, col_def in cols:
                if col_name not in col_rows:
                    cur.execute(f"ALTER TABLE iklan ADD COLUMN {col_name} {col_def}")
                    added.append(col_name)
            if "daya_listrik" in col_rows and str(col_rows["daya_listrik"].get("Null", "")).upper() == "NO":
                cur.execute("ALTER TABLE iklan MODIFY COLUMN daya_listrik INT NULL")
                added.append("iklan.daya_listrik(NULL)")
            cur.execute("SHOW COLUMNS FROM rumah LIKE 'daya_listrik'")
            r_col = cur.fetchone()
            if r_col and str(r_col.get("Null", "")).upper() == "NO":
                cur.execute("ALTER TABLE rumah MODIFY COLUMN daya_listrik INT NULL")
                added.append("rumah.daya_listrik(NULL)")
        if added:
            click.echo(f"Migrasi berhasil diterapkan: {', '.join(added)}")
        else:
            click.echo("Skema tabel iklan dan rumah sudah sesuai.")
