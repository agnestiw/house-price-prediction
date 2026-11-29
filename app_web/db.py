from contextlib import contextmanager
import mysql.connector
from mysql.connector import Error as MySQLError
from flask import current_app


class DatabaseUnavailableError(RuntimeError):
    """Dilempar ketika koneksi MySQL belum tersedia atau gagal."""


def get_connection(use_database=True):
    cfg = current_app.config
    kwargs = {
        "host": cfg["MYSQL_HOST"],
        "port": cfg["MYSQL_PORT"],
        "user": cfg["MYSQL_USER"],
        "password": cfg["MYSQL_PASSWORD"],
        "charset": "utf8mb4",
        "use_unicode": True,
        "connection_timeout": 5,
    }
    if use_database:
        kwargs["database"] = cfg["MYSQL_DATABASE"]

    try:
        return mysql.connector.connect(**kwargs)
    except MySQLError as exc:
        raise DatabaseUnavailableError(
            f"Tidak dapat terhubung ke MySQL ({cfg['MYSQL_HOST']}:{cfg['MYSQL_PORT']}/"
            f"{cfg['MYSQL_DATABASE']}): {exc}. "
            "Periksa kredensial pada file .env dan pastikan layanan MySQL berjalan."
        ) from exc


@contextmanager
def db_cursor(dictionary=True, commit=False):
    conn = get_connection(use_database=True)
    cur = conn.cursor(dictionary=dictionary)
    try:
        yield cur, conn
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


@contextmanager
def db_transaction(dictionary=True):
    """Menjalankan blok query dalam satu transaksi eksplisit."""
    conn = get_connection(use_database=True)
    conn.autocommit = False
    cur = conn.cursor(dictionary=dictionary)
    try:
        yield cur, conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def check_db_status():
    """Memeriksa status koneksi dan daftar tabel aktual di database."""
    try:
        with db_cursor(dictionary=False) as (cur, _):
            cur.execute("SHOW TABLES")
            tables = [row[0] for row in cur.fetchall()]
            return True, tables, None
    except DatabaseUnavailableError as exc:
        return False, [], str(exc)
    except Exception as exc:
        return False, [], str(exc)


def get_latest_complete_year_data():
    """
    Mengambil tahun terbaru yang memiliki data lengkap untuk seluruh 31 kecamatan
    pada tabel kecamatan & kecamatan_ekonomi.
    Mengembalikan dict: {
        'ok': bool,
        'tahun': int | None,
        'rows': list[dict],
        'total_kecamatan': int,
        'summary_per_tahun': list[dict],
        'message': str | None,
    }
    """
    with db_cursor(dictionary=True) as (cur, _):
        cur.execute("SELECT COUNT(*) AS total FROM kecamatan")
        total_kec = int(cur.fetchone()["total"])

        cur.execute(
            """
            SELECT ke.tahun, COUNT(DISTINCT ke.id_kecamatan) AS jumlah_kecamatan
            FROM kecamatan_ekonomi ke
            GROUP BY ke.tahun
            ORDER BY ke.tahun DESC
            """
        )
        summary = cur.fetchall()

        if total_kec < 31:
            return {
                "ok": False,
                "tahun": None,
                "rows": [],
                "total_kecamatan": total_kec,
                "summary_per_tahun": summary,
                "message": (
                    f"Data master kecamatan belum lengkap ({total_kec}/31 kecamatan). "
                    "Jalankan perintah `flask import-eksternal` atau lengkapi melalui menu Admin — Kelola Data Eksternal."
                ),
            }

        cur.execute(
            """
            SELECT ke.tahun
            FROM kecamatan_ekonomi ke
            GROUP BY ke.tahun
            HAVING COUNT(DISTINCT ke.id_kecamatan) >= 31
            ORDER BY ke.tahun DESC
            LIMIT 1
            """
        )
        row_tahun = cur.fetchone()
        if not row_tahun:
            detail_kurang = ", ".join(
                f"Tahun {s['tahun']}: {s['jumlah_kecamatan']}/31 kecamatan" for s in summary
            ) or "Belum ada data indikator ekonomi untuk tahun mana pun."
            return {
                "ok": False,
                "tahun": None,
                "rows": [],
                "total_kecamatan": total_kec,
                "summary_per_tahun": summary,
                "message": (
                    "Belum tersedia satu tahun yang memiliki data indikator ekonomi lengkap untuk seluruh 31 kecamatan. "
                    f"Cakupan saat ini: {detail_kurang}. Silakan lengkapi di menu Admin — Kelola Data Eksternal."
                ),
            }

        tahun = int(row_tahun["tahun"])
        cur.execute(
            """
            SELECT k.id_kecamatan, k.nama_kecamatan, k.wilayah,
                   ke.tahun, ke.jumlah_penduduk, ke.umk, ke.inflasi, ke.nilai_tanah_zona
            FROM kecamatan k
            JOIN kecamatan_ekonomi ke ON ke.id_kecamatan = k.id_kecamatan
            WHERE ke.tahun = %s
            ORDER BY k.nama_kecamatan ASC
            """,
            (tahun,),
        )
        rows = cur.fetchall()
        return {
            "ok": True,
            "tahun": tahun,
            "rows": rows,
            "total_kecamatan": total_kec,
            "summary_per_tahun": summary,
            "message": None,
        }
