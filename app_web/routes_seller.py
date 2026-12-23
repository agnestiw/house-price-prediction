from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from auth import current_user, login_required
from db import DatabaseUnavailableError, db_cursor, db_transaction, get_latest_complete_year_data
from helpers import (
    compute_price_diff,
    format_rupiah,
    save_uploaded_file,
    validate_house_specs,
)
from ml_service import (
    KPR_CHOICES,
    LEBAR_JALAN_CHOICES,
    SERTIFIKAT_CHOICES,
    model_registry,
)

seller_bp = Blueprint("seller", __name__)


def _get_kecamatan_ekonomi_row(id_kecamatan: int):
    ekonomi = get_latest_complete_year_data()
    if not ekonomi["ok"]:
        raise RuntimeError(ekonomi["message"])
    for row in ekonomi["rows"]:
        if int(row["id_kecamatan"]) == int(id_kecamatan):
            return row, ekonomi["tahun"]
    raise RuntimeError("Data indikator ekonomi untuk kecamatan yang dipilih tidak ditemukan.")


def _ownership_where(user: dict) -> tuple[str, int]:
    if user["role"] == "penjual":
        return "id_penjual = %s", user["id"]
    return "id_agen = %s", user["id"]


@seller_bp.route("/api/rekomendasi-harga", methods=["POST"])
@login_required(["penjual", "agen"])
def api_rekomendasi_harga():
    id_kec = request.form.get("id_kecamatan", type=int)
    if not id_kec:
        return jsonify({"ok": False, "error": "Pilih kecamatan terlebih dahulu."}), 400

    specs, errors = validate_house_specs(request.form)
    if errors or specs is None:
        return jsonify({"ok": False, "errors": errors, "error": "Periksa isian spesifikasi rumah."}), 400

    try:
        kec_row, tahun = _get_kecamatan_ekonomi_row(id_kec)
        ref_key = current_app.config["REFERENCE_MODEL"]
        pred = model_registry.predict_single_kecamatan_all(specs, kec_row, reference_key=ref_key)
        harga_prediksi = pred["reference"]
        harga_iklan = request.form.get("harga_iklan", type=float)
        diff = None
        if harga_iklan and harga_iklan > 0:
            diff = compute_price_diff(
                harga_iklan,
                harga_prediksi,
                current_app.config["THRESHOLD_SELISIH_PERSEN"],
            )
        return jsonify({
            "ok": True,
            "harga_prediksi": harga_prediksi,
            "harga_prediksi_fmt": format_rupiah(harga_prediksi),
            "random_forest_fmt": format_rupiah(pred["random_forest"]),
            "xgboost_fmt": format_rupiah(pred["xgboost"]),
            "lightgbm_fmt": format_rupiah(pred["lightgbm"]),
            "average_fmt": format_rupiah(pred["average"]),
            "min_fmt": format_rupiah(pred["min"]),
            "max_fmt": format_rupiah(pred["max"]),
            "tahun": tahun,
            "kecamatan": kec_row["nama_kecamatan"],
            "model": pred["reference_key"],
            "diff": diff,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@seller_bp.route("/pasang-iklan", methods=["GET", "POST"])
@login_required(["penjual", "agen"])
def pasang_iklan():
    user = current_user()
    errors = {}
    form_values = {}
    kecamatans = []
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
            kecamatans = cur.fetchall()
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    all_eval_metrics = model_registry.get_eval_metrics()
    eval_metrics = all_eval_metrics.get("lightgbm") or next(iter(all_eval_metrics.values()), None)

    if request.method == "POST":
        form_values = request.form.to_dict()
        judul_iklan = (request.form.get("judul") or "").strip()
        deskripsi = (request.form.get("deskripsi") or "").strip()
        id_kecamatan = request.form.get("id_kecamatan", type=int)
        harga_iklan = request.form.get("harga_iklan", type=float)

        if not judul_iklan:
            errors["judul"] = "Judul iklan wajib diisi."
        if not deskripsi:
            errors["deskripsi"] = "Deskripsi rumah wajib diisi."
        if not id_kecamatan:
            errors["id_kecamatan"] = "Pilih kecamatan rumah."
        if not harga_iklan or harga_iklan <= 0:
            errors["harga_iklan"] = "Masukkan harga iklan yang valid (> 0)."

        komisi_persen = None
        if user["role"] == "agen":
            try:
                komisi_persen = float(request.form.get("komisi_persen", ""))
                if komisi_persen < 2.0 or komisi_persen > 5.0:
                    errors["komisi_persen"] = "Komisi agen harus antara 2,00% dan 5,00%."
            except ValueError:
                errors["komisi_persen"] = "Masukkan persentase komisi yang valid (2,00 – 5,00)."

        specs, spec_errors = validate_house_specs(request.form)
        errors.update(spec_errors)

        if not errors and specs is not None:
            try:
                kec_row, _ = _get_kecamatan_ekonomi_row(id_kecamatan)
                ref_key = current_app.config["REFERENCE_MODEL"]
                pred = model_registry.predict_single_kecamatan_all(specs, kec_row, reference_key=ref_key)
                harga_prediksi = pred["reference"]

                fotos = request.files.getlist("foto")
                saved_fotos = []
                for f in fotos:
                    if f and f.filename:
                        fname = save_uploaded_file(
                            f,
                            current_app.config["PUBLIC_UPLOAD_DIR"],
                            current_app.config["ALLOWED_IMAGE_EXTENSIONS"],
                            prefix="iklan_",
                        )
                        if fname:
                            saved_fotos.append(fname)

                id_penjual = user["id"] if user["role"] == "penjual" else None
                id_agen = user["id"] if user["role"] == "agen" else None

                with db_transaction() as (cur, _):
                    cur.execute(
                        """
                        INSERT INTO iklan (
                            id_kecamatan, id_penjual, id_agen, id_admin, judul, deskripsi,
                            luas_tanah, luas_bangunan, jumlah_kamar_tidur, jumlah_kamar_mandi,
                            jumlah_lantai, lebar_jalan_depan, legalitas, daya_listrik, kpr,
                            harga_iklan, komisi_persen, harga_prediksi,
                            harga_prediksi_rf, harga_prediksi_xgb, harga_prediksi_lgbm,
                            status_verifikasi, status_penjualan
                        ) VALUES (%s, %s, %s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'menunggu', 'tersedia')
                        """,
                        (
                            id_kecamatan, id_penjual, id_agen, judul_iklan, deskripsi,
                            round(specs["luas_tanah"]), round(specs["luas_bangunan"]),
                            specs["jumlah_kamar_tidur"], specs["jumlah_kamar_mandi"],
                            specs["jumlah_lantai"], specs["lebar_jalan_depan"],
                            specs["legalitas"], specs["daya_listrik"], specs["kpr"],
                            harga_iklan, komisi_persen, harga_prediksi,
                            pred["random_forest"], pred["xgboost"], pred["lightgbm"],
                        ),
                    )
                    id_iklan = cur.lastrowid

                    for fname in saved_fotos:
                        cur.execute(
                            "INSERT INTO foto_iklan (id_iklan, path_foto) VALUES (%s, %s)",
                            (id_iklan, fname),
                        )

                    cur.execute(
                        """
                        INSERT INTO riwayat_iklan (id_iklan, aktivitas, harga, status, keterangan)
                        VALUES (%s, 'Pasang Iklan', %s, 'menunggu', %s)
                        """,
                        (id_iklan, harga_iklan, f"Diajukan oleh {user['role']} ({user['nama']})."),
                    )

                flash("Iklan berhasil disimpan dan masuk antrean verifikasi admin.", "success")
                return redirect(url_for("seller.kelola_iklan"))
            except Exception as exc:
                flash(f"Gagal menyimpan iklan: {exc}", "danger")

    return render_template(
        "seller/pasang_iklan.html",
        user=user,
        kecamatans=kecamatans,
        errors=errors,
        form_values=form_values,
        sertifikat_choices=SERTIFIKAT_CHOICES,
        kpr_choices=KPR_CHOICES,
        lebar_jalan_choices=LEBAR_JALAN_CHOICES,
        all_eval_metrics=all_eval_metrics,
        eval_metrics=eval_metrics,
        ref_model=current_app.config["REFERENCE_MODEL"],
        db_error=db_error,
    )


@seller_bp.route("/kelola-iklan")
@login_required(["penjual", "agen"])
def kelola_iklan():
    user = current_user()
    col_where, uid = _ownership_where(user)
    listings = []
    counts = {"total": 0, "menunggu": 0, "disetujui": 0, "ditolak": 0, "terjual": 0}
    histories = {}
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute(
                f"""
                SELECT i.*, k.nama_kecamatan, k.wilayah,
                       (SELECT r.keterangan FROM riwayat_iklan r
                        WHERE r.id_iklan = i.id_iklan AND r.status = 'ditolak'
                        ORDER BY r.tanggal DESC LIMIT 1) AS catatan_penolakan
                FROM iklan i
                JOIN kecamatan k ON k.id_kecamatan = i.id_kecamatan
                WHERE i.{col_where}
                ORDER BY i.tanggal_iklan DESC
                """,
                (uid,),
            )
            listings = cur.fetchall()
            counts["total"] = len(listings)
            for item in listings:
                st = item["status_verifikasi"]
                if st in counts:
                    counts[st] += 1
                if item["status_penjualan"] == "terjual":
                    counts["terjual"] += 1

            if listings:
                ids = [item["id_iklan"] for item in listings]
                placeholders = ",".join(["%s"] * len(ids))
                cur.execute(
                    f"SELECT * FROM riwayat_iklan WHERE id_iklan IN ({placeholders}) ORDER BY tanggal DESC",
                    tuple(ids),
                )
                for h in cur.fetchall():
                    histories.setdefault(h["id_iklan"], []).append(h)
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "seller/kelola_iklan.html",
        user=user,
        listings=listings,
        counts=counts,
        histories=histories,
        db_error=db_error,
    )


@seller_bp.route("/kelola-iklan/<int:id_iklan>/edit", methods=["GET", "POST"])
@login_required(["penjual", "agen"])
def edit_iklan(id_iklan):
    user = current_user()
    col_where, uid = _ownership_where(user)
    errors = {}

    with db_cursor(dictionary=True) as (cur, _):
        cur.execute(f"SELECT * FROM iklan WHERE id_iklan = %s AND {col_where}", (id_iklan, uid))
        iklan = cur.fetchone()
        if not iklan:
            abort(404)
        cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
        kecamatans = cur.fetchall()
        cur.execute("SELECT id_foto, path_foto FROM foto_iklan WHERE id_iklan = %s", (id_iklan,))
        fotos = cur.fetchall()

    if request.method == "POST":
        judul_iklan = (request.form.get("judul") or "").strip()
        deskripsi = (request.form.get("deskripsi") or "").strip()
        id_kecamatan = request.form.get("id_kecamatan", type=int)
        harga_iklan = request.form.get("harga_iklan", type=float)

        if not judul_iklan:
            errors["judul"] = "Judul iklan wajib diisi."
        if not deskripsi:
            errors["deskripsi"] = "Deskripsi wajib diisi."
        if not id_kecamatan:
            errors["id_kecamatan"] = "Pilih kecamatan."
        if not harga_iklan or harga_iklan <= 0:
            errors["harga_iklan"] = "Harga iklan harus > 0."

        komisi_persen = None
        if user["role"] == "agen":
            try:
                komisi_persen = float(request.form.get("komisi_persen", ""))
                if komisi_persen < 2.0 or komisi_persen > 5.0:
                    errors["komisi_persen"] = "Komisi agen harus antara 2,00% dan 5,00%."
            except ValueError:
                errors["komisi_persen"] = "Komisi harus angka 2,00 – 5,00."

        specs, spec_errors = validate_house_specs(request.form)
        errors.update(spec_errors)

        if not errors and specs is not None:
            try:
                kec_row, _ = _get_kecamatan_ekonomi_row(id_kecamatan)
                ref_key = current_app.config["REFERENCE_MODEL"]
                pred = model_registry.predict_single_kecamatan_all(specs, kec_row, reference_key=ref_key)
                harga_prediksi = pred["reference"]

                saved_fotos = []
                for f in request.files.getlist("foto"):
                    if f and f.filename:
                        fname = save_uploaded_file(
                            f,
                            current_app.config["PUBLIC_UPLOAD_DIR"],
                            current_app.config["ALLOWED_IMAGE_EXTENSIONS"],
                            prefix="iklan_",
                        )
                        if fname:
                            saved_fotos.append(fname)

                with db_transaction() as (cur, _):
                    cur.execute(
                        """
                        UPDATE iklan SET
                            id_kecamatan = %s, judul = %s, deskripsi = %s,
                            luas_tanah = %s, luas_bangunan = %s,
                            jumlah_kamar_tidur = %s, jumlah_kamar_mandi = %s,
                            jumlah_lantai = %s, lebar_jalan_depan = %s,
                            legalitas = %s, daya_listrik = %s, kpr = %s,
                            harga_iklan = %s, komisi_persen = %s, harga_prediksi = %s,
                            harga_prediksi_rf = %s, harga_prediksi_xgb = %s, harga_prediksi_lgbm = %s,
                            status_verifikasi = 'menunggu', tanggal_tayang = NULL
                        WHERE id_iklan = %s AND """ + col_where,
                        (
                            id_kecamatan, judul_iklan, deskripsi,
                            round(specs["luas_tanah"]), round(specs["luas_bangunan"]),
                            specs["jumlah_kamar_tidur"], specs["jumlah_kamar_mandi"],
                            specs["jumlah_lantai"], specs["lebar_jalan_depan"],
                            specs["legalitas"], specs["daya_listrik"], specs["kpr"],
                            harga_iklan, komisi_persen, harga_prediksi,
                            pred["random_forest"], pred["xgboost"], pred["lightgbm"],
                            id_iklan, uid,
                        ),
                    )
                    for fname in saved_fotos:
                        cur.execute(
                            "INSERT INTO foto_iklan (id_iklan, path_foto) VALUES (%s, %s)",
                            (id_iklan, fname),
                        )
                    cur.execute(
                        """
                        INSERT INTO riwayat_iklan (id_iklan, aktivitas, harga, status, keterangan)
                        VALUES (%s, 'Edit Iklan', %s, 'menunggu', 'Perubahan iklan; acuan dihitung ulang dan dikembalikan ke antrean verifikasi.')
                        """,
                        (id_iklan, harga_iklan),
                    )
                flash("Iklan diperbarui, harga acuan dihitung ulang, dan masuk antrean verifikasi.", "success")
                return redirect(url_for("seller.kelola_iklan"))
            except Exception as exc:
                flash(f"Gagal memperbarui iklan: {exc}", "danger")

    return render_template(
        "seller/edit_iklan.html",
        user=user,
        iklan=iklan,
        kecamatans=kecamatans,
        fotos=fotos,
        errors=errors,
        sertifikat_choices=SERTIFIKAT_CHOICES,
        kpr_choices=KPR_CHOICES,
        lebar_jalan_choices=LEBAR_JALAN_CHOICES,
    )


@seller_bp.route("/kelola-iklan/<int:id_iklan>/terjual", methods=["POST"])
@login_required(["penjual", "agen"])
def tandai_terjual(id_iklan):
    user = current_user()
    col_where, uid = _ownership_where(user)

    harga_terjual_in = request.form.get("harga_terjual", type=float)

    with db_transaction() as (cur, _):
        cur.execute(f"SELECT id_iklan, harga_iklan, status_verifikasi FROM iklan WHERE id_iklan = %s AND {col_where}", (id_iklan, uid))
        row = cur.fetchone()
        if not row:
            abort(404)
        harga_final = harga_terjual_in if (harga_terjual_in and harga_terjual_in > 0) else float(row["harga_iklan"])
        cur.execute(
            f"""
            UPDATE iklan
            SET status_penjualan = 'terjual',
                tanggal_terjual = NOW(),
                harga_terjual = %s
            WHERE id_iklan = %s AND {col_where}
            """,
            (harga_final, id_iklan, uid),
        )
        cur.execute(
            """
            INSERT INTO riwayat_iklan (id_iklan, aktivitas, harga, status, keterangan)
            VALUES (%s, 'Tandai Terjual', %s, %s, 'Pemasang menandai properti telah terjual.')
            """,
            (id_iklan, harga_final, row["status_verifikasi"]),
        )
    flash("Status penjualan iklan diperbarui menjadi Terjual.", "success")
    return redirect(url_for("seller.kelola_iklan"))


@seller_bp.route("/kelola-iklan/<int:id_iklan>/hapus", methods=["POST"])
@login_required(["penjual", "agen"])
def hapus_iklan(id_iklan):
    user = current_user()
    col_where, uid = _ownership_where(user)

    with db_transaction() as (cur, _):
        cur.execute(f"DELETE FROM iklan WHERE id_iklan = %s AND {col_where}", (id_iklan, uid))
        if cur.rowcount == 0:
            abort(404)
    flash("Iklan berhasil dihapus.", "info")
    return redirect(url_for("seller.kelola_iklan"))
