from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)

from auth import current_user, hash_password, login_user, logout_user, verify_password
from db import DatabaseUnavailableError, db_cursor, db_transaction, get_latest_complete_year_data
from helpers import (
    build_wa_link,
    compute_price_diff,
    prediction_store,
    save_uploaded_file,
    validate_house_specs,
)
from ml_service import (
    KPR_CHOICES,
    LEBAR_JALAN_CHOICES,
    SERTIFIKAT_CHOICES,
    model_registry,
)

public_bp = Blueprint("public", __name__)


# ===========================================================================
# HALAMAN 1, 2, 3: PREDIKSI HARGA RUMAH, HASIL, & DETAIL
# ===========================================================================

@public_bp.route("/", methods=["GET", "POST"])
def index():
    model_status = model_registry.status()
    errors = {}
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        specs, errors = validate_house_specs(request.form)
        if not errors and specs is not None:
            try:
                ekonomi_data = get_latest_complete_year_data()
                if not ekonomi_data["ok"]:
                    flash(ekonomi_data["message"], "warning")
                else:
                    hasil = model_registry.predict_all_kecamatan(specs, ekonomi_data["rows"])
                    token = prediction_store.put({
                        "specs": specs,
                        "tahun": ekonomi_data["tahun"],
                        "hasil": hasil,
                    })
                    return redirect(url_for("public.hasil_prediksi", token=token))
            except DatabaseUnavailableError as exc:
                flash(str(exc), "danger")
            except Exception as exc:
                flash(f"Gagal menjalankan prediksi: {exc}", "danger")

    return render_template(
        "public/prediksi.html",
        model_status=model_status,
        errors=errors,
        form_values=form_values,
        sertifikat_choices=SERTIFIKAT_CHOICES,
        kpr_choices=KPR_CHOICES,
        lebar_jalan_choices=LEBAR_JALAN_CHOICES,
    )


@public_bp.route("/hasil-prediksi/<token>")
def hasil_prediksi(token):
    data = prediction_store.get(token)
    if not data:
        flash("Hasil prediksi tidak ditemukan atau sesi telah berakhir. Silakan ulangi prediksi.", "warning")
        return redirect(url_for("public.index"))

    return render_template(
        "public/hasil_prediksi.html",
        token=token,
        specs=data["specs"],
        tahun=data["tahun"],
        hasil=data["hasil"],
    )


@public_bp.route("/hasil-prediksi/<token>/detail")
def detail_hasil_prediksi(token):
    data = prediction_store.get(token)
    if not data:
        flash("Hasil prediksi tidak ditemukan atau sesi telah berakhir. Silakan ulangi prediksi.", "warning")
        return redirect(url_for("public.index"))

    q = (request.args.get("q") or "").strip().lower()
    sort_by = request.args.get("sort", "kecamatan")
    order = request.args.get("order", "asc")

    rows = list(data["hasil"]["rows"])
    if q:
        rows = [
            r for r in rows
            if q in r["kecamatan"].lower() or q in r["wilayah"].lower()
        ]

    valid_sort = {"kecamatan", "wilayah", "random_forest", "xgboost", "lightgbm"}
    if sort_by not in valid_sort:
        sort_by = "kecamatan"
    reverse = order == "desc"
    rows.sort(
        key=lambda r: r[sort_by].lower() if isinstance(r[sort_by], str) else float(r[sort_by]),
        reverse=reverse,
    )

    return render_template(
        "public/detail_prediksi.html",
        token=token,
        specs=data["specs"],
        tahun=data["tahun"],
        rows=rows,
        q=request.args.get("q", ""),
        sort_by=sort_by,
        order=order,
    )


# ===========================================================================
# HALAMAN 4: TREN HARGA
# ===========================================================================

@public_bp.route("/tren-harga")
def tren_harga():
    selected_kec_id = request.args.get("id_kecamatan", type=int)
    kecamatans = []
    trend_series = []
    summary_years = []
    table_rows = []
    years = [2024, 2025, 2026]
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
            kecamatans = cur.fetchall()

            cur.execute("SELECT DISTINCT tahun FROM rumah ORDER BY tahun ASC")
            observed_years = [int(r["tahun"]) for r in cur.fetchall()]
            years = sorted(set([2024, 2025, 2026] + observed_years))

            # Ambil seluruh harga per kecamatan dan tahun untuk menghitung median eksak
            cur.execute(
                """
                SELECT r.id_kecamatan, k.nama_kecamatan, k.wilayah, r.tahun, r.harga_rumah
                FROM rumah r
                JOIN kecamatan k ON k.id_kecamatan = r.id_kecamatan
                ORDER BY r.tahun ASC, r.harga_rumah ASC
                """
            )
            all_rows = cur.fetchall()

        import statistics

        # Ringkasan keseluruhan per tahun
        by_year = {}
        by_kec_year = {}
        for row in all_rows:
            t = int(row["tahun"])
            kid = int(row["id_kecamatan"])
            h = float(row["harga_rumah"])
            by_year.setdefault(t, []).append(h)
            by_kec_year.setdefault((kid, t), []).append(h)

        for t in years:
            vals = by_year.get(t, [])
            summary_years.append({
                "tahun": t,
                "jumlah": len(vals),
                "median": statistics.median(vals) if vals else None,
            })

        # Grafik untuk kecamatan terpilih (atau keseluruhan Surabaya jika belum dipilih)
        for t in years:
            if selected_kec_id:
                vals = by_kec_year.get((selected_kec_id, t), [])
            else:
                vals = by_year.get(t, [])
            trend_series.append({
                "tahun": t,
                "jumlah": len(vals),
                "median": statistics.median(vals) if vals else None,
            })

        # Tabel median per kecamatan
        for k in kecamatans:
            kid = int(k["id_kecamatan"])
            per_t = {}
            for t in years:
                vals = by_kec_year.get((kid, t), [])
                per_t[t] = statistics.median(vals) if vals else None
            table_rows.append({
                "id_kecamatan": kid,
                "kecamatan": k["nama_kecamatan"],
                "wilayah": k["wilayah"],
                "medians": per_t,
            })
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    selected_kec_name = "Seluruh Kota Surabaya"
    if selected_kec_id:
        for k in kecamatans:
            if int(k["id_kecamatan"]) == selected_kec_id:
                selected_kec_name = f"Kecamatan {k['nama_kecamatan']} ({k['wilayah']})"
                break

    return render_template(
        "public/tren_harga.html",
        kecamatans=kecamatans,
        selected_kec_id=selected_kec_id,
        selected_kec_name=selected_kec_name,
        years=years,
        trend_series=trend_series,
        summary_years=summary_years,
        table_rows=table_rows,
        db_error=db_error,
    )


# ===========================================================================
# HALAMAN 5: CARI RUMAH
# ===========================================================================

@public_bp.route("/cari-rumah")
def cari_rumah():
    filters = {
        "q": (request.args.get("q") or "").strip(),
        "id_kecamatan": request.args.get("id_kecamatan", type=int),
        "harga_min": request.args.get("harga_min", type=float),
        "harga_max": request.args.get("harga_max", type=float),
        "lt_min": request.args.get("lt_min", type=float),
        "lb_min": request.args.get("lb_min", type=float),
        "kamar_min": request.args.get("kamar_min", type=int),
        "legalitas": (request.args.get("legalitas") or "").strip(),
        "kpr": (request.args.get("kpr") or "").strip(),
        "status_penjualan": (request.args.get("status_penjualan") or "tersedia").strip(),
    }

    kecamatans = []
    listings = []
    db_error = None

    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute("SELECT id_kecamatan, nama_kecamatan, wilayah FROM kecamatan ORDER BY nama_kecamatan")
            kecamatans = cur.fetchall()

            sql = """
                SELECT i.*, k.nama_kecamatan, k.wilayah,
                       p.nama AS nama_penjual,
                       a.nama AS nama_agen, a.nama_perusahaan,
                       (SELECT fi.path_foto FROM foto_iklan fi WHERE fi.id_iklan = i.id_iklan ORDER BY fi.id_foto ASC LIMIT 1) AS foto_utama
                FROM iklan i
                JOIN kecamatan k ON k.id_kecamatan = i.id_kecamatan
                LEFT JOIN penjual p ON p.id_penjual = i.id_penjual
                LEFT JOIN agen_properti a ON a.id_agen = i.id_agen
                WHERE i.status_verifikasi = 'disetujui'
            """
            params = []

            if filters["status_penjualan"] in {"tersedia", "terjual"}:
                sql += " AND i.status_penjualan = %s"
                params.append(filters["status_penjualan"])
            if filters["q"]:
                sql += " AND (i.judul LIKE %s OR i.deskripsi LIKE %s OR k.nama_kecamatan LIKE %s)"
                like_q = f"%{filters['q']}%"
                params.extend([like_q, like_q, like_q])
            if filters["id_kecamatan"]:
                sql += " AND i.id_kecamatan = %s"
                params.append(filters["id_kecamatan"])
            if filters["harga_min"] is not None:
                sql += " AND i.harga_iklan >= %s"
                params.append(filters["harga_min"])
            if filters["harga_max"] is not None:
                sql += " AND i.harga_iklan <= %s"
                params.append(filters["harga_max"])
            if filters["lt_min"] is not None:
                sql += " AND i.luas_tanah >= %s"
                params.append(filters["lt_min"])
            if filters["lb_min"] is not None:
                sql += " AND i.luas_bangunan >= %s"
                params.append(filters["lb_min"])
            if filters["kamar_min"] is not None:
                sql += " AND i.jumlah_kamar_tidur >= %s"
                params.append(filters["kamar_min"])
            if filters["legalitas"]:
                sql += " AND i.legalitas = %s"
                params.append(filters["legalitas"])
            if filters["kpr"]:
                sql += " AND i.kpr = %s"
                params.append(filters["kpr"])

            sql += " ORDER BY i.tanggal_tayang DESC, i.tanggal_iklan DESC"
            cur.execute(sql, tuple(params))
            listings = cur.fetchall()

            for item in listings:
                item["diff"] = compute_price_diff(
                    float(item["harga_iklan"]),
                    float(item["harga_prediksi"]),
                    current_app.config["THRESHOLD_SELISIH_PERSEN"],
                )
    except DatabaseUnavailableError as exc:
        db_error = str(exc)

    return render_template(
        "public/cari_rumah.html",
        kecamatans=kecamatans,
        listings=listings,
        filters=filters,
        sertifikat_choices=SERTIFIKAT_CHOICES,
        kpr_choices=KPR_CHOICES,
        db_error=db_error,
    )


# ===========================================================================
# HALAMAN 6: DETAIL IKLAN
# ===========================================================================

@public_bp.route("/iklan/<int:id_iklan>")
def detail_iklan(id_iklan):
    try:
        with db_cursor(dictionary=True) as (cur, _):
            cur.execute(
                """
                SELECT i.*, k.nama_kecamatan, k.wilayah,
                       p.nama AS nama_penjual, p.no_hp AS hp_penjual,
                       a.nama AS nama_agen, a.no_hp AS hp_agen, a.nama_perusahaan
                FROM iklan i
                JOIN kecamatan k ON k.id_kecamatan = i.id_kecamatan
                LEFT JOIN penjual p ON p.id_penjual = i.id_penjual
                LEFT JOIN agen_properti a ON a.id_agen = i.id_agen
                WHERE i.id_iklan = %s
                """,
                (id_iklan,),
            )
            iklan = cur.fetchone()
            if not iklan:
                abort(404)

            user = current_user()
            is_approved = iklan["status_verifikasi"] == "disetujui"
            is_owner = bool(
                user
                and (
                    (user["role"] == "penjual" and iklan["id_penjual"] == user["id"])
                    or (user["role"] == "agen" and iklan["id_agen"] == user["id"])
                )
            )
            is_admin = bool(user and user["role"] == "admin")

            if not (is_approved or is_owner or is_admin):
                flash("Iklan ini belum tayang atau tidak tersedia untuk publik.", "warning")
                return redirect(url_for("public.cari_rumah"))

            cur.execute("SELECT path_foto FROM foto_iklan WHERE id_iklan = %s ORDER BY id_foto ASC", (id_iklan,))
            fotos = [r["path_foto"] for r in cur.fetchall()]
    except DatabaseUnavailableError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("public.cari_rumah"))

    no_hp = iklan["hp_agen"] if iklan["id_agen"] else iklan["hp_penjual"]
    pemasang_nama = iklan["nama_agen"] if iklan["id_agen"] else iklan["nama_penjual"]
    jenis_pemasang = (
        f"Agen Properti ({iklan['nama_perusahaan']})"
        if iklan["id_agen"]
        else "Penjual Perorangan"
    )
    diff = compute_price_diff(
        float(iklan["harga_iklan"]),
        float(iklan["harga_prediksi"]),
        current_app.config["THRESHOLD_SELISIH_PERSEN"],
    )
    wa_link = build_wa_link(no_hp, iklan["judul"])

    return render_template(
        "public/detail_iklan.html",
        iklan=iklan,
        fotos=fotos,
        no_hp=no_hp,
        pemasang_nama=pemasang_nama,
        jenis_pemasang=jenis_pemasang,
        diff=diff,
        wa_link=wa_link,
        is_approved=is_approved,
    )


# ===========================================================================
# HALAMAN 7: LOGIN & LOGOUT
# ===========================================================================

@public_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        peran = (request.form.get("peran") or "auto").strip()
        next_url = request.form.get("next") or ""

        if not email or not password:
            flash("Email dan password wajib diisi.", "danger")
            return render_template("public/login.html", email=email, peran=peran, next_url=next_url)

        try:
            candidates = []
            with db_cursor(dictionary=True) as (cur, _):
                if peran in ("auto", "admin"):
                    cur.execute("SELECT id_admin AS id, nama, email, password FROM admin WHERE email = %s", (email,))
                    row = cur.fetchone()
                    if row:
                        candidates.append(("admin", row))
                if peran in ("auto", "penjual"):
                    cur.execute("SELECT id_penjual AS id, nama, email, password FROM penjual WHERE email = %s", (email,))
                    row = cur.fetchone()
                    if row:
                        candidates.append(("penjual", row))
                if peran in ("auto", "agen"):
                    cur.execute(
                        "SELECT id_agen AS id, nama, email, password, status_verifikasi, catatan_verifikasi FROM agen_properti WHERE email = %s",
                        (email,),
                    )
                    row = cur.fetchone()
                    if row:
                        candidates.append(("agen", row))
        except DatabaseUnavailableError as exc:
            flash(str(exc), "danger")
            return render_template("public/login.html", email=email, peran=peran, next_url=next_url)

        if not candidates:
            flash("Email atau password salah.", "danger")
            return render_template("public/login.html", email=email, peran=peran, next_url=next_url)

        if peran == "auto" and len(candidates) > 1:
            flash(
                "Email ini terdaftar pada lebih dari satu peran. Silakan pilih peran Anda secara spesifik untuk login.",
                "warning",
            )
            return render_template("public/login.html", email=email, peran="auto", next_url=next_url)

        role_found, user_row = candidates[0]
        if not verify_password(user_row["password"], password):
            flash("Email atau password salah.", "danger")
            return render_template("public/login.html", email=email, peran=peran, next_url=next_url)

        if role_found == "agen":
            st = user_row["status_verifikasi"]
            if st == "menunggu":
                flash("Akun agen Anda sedang menunggu verifikasi admin. Anda dapat login setelah disetujui.", "warning")
                return render_template("public/login.html", email=email, peran=peran, next_url=next_url)
            if st == "ditolak":
                catatan = user_row.get("catatan_verifikasi") or "-"
                flash(f"Pengajuan akun agen Anda ditolak. Catatan admin: {catatan}", "danger")
                return render_template("public/login.html", email=email, peran=peran, next_url=next_url)

        login_user(user_row["id"], role_found, user_row["nama"], user_row["email"])
        flash(f"Selamat datang, {user_row['nama']}.", "success")

        if next_url and next_url.startswith("/"):
            return redirect(next_url)
        if role_found == "admin":
            return redirect(url_for("admin.verifikasi_iklan"))
        return redirect(url_for("seller.kelola_iklan"))

    return render_template(
        "public/login.html",
        email="",
        peran="auto",
        next_url=request.args.get("next", ""),
    )


@public_bp.route("/logout", methods=["POST"])
def logout():
    logout_user()
    flash("Anda telah keluar dari akun.", "info")
    return redirect(url_for("public.index"))


# ===========================================================================
# HALAMAN 8: REGISTRASI PENJUAL / AGEN
# ===========================================================================

@public_bp.route("/daftar", methods=["GET", "POST"])
def daftar():
    form_values = {}
    if request.method == "POST":
        form_values = request.form.to_dict()
        peran = (request.form.get("peran") or "penjual").strip()
        nama = (request.form.get("nama") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        no_hp = (request.form.get("no_hp") or "").strip()
        password = request.form.get("password") or ""
        konfirmasi = request.form.get("konfirmasi_password") or ""

        if peran not in {"penjual", "agen"}:
            flash("Pilih peran pendaftaran yang valid.", "danger")
            return render_template("public/daftar.html", form_values=form_values)

        if not nama or not email or not no_hp or len(password) < 6:
            flash("Lengkapi nama, email, nomor HP, dan password minimal 6 karakter.", "danger")
            return render_template("public/daftar.html", form_values=form_values)

        if password != konfirmasi:
            flash("Konfirmasi password tidak cocok.", "danger")
            return render_template("public/daftar.html", form_values=form_values)

        try:
            with db_transaction() as (cur, _):
                if peran == "penjual":
                    cur.execute("SELECT id_penjual FROM penjual WHERE email = %s", (email,))
                    if cur.fetchone():
                        flash("Email sudah terdaftar sebagai penjual.", "warning")
                        return render_template("public/daftar.html", form_values=form_values)
                    cur.execute(
                        "INSERT INTO penjual (nama, email, password, no_hp) VALUES (%s, %s, %s, %s)",
                        (nama, email, hash_password(password), no_hp),
                    )
                    flash("Registrasi penjual berhasil! Silakan login.", "success")
                    return redirect(url_for("public.login", peran="penjual"))

                # Registrasi Agen Properti
                nama_perusahaan = (request.form.get("nama_perusahaan") or "").strip()
                if not nama_perusahaan:
                    flash("Nama perusahaan wajib diisi untuk pendaftaran agen properti.", "danger")
                    return render_template("public/daftar.html", form_values=form_values)

                cur.execute("SELECT id_agen FROM agen_properti WHERE email = %s", (email,))
                if cur.fetchone():
                    flash("Email sudah terdaftar sebagai agen properti.", "warning")
                    return render_template("public/daftar.html", form_values=form_values)

                ktp_file = request.files.get("foto_ktp")
                lisensi_file = request.files.get("foto_lisensi")
                if not ktp_file or not ktp_file.filename or not lisensi_file or not lisensi_file.filename:
                    flash("Agen wajib mengunggah foto KTP dan kartu nama/lisensi.", "danger")
                    return render_template("public/daftar.html", form_values=form_values)

                private_dir = current_app.config["PRIVATE_DOCS_DIR"]
                allowed_docs = current_app.config["ALLOWED_DOC_EXTENSIONS"]
                ktp_name = save_uploaded_file(ktp_file, private_dir, allowed_docs, prefix="ktp_")
                lisensi_name = save_uploaded_file(lisensi_file, private_dir, allowed_docs, prefix="lis_")

                cur.execute(
                    """
                    INSERT INTO agen_properti
                      (nama, email, password, no_hp, nama_perusahaan, foto_ktp, foto_lisensi, status_verifikasi)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'menunggu')
                    """,
                    (nama, email, hash_password(password), no_hp, nama_perusahaan, ktp_name, lisensi_name),
                )

            flash(
                "Registrasi agen berhasil! Akun Anda berstatus menunggu verifikasi admin.",
                "success",
            )
            return redirect(url_for("public.login", peran="agen"))
        except ValueError as exc:
            flash(str(exc), "danger")
        except DatabaseUnavailableError as exc:
            flash(str(exc), "danger")

    return render_template("public/daftar.html", form_values=form_values)
