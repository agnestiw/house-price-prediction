import os
from pathlib import Path
from flask import Flask, render_template

from auth import current_user, get_csrf_token, validate_csrf
from cli import register_cli
from config import Config
from helpers import format_rupiah, format_singkat_rupiah
from ml_service import model_registry
from routes_admin import admin_bp
from routes_public import public_bp
from routes_seller import seller_bp


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    # Pastikan direktori upload & instance ada
    Path(app.config["PUBLIC_UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["PRIVATE_DOCS_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["CANDIDATE_MODEL_DIR"]).mkdir(parents=True, exist_ok=True)

    # Muat model sekali per proses aplikasi
    model_registry.init_app(app)

    # Register blueprints & CLI
    app.register_blueprint(public_bp)
    app.register_blueprint(seller_bp)
    app.register_blueprint(admin_bp)
    register_cli(app)

    # CSRF protection untuk semua request mutasi
    app.before_request(validate_csrf)

    # Template context & filters
    app.jinja_env.filters["rupiah"] = format_rupiah
    app.jinja_env.filters["rupiah_singkat"] = format_singkat_rupiah

    @app.context_processor
    def inject_globals():
        return {
            "current_user": current_user(),
            "csrf_token": get_csrf_token,
            "threshold_persen": app.config["THRESHOLD_SELISIH_PERSEN"],
        }

    @app.errorhandler(404)
    def not_found(e):
        return render_template("error.html", code=404, message="Halaman atau data tidak ditemukan."), 404

    @app.errorhandler(400)
    def bad_request(e):
        return render_template("error.html", code=400, message=getattr(e, "description", "Permintaan tidak valid.")), 400

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "1") == "1",
    )
