import hmac
import secrets
from functools import wraps
from flask import abort, flash, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


def hash_password(raw_password: str) -> str:
    return generate_password_hash(raw_password)


def verify_password(hashed_password: str, raw_password: str) -> bool:
    if not hashed_password or not raw_password:
        return False
    return check_password_hash(hashed_password, raw_password)


def get_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf():
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        expected = session.get("_csrf_token")
        provided = (
            request.form.get("csrf_token")
            or request.headers.get("X-CSRFToken")
        )
        if not expected or not provided or not hmac.compare_digest(str(expected), str(provided)):
            abort(400, description="Token keamanan (CSRF) tidak valid atau kedaluwarsa. Muat ulang halaman dan coba lagi.")


def current_user():
    user_id = session.get("user_id")
    role = session.get("user_role")
    if not user_id or not role:
        return None
    return {
        "id": user_id,
        "role": role,
        "nama": session.get("user_nama", ""),
        "email": session.get("user_email", ""),
    }


def login_user(user_id: int, role: str, nama: str, email: str):
    session.clear()
    session["user_id"] = int(user_id)
    session["user_role"] = role
    session["user_nama"] = nama
    session["user_email"] = email
    session["_csrf_token"] = secrets.token_urlsafe(32)


def logout_user():
    session.clear()


def login_required(roles=None):
    if isinstance(roles, str):
        allowed = {roles}
    elif roles is not None:
        allowed = set(roles)
    else:
        allowed = None

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = current_user()
            if not user:
                flash("Silakan login terlebih dahulu untuk mengakses halaman ini.", "warning")
                return redirect(url_for("public.login", next=request.path))
            if allowed and user["role"] not in allowed:
                flash("Anda tidak memiliki hak akses ke halaman tersebut.", "danger")
                return redirect(url_for("public.index"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator
