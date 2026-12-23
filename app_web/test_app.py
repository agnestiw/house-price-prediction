import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import create_app
from helpers import compute_price_diff
from ml_service import model_registry


class TestAppAndModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()

    def test_models_loaded_and_ready(self):
        st = model_registry.status()
        self.assertTrue(st["ready"], f"Model belum siap: {st['errors']}")
        self.assertEqual(set(st["loaded"]), {"random_forest", "xgboost", "lightgbm"})

    def test_predict_all_31_kecamatan_from_real_eksternal(self):
        ekst_path = Path(self.app.config["EKSTERNAL_CSV_PATH"])
        self.assertTrue(ekst_path.exists())
        df = pd.read_csv(ekst_path)
        df_2026 = df[df["Tahun"] == 2026]
        self.assertEqual(len(df_2026), 31)

        from cli import _normalize_wilayah, _parse_angka_id

        kec_rows = []
        for i, row in df_2026.iterrows():
            kec_rows.append({
                "id_kecamatan": i + 1,
                "nama_kecamatan": str(row["Kecamatan"]).strip(),
                "wilayah": _normalize_wilayah(row["Wilayah"]),
                "tahun": 2026,
                "jumlah_penduduk": int(_parse_angka_id(row["Jumlah Penduduk"])),
                "umk": float(_parse_angka_id(row["UMK"])),
                "inflasi": float(_parse_angka_id(row["Inflasi y-o-y"])),
                "nilai_tanah_zona": float(_parse_angka_id(row["Nilai Tanah Zona"])),
            })

        specs = {
            "luas_tanah": 120.0,
            "luas_bangunan": 90.0,
            "jumlah_kamar_tidur": 3,
            "jumlah_kamar_mandi": 2,
            "jumlah_lantai": 2,
            "lebar_jalan_depan": "2 Mobil",
            "legalitas": "SHM",
            "daya_listrik": 2200,
            "kpr": "Bisa",
        }

        res = model_registry.predict_all_kecamatan(specs, kec_rows)
        self.assertEqual(res["total_kecamatan"], 31)
        self.assertEqual(res["total_estimasi"], 93)
        self.assertGreater(res["overall_min"], 0)
        self.assertGreater(res["overall_max"], res["overall_min"])
        self.assertEqual(set(res["per_model"].keys()), {"random_forest", "xgboost", "lightgbm"})

        single = model_registry.predict_single_kecamatan_all(specs, kec_rows[0], reference_key="average")
        self.assertIn("random_forest", single)
        self.assertIn("xgboost", single)
        self.assertIn("lightgbm", single)
        self.assertAlmostEqual(
            single["reference"],
            (single["random_forest"] + single["xgboost"] + single["lightgbm"]) / 3.0,
        )

    def test_threshold_50_percent_rule(self):
        # Tepat 50% TIDAK memperoleh penanda
        d_exact = compute_price_diff(1500.0, 1000.0, threshold=50.0)
        self.assertAlmostEqual(d_exact["selisih_persen"], 50.0)
        self.assertFalse(d_exact["flagged"])

        # Di atas 50% MEMPEROLEH penanda
        d_over = compute_price_diff(1500.1, 1000.0, threshold=50.0)
        self.assertGreater(d_over["selisih_persen"], 50.0)
        self.assertTrue(d_over["flagged"])

        # Di bawah 50% tidak
        d_under = compute_price_diff(600.0, 1000.0, threshold=50.0)
        self.assertAlmostEqual(d_under["selisih_persen"], 40.0)
        self.assertFalse(d_under["flagged"])

    def test_public_pages_render(self):
        for route in ["/", "/tren-harga", "/cari-rumah", "/login", "/daftar"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} gagal")

    def test_protected_routes_redirect_when_anonymous(self):
        for route in [
            "/pasang-iklan",
            "/kelola-iklan",
            "/admin/verifikasi-iklan",
            "/admin/kelola-pengguna",
            "/admin/kelola-rumah",
            "/admin/kelola-eksternal",
            "/admin/model-prediksi",
        ]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 302, f"Route {route} harus redirect ke login")

    def test_csrf_enforced_on_post(self):
        resp = self.client.post("/login", data={"email": "a@b.com", "password": "123"})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
