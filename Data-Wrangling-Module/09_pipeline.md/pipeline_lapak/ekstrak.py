"""Tahap ekstrak: membaca sumber apa adanya dan menyidik berkas masukan.

Tidak ada pembersihan di sini. Semua kolom dibaca sebagai teks
(``dtype=str, keep_default_na=False``) agar tidak ada token yang diam-diam
berubah menjadi NaN sebelum tahap validasi melihatnya.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

SUMBER = {"transaksi": "transaksi.csv", "produk": "produk.csv",
          "pelanggan_web": "pelanggan_web.csv", "pelanggan_app": "pelanggan_app.csv"}


def sidik_berkas(path: Path) -> str:
    """SHA-256 isi berkas (byte demi byte)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baca_mentah(cfg: dict) -> dict[str, pd.DataFrame]:
    """Empat berkas CSV mentah sebagai tabel teks. Berhenti bila ada yang tidak ditemukan."""
    tabel = {}
    for nama, berkas in SUMBER.items():
        path = cfg["_mentah"] / berkas
        if not path.exists():
            raise FileNotFoundError(f"sumber wajib tidak ada: {path}")
        tabel[nama] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return tabel


def baca_opsional(cfg: dict) -> dict[str, pd.DataFrame | None]:
    """Sumber opsional (profil toko Modul 7). ``None`` bila berkasnya tidak ada.

    Pipeline tidak pernah menghubungi server Modul 7; ia hanya membaca hasil
    ekstraksi yang sudah disimpan. Tanpa berkas itu atribut profil toko kosong.
    """
    hasil = {}
    for nama, path in cfg["_opsional"].items():
        hasil[nama] = pd.read_parquet(path) if path.exists() else None
    return hasil


def sidik_masukan(cfg: dict) -> dict[str, str]:
    """Sidik setiap berkas masukan yang dipakai run ini (untuk metadata run)."""
    sidik = {berkas: sidik_berkas(cfg["_mentah"] / berkas) for berkas in SUMBER.values()}
    for nama, path in cfg["_opsional"].items():
        sidik[f"opsional:{nama}"] = sidik_berkas(path) if path.exists() else "tidak-ada"
    return sidik
