"""Tahap muat: Parquet dan SQLite, diterbitkan utuh atau tidak sama sekali.

Seluruh keluaran ditulis lebih dulu ke folder sementara. Baru setelah semuanya
berhasil, folder ``antara/``, ``mart/``, dan ``karantina/`` yang lama diganti.
Run yang gagal di tengah jalan tidak meninggalkan mart setengah jadi, dan berkas
dari run sebelumnya yang tidak lagi dihasilkan tidak tertinggal.

Tabel tidak memuat kolom yang berubah setiap run (waktu muat, run_id); metadata
run disimpan terpisah di ``run_m09.json``.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

LAPISAN = ("antara", "mart", "karantina")
NAMA_SQLITE = "mart_lapak_m09.sqlite"

DDL = {
    "dim_waktu": """CREATE TABLE dim_waktu (
        id_tanggal INTEGER PRIMARY KEY, tanggal TEXT UNIQUE, tahun INTEGER, bulan TEXT, minggu TEXT,
        hari_ke INTEGER CHECK (hari_ke BETWEEN 0 AND 6), nama_hari TEXT, akhir_pekan INTEGER,
        hari_dalam_bulan INTEGER, bulan_lengkap INTEGER, minggu_lengkap INTEGER)""",
    "dim_wilayah": "CREATE TABLE dim_wilayah (kota TEXT PRIMARY KEY, provinsi TEXT NOT NULL)",
    "dim_produk": """CREATE TABLE dim_produk (
        kode_produk TEXT PRIMARY KEY, nama_produk TEXT, kategori TEXT NOT NULL, id_toko TEXT, nama_toko TEXT,
        harga_katalog_rp INTEGER CHECK (harga_katalog_rp > 0), berat_gram INTEGER CHECK (berat_gram > 0),
        perlu_pendingin INTEGER, provinsi_asal TEXT, rating_katalog REAL,
        produk_dikenal INTEGER NOT NULL CHECK (produk_dikenal IN (0, 1)),
        toko_kota TEXT REFERENCES dim_wilayah (kota), toko_provinsi TEXT, toko_rating REAL, toko_status TEXT,
        toko_sumber_profil TEXT)""",
    "dim_pelanggan": """CREATE TABLE dim_pelanggan (
        id_entitas TEXT PRIMARY KEY, kota TEXT REFERENCES dim_wilayah (kota), provinsi TEXT,
        jenis_kelamin TEXT CHECK (jenis_kelamin IN ('L', 'P')), tahun_lahir INTEGER, n_akun INTEGER NOT NULL,
        kanal_daftar TEXT NOT NULL, tanggal_daftar_pertama TEXT)""",
    "fakta_penjualan": """CREATE TABLE fakta_penjualan (
        id_pesanan TEXT NOT NULL, baris_ke INTEGER NOT NULL,
        id_tanggal INTEGER NOT NULL REFERENCES dim_waktu (id_tanggal),
        kode_produk TEXT NOT NULL REFERENCES dim_produk (kode_produk),
        id_pelanggan TEXT, {entitas}
        kota_tujuan TEXT NOT NULL REFERENCES dim_wilayah (kota),
        kanal TEXT NOT NULL CHECK (kanal IN ('web', 'app')), metode_bayar TEXT NOT NULL, kurir TEXT,
        status TEXT NOT NULL CHECK (status IN ('selesai', 'diproses', 'dibatalkan', 'dikembalikan')),
        waktu_pesanan TEXT, masuk_omzet INTEGER NOT NULL, pembeli_tamu INTEGER NOT NULL,
        pembelian_grosir INTEGER NOT NULL, produk_dikenal INTEGER NOT NULL,
        jumlah INTEGER CHECK (jumlah > 0), harga_satuan INTEGER NOT NULL CHECK (harga_satuan > 0),
        diskon_persen REAL NOT NULL CHECK (diskon_persen BETWEEN 0 AND 100),
        nilai_barang INTEGER NOT NULL, ongkir INTEGER NOT NULL CHECK (ongkir >= 0),
        total_bayar INTEGER NOT NULL CHECK (total_bayar >= 0),
        rating_ulasan INTEGER CHECK (rating_ulasan BETWEEN 1 AND 5),
        PRIMARY KEY (id_pesanan, baris_ke))""",
    "ringkasan_bulanan": """CREATE TABLE ringkasan_bulanan (
        bulan TEXT NOT NULL, provinsi TEXT NOT NULL, kategori TEXT NOT NULL, metrik TEXT NOT NULL,
        nilai REAL NOT NULL, PRIMARY KEY (bulan, provinsi, kategori, metrik))""",
}
URUTAN_SQLITE = ["dim_waktu", "dim_wilayah", "dim_produk", "dim_pelanggan", "fakta_penjualan", "ringkasan_bulanan"]
SESUDAH_MUAT = ["CREATE INDEX ix_fakta_tanggal ON fakta_penjualan (id_tanggal)",
                "CREATE INDEX ix_fakta_produk ON fakta_penjualan (kode_produk)",
                """CREATE VIEW v_omzet_bulanan AS
                   SELECT w.bulan, COUNT(DISTINCT f.id_pesanan) AS pesanan, SUM(f.total_bayar) AS omzet
                   FROM fakta_penjualan f JOIN dim_waktu w USING (id_tanggal)
                   WHERE f.masuk_omzet = 1 GROUP BY w.bulan"""]


def rekaman(df: pd.DataFrame) -> list[tuple]:
    """DataFrame -> daftar tuple bertipe Python asli; NaN/NA/NaT menjadi None (NULL), waktu menjadi teks."""
    d = df.copy()
    for k in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[k]):
            d[k] = d[k].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif pd.api.types.is_bool_dtype(d[k]):
            d[k] = d[k].astype("Int64")
    obj = d.astype(object).where(d.notna(), None)
    return [tuple(x.item() if isinstance(x, np.generic) else x for x in r)
            for r in obj.itertuples(index=False, name=None)]


def tulis_sqlite(mart: dict[str, pd.DataFrame], path: Path) -> None:
    """Bangun basis data mart dari nol: dimensi dulu, lalu fakta; kunci asing ditagih."""
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        for nama in URUTAN_SQLITE:
            if nama not in mart:
                continue
            df = mart[nama]
            ddl = DDL[nama]
            if nama == "fakta_penjualan":
                ada = "id_entitas" in df.columns and "dim_pelanggan" in mart
                ddl = ddl.format(entitas="id_entitas TEXT REFERENCES dim_pelanggan (id_entitas)," if ada
                                 else ("id_entitas TEXT," if "id_entitas" in df.columns else ""))
            con.execute(ddl)
            kolom = list(df.columns)
            con.executemany(f"INSERT INTO {nama} ({', '.join(kolom)}) VALUES ({', '.join('?' * len(kolom))})",
                            rekaman(df))
        for sql in SESUDAH_MUAT:
            con.execute(sql)
        con.commit()
        yatim = con.execute("PRAGMA foreign_key_check").fetchall()
        if yatim:
            raise sqlite3.IntegrityError(f"{len(yatim)} baris melanggar kunci asing di mart")
    finally:
        con.close()


def terbitkan(lapisan: dict[str, dict[str, pd.DataFrame]], keluaran: Path) -> None:
    """Tulis ketiga lapisan ke folder sementara, lalu ganti folder lama sekaligus."""
    keluaran.mkdir(parents=True, exist_ok=True)
    sementara = keluaran / f".sementara-{os.getpid()}"
    if sementara.exists():
        shutil.rmtree(sementara)
    try:
        for nama in LAPISAN:
            folder = sementara / nama
            folder.mkdir(parents=True)
            for tabel, df in lapisan.get(nama, {}).items():
                df.to_parquet(folder / f"{tabel}.parquet", index=False)
        tulis_sqlite(lapisan["mart"], sementara / "mart" / NAMA_SQLITE)
        for nama in LAPISAN:                       # semuanya berhasil: baru sekarang yang lama diganti
            if (keluaran / nama).exists():
                shutil.rmtree(keluaran / nama)
            os.replace(sementara / nama, keluaran / nama)
    finally:
        shutil.rmtree(sementara, ignore_errors=True)
