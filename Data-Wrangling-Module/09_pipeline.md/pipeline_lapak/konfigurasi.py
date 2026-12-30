"""Membaca ``config.yaml``: jalur, urutan langkah, ambang, dan tabel pemetaan.

Semua angka dan pemetaan yang pada Modul 2-8 tertulis di sel notebook
dipindahkan ke satu berkas konfigurasi. Kode tahap tidak memuat konstanta
keputusan; ia membaca ``cfg``.
"""
from __future__ import annotations

from pathlib import Path

import yaml

WAJIB = ["jalur", "langkah", "urutan_bersihkan", "masa_operasi", "ambang", "kota_layanan",
         "kategori_bayar", "peta_khusus"]
LANGKAH_BERSIHKAN = {"format", "koreksi_nilai", "imputasi_ongkir", "total_bayar"}


def cari_akar(mulai: Path) -> Path:
    """Akar workspace = folder leluhur terdekat yang memuat ``data/raw/``."""
    for p in [mulai, *mulai.parents]:
        if (p / "data" / "raw").is_dir():
            return p
    raise FileNotFoundError(f"data/raw/ tidak ditemukan di {mulai} maupun folder di atasnya")


def muat(berkas: str | Path) -> dict:
    """Baca konfigurasi, periksa kelengkapannya, dan selesaikan jalur menjadi mutlak.

    Jalur ``data_mentah`` dan ``sumber_opsional`` relatif terhadap akar workspace;
    jalur ``keluaran`` relatif terhadap folder berkas konfigurasi.
    """
    berkas = Path(berkas).resolve()
    with open(berkas, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    kurang = [k for k in WAJIB if k not in cfg]
    if kurang:
        raise KeyError(f"{berkas.name}: kunci wajib tidak ada: {', '.join(kurang)}")
    urut = cfg["urutan_bersihkan"]
    if set(urut) != LANGKAH_BERSIHKAN or len(urut) != len(LANGKAH_BERSIHKAN):
        raise ValueError(f"urutan_bersihkan harus memuat tepat {sorted(LANGKAH_BERSIHKAN)}")
    if urut[-1] != "total_bayar":
        raise ValueError("urutan_bersihkan: total_bayar diperiksa paling akhir (ia butuh diskon, harga, jumlah, "
                         "dan ongkir yang sudah final)")
    folder = berkas.parent
    akar = cari_akar(folder)
    cfg["_berkas"], cfg["_folder"], cfg["_akar"] = berkas, folder, akar
    cfg["_mentah"] = akar / cfg["jalur"]["data_mentah"]
    cfg["_keluaran"] = folder / cfg["jalur"]["keluaran"]
    cfg["_opsional"] = {nama: akar / rel for nama, rel in (cfg.get("sumber_opsional") or {}).items()}
    return cfg
