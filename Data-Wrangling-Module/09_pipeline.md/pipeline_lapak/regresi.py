"""Uji regresi: keluaran pipeline dibandingkan dengan keluaran notebook Modul 4 dan 6.

Pipeline menulis ulang keputusan yang dulu diambil di notebook. Uji regresi
menjawab satu pertanyaan: apakah penulisan ulang itu menghasilkan tabel yang
sama? Perbedaan tidak selalu salah, tetapi setiap perbedaan harus dapat
dijelaskan dengan satu keputusan tercatat.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KOLOM = ["tabel", "acuan", "kolom", "baris_dibandingkan", "beda", "maks_selisih", "status", "keterangan"]


def bandingkan(hasil: pd.DataFrame, acuan: pd.DataFrame, kunci: list[str], toleransi: float = 1.0) -> pd.DataFrame:
    """Bandingkan dua tabel pada kunci yang sama, kolom demi kolom.

    Angka pecahan dibandingkan dengan toleransi mutlak (rupiah); kolom lain harus
    sama persis, dan kosong dianggap sama dengan kosong. Kolom acuan yang belum ada
    di hasil dilaporkan ``belum_ada``; kunci yang hanya ada di satu sisi dilaporkan
    pada baris ``(kunci)``.
    """
    a, b = hasil.set_index(kunci).sort_index(), acuan.set_index(kunci).sort_index()
    bersama = a.index.intersection(b.index)
    baris = [{"kolom": "(kunci)", "baris_dibandingkan": len(bersama),
              "beda": len(a.index.difference(b.index)) + len(b.index.difference(a.index)), "maks_selisih": np.nan}]
    a, b = a.loc[bersama], b.loc[bersama]
    for k in b.columns:
        if k not in a.columns:
            baris.append({"kolom": k, "baris_dibandingkan": 0, "beda": 0, "maks_selisih": np.nan, "status": "belum_ada"})
            continue
        x, y = a[k], b[k]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            x, y = x.astype("float64"), y.astype("float64")
            beda = ~np.isclose(x, y, atol=toleransi, equal_nan=True)
            maks = float(np.nanmax(np.abs(x - y))) if len(x) and not np.isnan(x - y).all() else 0.0
        else:
            beda = ~((x == y) | (x.isna() & y.isna())).fillna(False).to_numpy(dtype=bool)
            maks = np.nan
        baris.append({"kolom": k, "baris_dibandingkan": len(bersama), "beda": int(beda.sum()), "maks_selisih": maks})
    for r in baris:
        r.setdefault("status", "sama" if r["beda"] == 0 else "berbeda")
    return pd.DataFrame(baris)


def regresi(cfg: dict, keluaran: Path | None = None) -> pd.DataFrame:
    """Jalankan seluruh perbandingan pada ``cfg['regresi']``. Acuan yang tidak ada dilaporkan ``lewat``."""
    keluaran = Path(keluaran) if keluaran is not None else cfg["_keluaran"]
    bagian = []
    for r in cfg.get("regresi") or []:
        path_acuan, path_hasil = cfg["_akar"] / r["acuan"], keluaran / r["hasil"]
        dasar = {"tabel": r["tabel"], "acuan": r["acuan"]}
        if not path_acuan.exists() or not path_hasil.exists():
            apa = "acuan" if not path_acuan.exists() else "hasil pipeline"
            bagian.append(pd.DataFrame([dasar | {"kolom": "(tabel)", "baris_dibandingkan": 0, "beda": 0,
                                                 "maks_selisih": np.nan, "status": "lewat",
                                                 "keterangan": f"{apa} tidak ada: {r['acuan'] if apa == 'acuan' else r['hasil']}"}]))
            continue
        d = bandingkan(pd.read_parquet(path_hasil), pd.read_parquet(path_acuan), r["kunci"],
                       cfg["ambang"]["toleransi_rupiah"])
        bagian.append(d.assign(**dasar, keterangan=""))
    if not bagian:
        return pd.DataFrame(columns=KOLOM)
    return pd.concat(bagian, ignore_index=True)[KOLOM]
