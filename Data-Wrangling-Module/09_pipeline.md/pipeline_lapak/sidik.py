"""Sidik isi tabel: dua tabel berisi sama memberi sidik sama, apa pun berkasnya.

Sidik berkas (SHA-256 byte) berubah bila kompresi, versi pustaka, urutan
penulisan, atau tata letak halaman SQLite berubah, walaupun isinya sama.
Sidik isi dihitung dari bentuk kanonik tabel: baris diurutkan menurut kunci,
kolom dalam urutan tetap, angka dan waktu dalam format tetap.
"""
from __future__ import annotations

import hashlib

import pandas as pd


def kanonik(df: pd.DataFrame, kunci: list[str]) -> bytes:
    """Bentuk kanonik tabel sebagai CSV (UTF-8): urut kunci, format angka dan waktu tetap."""
    d = df.sort_values(kunci, kind="mergesort").reset_index(drop=True)
    for k in d.columns:
        if isinstance(d[k].dtype, pd.CategoricalDtype):
            d[k] = d[k].astype("str")
    teks = d.to_csv(index=False, float_format="%.4f", date_format="%Y-%m-%dT%H:%M:%S",
                    na_rep="", lineterminator="\n")
    return teks.encode("utf-8")


def sidik_tabel(df: pd.DataFrame, kunci: list[str]) -> str:
    """SHA-256 bentuk kanonik tabel (64 heksadesimal)."""
    return hashlib.sha256(kanonik(df, kunci)).hexdigest()
