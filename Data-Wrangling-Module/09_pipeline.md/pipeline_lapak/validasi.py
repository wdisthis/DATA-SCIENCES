"""Validasi sebagai kode: aturan mutu, laporan mutu, dan karantina.

Satu aturan = satu objek ``Aturan``. Fungsi ``periksa`` menerima kamus tabel
dan mengembalikan *mask* baris yang MELANGGAR (untuk aturan berbutir baris) atau
pasangan ``(n_diperiksa, n_melanggar)`` (untuk aturan berbutir tabel, misalnya
skema dan rekonsiliasi jumlah baris).

Tiga tindakan bila ada pelanggaran:

    hentikan    pipeline berhenti; tidak ada keluaran yang ditulis
    karantina   baris pelanggar dipindahkan ke karantina beserta alasannya
    tandai      baris tetap mengalir; pelanggaran dicatat dan ditangani tahap
                berikutnya lewat kolom status/metode

Tidak ada tindakan "buang".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import pandas as pd

TINDAKAN = ("hentikan", "karantina", "tandai")
JENIS = ("skema", "kelengkapan", "rentang", "himpunan", "unik", "referensial", "konsistensi", "rekonsiliasi")
KOLOM_MUTU = ["tahap", "tabel", "aturan", "jenis", "keterangan", "n_diperiksa", "n_melanggar",
              "tindakan", "status"]


class PelanggaranMutu(RuntimeError):
    """Aturan bertindakan ``hentikan`` dilanggar."""


@dataclass(frozen=True)
class Aturan:
    id: str
    tabel: str
    jenis: str
    keterangan: str
    periksa: Callable[[Mapping[str, pd.DataFrame]], "pd.Series | tuple[int, int]"]
    tindakan: str = "hentikan"

    def __post_init__(self) -> None:
        if self.tindakan not in TINDAKAN or self.jenis not in JENIS:
            raise ValueError(f"aturan {self.id}: tindakan/jenis tidak dikenal")


def terapkan(aturan: list[Aturan], tabel: dict[str, pd.DataFrame], tahap: str, mutu: list[dict],
             karantina: dict[str, list[pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Jalankan setiap aturan pada ``tabel``; catat hasilnya pada ``mutu``.

    Mengembalikan kamus tabel baru: baris yang dikarantina sudah dikeluarkan.
    ``mutu`` dan ``karantina`` adalah penampung yang ditambah isinya. Bila ada
    aturan ``hentikan`` yang dilanggar, seluruh aturan tahap itu tetap dicatat
    lebih dulu, lalu ``PelanggaranMutu`` dilempar.
    """
    tabel = dict(tabel)
    gagal = []
    for a in aturan:
        hasil = a.periksa(tabel)
        if isinstance(hasil, tuple):
            n, langgar, mask = int(hasil[0]), int(hasil[1]), None
        else:
            mask = hasil.fillna(False).astype(bool)
            n, langgar = len(mask), int(mask.sum())
        if langgar == 0:
            status = "lulus"
        elif a.tindakan == "hentikan":
            status = "gagal"
            gagal.append(f"{a.id} ({langgar} pelanggaran): {a.keterangan}")
        elif a.tindakan == "karantina":
            if mask is None:
                raise ValueError(f"aturan {a.id}: karantina memerlukan mask baris")
            buang = tabel[a.tabel][mask.to_numpy()].copy()
            buang.insert(0, "aturan", a.id)
            buang.insert(1, "alasan", a.keterangan)
            karantina.setdefault(a.tabel, []).append(buang)
            tabel[a.tabel] = tabel[a.tabel][~mask.to_numpy()]
            status = "dikarantina"
        else:
            status = "ditandai"
        mutu.append({"tahap": tahap, "tabel": a.tabel, "aturan": a.id, "jenis": a.jenis,
                     "keterangan": a.keterangan, "n_diperiksa": n, "n_melanggar": langgar,
                     "tindakan": a.tindakan, "status": status})
    if gagal:
        raise PelanggaranMutu(f"tahap {tahap} dihentikan: " + "; ".join(gagal))
    return tabel


def laporan_mutu(mutu: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(mutu, columns=KOLOM_MUTU)


# ---------------------------------------------------------------------------
# Pembantu penyusun aturan
# ---------------------------------------------------------------------------
def skema(id_: str, tabel: str, kolom: list[str]) -> Aturan:
    def periksa(t):
        kurang = [k for k in kolom if k not in t[tabel].columns]
        return len(kolom), len(kurang)
    return Aturan(id_, tabel, "skema", f"{len(kolom)} kolom wajib ada", periksa, "hentikan")


def terisi(id_: str, tabel: str, kolom: list[str], tindakan: str = "hentikan") -> Aturan:
    def periksa(t):
        d = t[tabel][kolom]
        return (d.isna() | d.astype("str").apply(lambda s: s.str.strip().eq(""))).any(axis=1)
    return Aturan(id_, tabel, "kelengkapan", "tidak kosong: " + ", ".join(kolom), periksa, tindakan)


def unik(id_: str, tabel: str, kunci: list[str], tindakan: str = "hentikan") -> Aturan:
    return Aturan(id_, tabel, "unik", "kunci unik: (" + ", ".join(kunci) + ")",
                  lambda t: t[tabel].duplicated(kunci, keep="first"), tindakan)


def himpunan(id_: str, tabel: str, kolom: str, nilai: set, tindakan: str = "hentikan",
             ubah: Callable[[pd.Series], pd.Series] | None = None) -> Aturan:
    def periksa(t):
        s = t[tabel][kolom]
        s = ubah(s) if ubah else s
        return ~s.isin(nilai) & s.notna()
    return Aturan(id_, tabel, "himpunan", f"{kolom} dalam himpunan {len(nilai)} nilai yang diizinkan", periksa, tindakan)


def rujukan(id_: str, tabel: str, kolom: str, induk: str, kolom_induk: str, tindakan: str = "hentikan") -> Aturan:
    def periksa(t):
        s = t[tabel][kolom]
        return s.notna() & ~s.isin(t[induk][kolom_induk])
    return Aturan(id_, tabel, "referensial", f"{kolom} ada di {induk}.{kolom_induk}", periksa, tindakan)


def rekonsiliasi(id_: str, tabel: str, keterangan: str, kiri: Callable, kanan: Callable, toleransi: float = 0.0) -> Aturan:
    """Dua besaran harus sama; n_diperiksa = 1, n_melanggar = 1 bila selisihnya melewati toleransi."""
    def periksa(t):
        return 1, int(abs(float(kiri(t)) - float(kanan(t))) > toleransi)
    return Aturan(id_, tabel, "rekonsiliasi", keterangan, periksa, "hentikan")
