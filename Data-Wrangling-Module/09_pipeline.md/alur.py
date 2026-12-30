"""Alur pipeline: DAG langkah, urutan jalan, metadata run, dan lineage.

Setiap langkah mendeklarasikan langkah yang dibutuhkannya. Urutan jalan
DIHITUNG dari deklarasi itu (pengurutan topologis), tidak ditulis tangan,
sehingga langkah yang ketergantungannya belum aktif ditolak sebelum ada data
yang dibaca.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import __version__, bersihkan, deduplikasi, ekstrak, integrasi, muat, validasi
from .sidik import sidik_tabel
from .validasi import Aturan, himpunan, rekonsiliasi, rujukan, skema, terisi, unik

KOLOM_TRANSAKSI = [
    "id_pesanan", "baris_ke", "kanal", "id_pelanggan", "kode_produk", "jumlah", "harga_satuan", "diskon_persen",
    "ongkir", "total_bayar", "metode_bayar", "kota_tujuan", "provinsi_tujuan", "kurir", "status",
    "lama_kirim_hari", "rating_ulasan", "waktu_pesan", "ongkir_status", "lama_kirim_hari_status",
    "rating_ulasan_status", "id_pelanggan_status", "ongkir_metode", "pembeli_tamu", "harga_satuan_metode",
    "harga_satuan_status_m03", "jumlah_metode", "jumlah_status_m03", "pembelian_grosir",
    "lama_kirim_hari_status_m03", "baris_m03", "status_asli", "metode_bayar_asli", "kota_tujuan_asli",
    "provinsi_tujuan_asli", "diskon_persen_asli", "diskon_persen_metode", "total_bayar_asli",
    "total_bayar_metode", "total_bayar_status_m04", "waktu_wib", "waktu_format_asli", "waktu_status_m04",
    "produk_dikenal", "duplikat_dibuang"]

# kunci setiap tabel keluaran: dipakai sidik isi, uji unik, dan uji regresi
KUNCI = {"transaksi_m09": ["id_pesanan", "baris_ke"], "produk_m09": ["kode_produk"], "pesanan_m09": ["id_pesanan"],
         "akun_m09": ["id_pelanggan"], "dim_waktu": ["id_tanggal"], "dim_wilayah": ["kota"],
         "dim_produk": ["kode_produk"], "dim_pelanggan": ["id_entitas"],
         "fakta_penjualan": ["id_pesanan", "baris_ke"], "ringkasan_bulanan": ["bulan", "provinsi", "kategori", "metrik"],
         "transaksi": ["baris_m03"], "pelanggan_web": ["id_pelanggan", "salinan_ke"]}


# Keputusan tercatat (log Modul 2-9) -> (langkah, fungsi) yang mewujudkannya sebagai kode.
# Keputusan yang tidak ada di sini tidak mengubah tabel mart: ia keputusan analisis, atau
# menyangkut data di luar lingkup mart penjualan (sensor gudang, fitur pelanggan Modul 5).
KEPUTUSAN = {
    "K-02-001": ("transaksi", "bersihkan.ungkap_penanda"), "K-02-004": ("transaksi", "bersihkan.ungkap_penanda"),
    "K-02-005": ("transaksi", "bersihkan.ungkap_penanda"), "K-02-006": ("transaksi", "bersihkan.ungkap_penanda"),
    "K-02-008": ("transaksi", "bersihkan.ungkap_penanda"),
    "K-02-002": ("transaksi", "bersihkan.langkah_imputasi_ongkir"),
    "K-02-003": ("transaksi", "bersihkan.langkah_imputasi_ongkir"),
    "K-02-010": ("produk", "bersihkan.bersihkan_produk"),
    "K-03-001": ("transaksi", "bersihkan.langkah_koreksi_nilai"), "K-03-003": ("transaksi", "bersihkan.langkah_koreksi_nilai"),
    "K-03-004": ("transaksi", "bersihkan.langkah_koreksi_nilai"), "K-03-005": ("transaksi", "bersihkan.langkah_koreksi_nilai"),
    "K-03-006": ("transaksi", "bersihkan.langkah_koreksi_nilai"),
    "K-04-001": ("transaksi", "bersihkan.langkah_format"), "K-04-002": ("transaksi", "bersihkan.langkah_format"),
    "K-04-003": ("transaksi", "bersihkan.langkah_format"), "K-04-004": ("transaksi", "bersihkan.langkah_format"),
    "K-04-005": ("produk", "bersihkan.bersihkan_produk"),
    "K-04-006": ("deduplikasi", "deduplikasi.tandai_duplikat_transaksi"),
    "K-04-007": ("transaksi", "bersihkan.langkah_total_bayar"),
    "K-04-008": ("transaksi", "konfigurasi: urutan_bersihkan"),
    "K-04-009": ("transaksi", "bersihkan.bersihkan_transaksi"),
    "K-04-010": ("pelanggan", "deduplikasi.satukan_pelanggan"), "K-04-011": ("pelanggan", "deduplikasi.satukan_pelanggan"),
    "K-04-012": ("pelanggan", "deduplikasi.satukan_pelanggan"), "K-04-013": ("pelanggan", "deduplikasi.satukan_pelanggan"),
    "K-04-014": ("mart", "integrasi.dim_produk"),
    "K-06-001": ("pesanan", "integrasi.tabel_pesanan"), "K-06-002": ("pesanan", "integrasi.tabel_pesanan"),
    "K-06-003": ("mart", "integrasi.fakta_penjualan"),
    "K-06-006": ("mart", "integrasi.dim_produk"),
    "K-06-007": ("ringkasan", "integrasi.ringkasan_bulanan"),
    "K-06-008": ("mart", "integrasi.dim_waktu"), "K-06-012": ("mart", "integrasi.dim_waktu"),
    "K-07-008": ("mart", "integrasi.dim_produk"), "K-07-009": ("mart", "integrasi.dim_produk"),
    "K-08-001": ("mart", "integrasi.dim_produk"),
    "K-08-002": ("mart", "integrasi.dim_pelanggan"),
    "K-08-003": ("pesanan", "integrasi.tabel_pesanan"),
    "K-08-004": ("mart", "integrasi.dim_produk"), "K-08-005": ("mart", "integrasi.fakta_penjualan"),
}
TABEL_LANGKAH = {"transaksi": ("transaksi", "deduplikasi"), "produk": ("produk",), "akun": ("pelanggan",),
                 "pesanan": ("pesanan",), "dim_waktu": ("mart",), "dim_wilayah": ("mart",), "dim_produk": ("mart",),
                 "dim_pelanggan": ("mart", "pelanggan"), "fakta_penjualan": ("mart",), "ringkasan_bulanan": ("ringkasan",)}
FUNGSI_TABEL = {"dim_waktu": "dim_waktu", "dim_wilayah": "dim_wilayah", "dim_produk": "dim_produk",
                "dim_pelanggan": "dim_pelanggan", "fakta_penjualan": "fakta_penjualan"}
KEPUTUSAN_TABEL = {"dim_wilayah": ["K-04-002"]}      # data acuan dari konfigurasi, bukan dari fungsi


@dataclass
class Keadaan:
    """Semua yang mengalir di antara langkah dalam satu run."""
    cfg: dict
    tabel: dict[str, pd.DataFrame] = field(default_factory=dict)
    mutu: list[dict] = field(default_factory=list)
    karantina: dict[str, list[pd.DataFrame]] = field(default_factory=dict)
    lineage: list[dict] = field(default_factory=list)
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Langkah:
    tahap: str
    butuh: tuple[str, ...]
    fungsi: Callable[[Keadaan], None]
    sesudah: tuple[str, ...] = ()        # urutan saja: dijalankan sesudah langkah ini BILA langkah itu aktif


def _catat(k: Keadaan, tabel: str, lapisan: str, langkah: str, sumber: str) -> None:
    """Satu baris lineage: tabel keluaran, langkah pembuatnya, sumbernya, dan keputusan yang diwujudkan."""
    fungsi = FUNGSI_TABEL.get(tabel)
    keputusan = sorted([i for i, (l_, f_) in KEPUTUSAN.items()
                        if l_ in TABEL_LANGKAH[tabel] and (fungsi is None or f_.endswith("." + fungsi))]
                       + KEPUTUSAN_TABEL.get(tabel, []))
    k.lineage.append({"tabel": tabel, "lapisan": lapisan, "langkah": langkah, "tahap": LANGKAH[langkah].tahap,
                      "sumber": sumber, "keputusan": "; ".join(keputusan), "baris": len(k.tabel[tabel])})


# ---------------------------------------------------------------------------
# Langkah
# ---------------------------------------------------------------------------
def l_ekstrak(k: Keadaan) -> None:
    for nama, df in ekstrak.baca_mentah(k.cfg).items():
        k.tabel[f"mentah_{nama}"] = df
    k.tabel["toko"] = ekstrak.baca_opsional(k.cfg).get("toko_m07")
    k.info["sidik_masukan"] = ekstrak.sidik_masukan(k.cfg)
    k.info["baris_mentah"] = {n: len(k.tabel[f"mentah_{n}"]) for n in ekstrak.SUMBER}


def aturan_masuk(cfg: dict) -> list[Aturan]:
    """Aturan pada data mentah. Yang struktural menghentikan; yang ditangani tahap berikutnya ditandai."""
    T, P = "mentah_transaksi", "mentah_produk"
    awal, akhir = pd.Timestamp(cfg["masa_operasi"]["awal"]), pd.Timestamp(cfg["masa_operasi"]["akhir"])
    num = lambda t, k: pd.to_numeric(t[T][k].where(t[T][k].str.strip().ne("")), errors="coerce")  # noqa: E731

    def waktu_tak_terurai(t):
        return pd.concat([pd.to_datetime(t[T].waktu_pesan, format=f, errors="coerce")
                          for f in bersihkan.FORMAT_WAKTU.values()], axis=1).isna().all(axis=1)

    def waktu_di_luar(t):
        w, _ = bersihkan.urai_waktu(t[T].waktu_pesan)
        return ~w.between(awal, akhir)

    return [
        skema("M-01", T, ["id_pesanan", "baris_ke", "waktu_pesan", "kanal", "id_pelanggan", "kode_produk", "jumlah",
                          "harga_satuan", "diskon_persen", "ongkir", "total_bayar", "metode_bayar", "kota_tujuan",
                          "provinsi_tujuan", "kurir", "status", "lama_kirim_hari", "rating_ulasan"]),
        skema("M-02", P, ["kode_produk", "nama_produk", "kategori", "harga_katalog", "berat", "id_toko", "nama_toko",
                          "provinsi_toko", "perlu_pendingin", "rating_toko"]),
        terisi("M-03", T, ["id_pesanan", "baris_ke", "kode_produk", "status", "waktu_pesan", "total_bayar"]),
        unik("M-04", P, ["kode_produk"]),
        himpunan("M-05", T, "kanal", {"web", "app"}),
        himpunan("M-06", T, "status", {"selesai", "diproses", "dibatalkan", "dikembalikan"}, ubah=lambda s: s.str.lower()),
        Aturan("M-07", T, "skema", "waktu_pesan cocok dengan salah satu dari tiga format", waktu_tak_terurai, "hentikan"),
        Aturan("M-08", T, "rentang", "waktu pesanan di dalam masa operasi", waktu_di_luar, "tandai"),
        Aturan("M-09", T, "rentang", "jumlah >= 1", lambda t: ~num(t, "jumlah").ge(1), "tandai"),
        Aturan("M-10", T, "himpunan", "diskon_persen salah satu dari 0, 5, 10, 15, 20, 25",
               lambda t: ~num(t, "diskon_persen").isin([0, 5, 10, 15, 20, 25]), "tandai"),
        Aturan("M-11", T, "kelengkapan", "ongkir terisi angka", lambda t: num(t, "ongkir").isna(), "tandai"),
        Aturan("M-12", T, "rentang", "lama_kirim_hari bukan penanda 999 atau -1",
               lambda t: num(t, "lama_kirim_hari").isin([999, -1]), "tandai"),
        unik("M-13", T, ["id_pesanan", "baris_ke"], "tandai"),
        rujukan("M-14", T, "kode_produk", P, "kode_produk", "tandai"),
    ]


def l_validasi_masuk(k: Keadaan) -> None:
    aturan = aturan_masuk(k.cfg)
    if "pelanggan" in k.cfg["langkah"]:
        aturan += aturan_masuk_pelanggan(k.cfg)
    k.tabel = validasi.terapkan(aturan, k.tabel, "validasi_masuk", k.mutu, k.karantina)


def aturan_masuk_pelanggan(cfg: dict) -> list[Aturan]:
    """Aturan pada pelanggan mentah (Tugas)."""
    W, P = "mentah_pelanggan_web", "mentah_pelanggan_app"
    jenis_kelamin, penanda = set(cfg["peta_khusus"]["jenis_kelamin"]), cfg["penanda"]["tanggal_lahir"]

    def hp_tak_sah(tabel, kolom):
        def periksa(t):
            digit = t[tabel][kolom].str.replace(r"\D", "", regex=True).str.replace(r"^0", "62", regex=True)
            return ~("+" + digit).str.fullmatch(r"\+628\d{7,11}")
        return periksa

    def tanggal_web_tak_terurai(t):
        return pd.concat([pd.to_datetime(t[W].tgl_daftar, format=f, errors="coerce")
                          for f in deduplikasi.FORMAT_TGL_WEB], axis=1).isna().all(axis=1)

    def tanggal_app_tak_terurai(t):
        return pd.to_datetime(t[P].registered_at, format=bersihkan.FORMAT_WAKTU["iso_utc"], errors="coerce").isna()

    return [
        skema("PM-01", W, ["id_pelanggan", "nama", "email", "no_hp", "kota", "provinsi", "tgl_daftar",
                           "jenis_kelamin", "tgl_lahir"]),
        skema("PM-02", P, ["customer_id", "full_name", "email_address", "phone", "city", "registered_at",
                           "gender", "birth_year"]),
        terisi("PM-03", W, ["id_pelanggan", "nama", "no_hp", "kota", "tgl_daftar"]),
        terisi("PM-04", P, ["customer_id", "full_name", "phone", "city", "registered_at"]),
        unik("PM-05", P, ["customer_id"]),
        himpunan("PM-06", W, "jenis_kelamin", jenis_kelamin),
        himpunan("PM-07", P, "gender", jenis_kelamin),
        Aturan("PM-08", W, "konsistensi", "no_hp web dapat dinormalisasi ke +628...", hp_tak_sah(W, "no_hp")),
        Aturan("PM-09", P, "konsistensi", "phone aplikasi dapat dinormalisasi ke +628...", hp_tak_sah(P, "phone")),
        Aturan("PM-10", W, "skema", "tgl_daftar web cocok dengan salah satu format yang dikenal", tanggal_web_tak_terurai),
        Aturan("PM-11", P, "skema", "registered_at aplikasi berformat ISO UTC", tanggal_app_tak_terurai),
        Aturan("PM-12", W, "rentang", "tgl_lahir bukan penanda 1900-01-01", lambda t: t[W].tgl_lahir.eq(penanda), "tandai"),
        Aturan("PM-13", P, "kelengkapan", "birth_year terisi", lambda t: t[P].birth_year.str.strip().eq(""), "tandai"),
    ]


def l_produk(k: Keadaan) -> None:
    k.tabel["produk"] = bersihkan.bersihkan_produk(k.tabel["mentah_produk"], k.cfg)
    prov = set(k.cfg["kota_layanan"].values())
    aturan = [
        unik("B-01", "produk", ["kode_produk"]),
        Aturan("B-02", "produk", "rentang", "harga katalog dan berat positif",
               lambda t: ~(t["produk"].harga_katalog_rp.gt(0) & t["produk"].berat_gram.gt(0))),
        himpunan("B-03", "produk", "provinsi_toko", prov),
        Aturan("B-04", "produk", "konsistensi", "kategori kanonik sesuai awalan kode produk",
               lambda t: t["produk"].kode_produk.str[3:6].ne(t["produk"].kategori.str[:3].str.upper())),
        rekonsiliasi("B-05", "produk", "baris produk bersih = baris produk mentah",
                     lambda t: len(t["produk"]), lambda t: len(t["mentah_produk"])),
    ]
    k.tabel = validasi.terapkan(aturan, k.tabel, "bersihkan", k.mutu, k.karantina)


def aturan_transaksi(cfg: dict) -> list[Aturan]:
    """Pasca-kondisi tahap bersihkan: yang dijanjikan langkah-langkahnya diperiksa, bukan dipercaya."""
    T, a = "transaksi", cfg["ambang"]
    kota = cfg["kota_layanan"]
    m = lambda t, k: bersihkan.angka(t["mentah_transaksi"][k].where(t["mentah_transaksi"][k].ne("-")))  # noqa: E731

    def identitas(t):
        d = t[T]
        rumus = d.jumlah.astype("float64") * d.harga_satuan * (1 - d.diskon_persen / 100) + d.ongkir
        return d.ongkir_metode.eq("teramati") & d.jumlah.notna() & (d.total_bayar - rumus).abs().gt(a["toleransi_rupiah"])

    def teramati_berubah(t):
        d = t[T]
        beda = lambda kolom, metode: d[metode].eq("teramati") & ~np.isclose(  # noqa: E731
            d[kolom].astype("float64"), m(t, kolom), atol=a["toleransi_rupiah"], equal_nan=True)
        return (beda("jumlah", "jumlah_metode") | beda("harga_satuan", "harga_satuan_metode")
                | beda("ongkir", "ongkir_metode") | beda("total_bayar", "total_bayar_metode"))

    def saksi_ongkir(t):
        """Ongkir teramati adalah fungsi (provinsi, produk, jumlah); ongkir deduktif yang menyimpang dari
        saksi itu memuat kesalahan total_bayar yang terserap (identitasnya melingkar, K-04-007)."""
        d = t[T]
        kunci = ["provinsi_tujuan", "kode_produk", "jumlah"]
        saksi = (d[d.ongkir_metode.eq("teramati") & d.jumlah.notna()].groupby(kunci).ongkir.median()
                 .rename("saksi").reset_index())
        acuan = d[kunci].merge(saksi, on=kunci, how="left").saksi.to_numpy()
        return d.ongkir_metode.eq("deduktif") & ~np.isnan(acuan) & (np.abs(d.ongkir.to_numpy() - acuan) > a["toleransi_rupiah"])

    return [
        rekonsiliasi("B-06", T, "baris transaksi bersih = baris transaksi mentah",
                     lambda t: len(t[T]), lambda t: len(t["mentah_transaksi"])),
        Aturan("B-07", T, "rentang", "jumlah >= 1 atau kosong", lambda t: t[T].jumlah.lt(1).fillna(False)),
        Aturan("B-08", T, "kelengkapan", "jumlah terisi", lambda t: t[T].jumlah.isna(), "tandai"),
        Aturan("B-09", T, "konsistensi", "harga_satuan = harga katalog untuk produk dikenal",
               lambda t: t[T].produk_dikenal & t[T].harga_satuan.ne(
                   t[T].kode_produk.map(t["produk"].set_index("kode_produk").harga_katalog_rp))),
        himpunan("B-10", T, "diskon_persen", {0, 5, 10, 15, 20, 25}),
        Aturan("B-11", T, "kelengkapan", "ongkir terisi, tidak negatif",
               lambda t: ~t[T].ongkir.ge(0)),
        Aturan("B-12", T, "konsistensi", "identitas total_bayar cocok pada baris berongkir teramati", identitas),
        Aturan("B-13", T, "konsistensi", "nilai bermetode teramati sama dengan data mentah", teramati_berubah),
        himpunan("B-14", T, "status", {"selesai", "diproses", "dibatalkan", "dikembalikan"}),
        himpunan("B-15", T, "metode_bayar", set(cfg["kategori_bayar"])),
        Aturan("B-16", T, "konsistensi", "kota tujuan kanonik dan provinsinya sesuai",
               lambda t: t[T].kota_tujuan.map(kota).ne(t[T].provinsi_tujuan)),
        Aturan("B-17", T, "rentang", "waktu_wib di dalam masa operasi", lambda t: t[T].waktu_wib.isna(), "tandai"),
        Aturan("B-18", T, "referensial", "kode_produk ada di katalog", lambda t: ~t[T].produk_dikenal, "tandai"),
        Aturan("B-19", T, "konsistensi", "ongkir deduktif = ongkir teramati pada provinsi, produk, dan jumlah yang sama",
               saksi_ongkir, "tandai"),
    ]


def l_transaksi(k: Keadaan) -> None:
    k.tabel["transaksi"] = bersihkan.bersihkan_transaksi(k.tabel["mentah_transaksi"], k.tabel["produk"], k.cfg)
    k.tabel = validasi.terapkan(aturan_transaksi(k.cfg), k.tabel, "bersihkan", k.mutu, k.karantina)


def l_deduplikasi(k: Keadaan) -> None:
    mentah, t = k.tabel["mentah_transaksi"], k.tabel["transaksi"]
    tanda = deduplikasi.tandai_duplikat_transaksi(mentah, k.cfg["pola_id_salinan"])
    t = t.assign(duplikat_jenis=tanda.jenis.to_numpy(),
                 id_pesanan_dipertahankan=tanda.id_pesanan_dipertahankan.to_numpy(),
                 baris_m03_dipertahankan=tanda.posisi_tetap)
    t["duplikat_dibuang"] = (pd.Series(tanda.posisi_tetap[tanda.dibuang.to_numpy()]).value_counts()
                             .reindex(np.arange(len(t)), fill_value=0).to_numpy())
    k.tabel["transaksi"] = t
    n_masuk = len(t)
    aturan = [Aturan("D-01", "transaksi", "unik",
                     "salinan eksak atau salinan dekat (id berpola salinan); baris ber-id biasa paling awal dipertahankan",
                     lambda x: x["transaksi"].duplikat_jenis.ne(""), "karantina")]
    k.tabel = validasi.terapkan(aturan, k.tabel, "deduplikasi", k.mutu, k.karantina)
    # karantina menyimpan muatan MENTAH baris itu, bukan versi yang sudah dibersihkan
    q = pd.concat(k.karantina.pop("transaksi"))
    muatan = mentah.iloc[q.baris_m03.to_numpy()].reset_index(drop=True)
    k.karantina["transaksi"] = [pd.concat([q[["aturan", "alasan", "duplikat_jenis", "baris_m03",
                                              "id_pesanan_dipertahankan", "baris_m03_dipertahankan"]]
                                           .reset_index(drop=True), muatan], axis=1)]
    k.tabel["transaksi"] = (k.tabel["transaksi"].drop(columns=["duplikat_jenis", "id_pesanan_dipertahankan",
                                                               "baris_m03_dipertahankan"])
                            .reset_index(drop=True)[KOLOM_TRANSAKSI])
    aturan = [unik("D-02", "transaksi", ["id_pesanan", "baris_ke"]),
              rekonsiliasi("D-03", "transaksi", "baris masuk = baris keluar + karantina",
                           lambda x: len(x["transaksi"]) + len(q), lambda x: n_masuk)]
    k.tabel = validasi.terapkan(aturan, k.tabel, "deduplikasi", k.mutu, k.karantina)
    _catat(k, "transaksi", "antara", "deduplikasi", "transaksi.csv; produk.csv")
    _catat(k, "produk", "antara", "produk", "produk.csv")


def l_pelanggan(k: Keadaan) -> None:
    """Salinan eksak pelanggan web ke karantina, lalu akun web dan aplikasi disatukan menjadi tabel ``akun`` (Tugas).

    Langkah ini tidak menyentuh transaksi; ``id_entitas`` ditempelkan ke transaksi oleh langkah
    ``pesanan`` bila tabel ``akun`` ada.
    """
    W, kota = "pelanggan_web", k.cfg["kota_layanan"]
    web, app = k.tabel["mentah_pelanggan_web"], k.tabel["mentah_pelanggan_app"]
    n_web = len(web)
    k.tabel[W] = web.assign(salinan_ke=web.groupby(list(web.columns), sort=False).cumcount())
    k.tabel = validasi.terapkan(
        [Aturan("A-01", W, "unik", "salinan eksak (semua kolom sama); baris pertama dipertahankan",
                lambda t: t[W].salinan_ke.gt(0), "karantina")],
        k.tabel, "deduplikasi", k.mutu, k.karantina)
    q = pd.concat(k.karantina[W]) if W in k.karantina else web.iloc[0:0].assign(aturan="", alasan="", salinan_ke=0)
    salinan = q.groupby("id_pelanggan").size()
    k.tabel[W] = (k.tabel[W].drop(columns="salinan_ke")
                  .assign(salinan_eksak_dibuang=lambda d: d.id_pelanggan.map(salinan).fillna(0).astype("int64")))
    k.tabel = validasi.terapkan(
        [unik("A-02", W, ["id_pelanggan"]),
         rekonsiliasi("A-03", W, "baris web masuk = baris web keluar + karantina",
                      lambda t: len(t[W]) + len(q), lambda t: n_web)],
        k.tabel, "deduplikasi", k.mutu, k.karantina)

    k.tabel["akun"] = deduplikasi.satukan_pelanggan(k.tabel[W], app, k.cfg)

    def atribut_bentrok(t):
        d = t["akun"].assign(jenis_kelamin=lambda x: x.jenis_kelamin.mask(x.jenis_kelamin.eq("")))
        bentrok = d.groupby("id_entitas")[["kota", "jenis_kelamin", "tahun_lahir"]].nunique().gt(1).any(axis=1)
        return d.id_entitas.map(bentrok).astype(bool)

    aturan = [
        unik("A-04", "akun", ["id_pelanggan"]),
        rekonsiliasi("A-05", "akun", "baris akun = akun web bersih + akun aplikasi",
                     lambda t: len(t["akun"]), lambda t: len(t[W]) + len(app)),
        himpunan("A-06", "akun", "jenis_kelamin", {"L", "P", ""}),
        himpunan("A-07", "akun", "kota", set(kota)),
        Aturan("A-08", "akun", "konsistensi", "kota kanonik dan provinsinya sesuai",
               lambda t: t["akun"].kota.map(kota).ne(t["akun"].provinsi)),
        terisi("A-09", "akun", ["id_entitas", "tanggal_daftar"]),
        Aturan("A-10", "akun", "konsistensi", "id_entitas = id terkecil dalam entitasnya",
               lambda t: t["akun"].id_entitas.gt(t["akun"].id_pelanggan)),
        Aturan("A-11", "akun", "konsistensi", "kota, jenis kelamin, dan tahun lahir bernilai tunggal dalam satu entitas",
               atribut_bentrok, "tandai"),
        Aturan("A-12", "akun", "rentang", "tahun_lahir antara 1930 dan 2012, atau kosong",
               lambda t: t["akun"].tahun_lahir.notna() & ~t["akun"].tahun_lahir.between(1930, 2012), "tandai"),
    ]
    k.tabel = validasi.terapkan(aturan, k.tabel, "deduplikasi", k.mutu, k.karantina)
    _catat(k, "akun", "antara", "pelanggan", "pelanggan_web.csv; pelanggan_app.csv")


def l_pesanan(k: Keadaan) -> None:
    if "akun" in k.tabel:                 # langkah `pelanggan` aktif: transaksi diperkaya dengan id_entitas
        t, akun = k.tabel["transaksi"], k.tabel["akun"]
        k.tabel["transaksi"] = t.assign(id_entitas=t.id_pelanggan.map(akun.set_index("id_pelanggan").id_entitas))
        k.tabel = validasi.terapkan([rujukan("I-00", "transaksi", "id_pelanggan", "akun", "id_pelanggan")],
                                    k.tabel, "integrasi", k.mutu, k.karantina)
    k.tabel["pesanan"] = integrasi.tabel_pesanan(k.tabel["transaksi"], k.tabel["produk"])
    tol = k.cfg["ambang"]["toleransi_rupiah"]
    aturan = [
        unik("I-01", "pesanan", ["id_pesanan"]),
        rekonsiliasi("I-02", "pesanan", "jumlah n_baris pesanan = baris transaksi",
                     lambda t: t["pesanan"].n_baris.sum(), lambda t: len(t["transaksi"])),
        rekonsiliasi("I-03", "pesanan", "jumlah total_bayar pesanan = jumlah total_bayar transaksi",
                     lambda t: t["pesanan"].total_bayar.sum(), lambda t: t["transaksi"].total_bayar.sum(), tol),
        rekonsiliasi("I-04", "pesanan", "jumlah ongkir pesanan = jumlah ongkir transaksi (tidak dihitung ganda)",
                     lambda t: t["pesanan"].ongkir.sum(), lambda t: t["transaksi"].ongkir.sum(), tol),
        Aturan("I-05", "pesanan", "kelengkapan", "pesanan punya waktu sah", lambda t: t["pesanan"].waktu_wib.isna(), "tandai"),
    ]
    k.tabel = validasi.terapkan(aturan, k.tabel, "integrasi", k.mutu, k.karantina)
    _catat(k, "pesanan", "antara", "pesanan", "transaksi_m09; produk_m09")


def l_mart(k: Keadaan) -> None:
    t, pesanan, produk = k.tabel["transaksi"], k.tabel["pesanan"], k.tabel["produk"]
    k.tabel["dim_waktu"] = integrasi.dim_waktu(pesanan)
    k.tabel["dim_wilayah"] = integrasi.dim_wilayah(k.cfg)
    k.tabel["dim_produk"] = integrasi.dim_produk(produk, t, k.tabel.get("toko"))
    k.tabel["fakta_penjualan"] = integrasi.fakta_penjualan(t, pesanan)
    _catat(k, "dim_waktu", "mart", "mart", "pesanan_m09")
    _catat(k, "dim_wilayah", "mart", "mart", "config.yaml (kota_layanan)")
    _catat(k, "dim_produk", "mart", "mart", "produk_m09; transaksi_m09; toko_m07 (opsional)")
    _catat(k, "fakta_penjualan", "mart", "mart", "transaksi_m09; pesanan_m09")
    if "akun" in k.tabel:
        k.tabel["dim_pelanggan"] = integrasi.dim_pelanggan(k.tabel["akun"])
        _catat(k, "dim_pelanggan", "mart", "mart", "akun_m09")


def l_ringkasan(k: Keadaan) -> None:
    k.tabel["ringkasan_bulanan"] = integrasi.ringkasan_bulanan(
        k.tabel["fakta_penjualan"], k.tabel["dim_produk"], k.tabel["dim_wilayah"], k.tabel["dim_waktu"])
    _catat(k, "ringkasan_bulanan", "mart", "ringkasan", "fakta_penjualan; dim_produk; dim_wilayah; dim_waktu")


def aturan_keluar(cfg: dict, tabel: dict) -> list[Aturan]:
    """Pasca-kondisi mart: kunci, kunci asing, dan rekonsiliasi ke tabel antara."""
    F, tol = "fakta_penjualan", cfg["ambang"]["toleransi_rupiah"]
    selesai = lambda t: t["pesanan"][t["pesanan"].status.eq("selesai") & t["pesanan"].waktu_wib.notna()]  # noqa: E731
    aturan = [
        unik("P-01", F, ["id_pesanan", "baris_ke"]),
        unik("P-02", "dim_produk", ["kode_produk"]),
        unik("P-03", "dim_waktu", ["id_tanggal"]),
        rujukan("P-04", F, "kode_produk", "dim_produk", "kode_produk"),
        rujukan("P-05", F, "id_tanggal", "dim_waktu", "id_tanggal"),
        rujukan("P-06", F, "kota_tujuan", "dim_wilayah", "kota"),
        rekonsiliasi("P-07", F, "baris fakta = baris transaksi tanpa duplikat (tidak ada yang hilang saat digabung)",
                     lambda t: len(t[F]), lambda t: len(t["transaksi"])),
        rekonsiliasi("P-08", F, "jumlah total_bayar fakta = jumlah total_bayar pesanan",
                     lambda t: t[F].total_bayar.sum(), lambda t: t["pesanan"].total_bayar.sum(), tol),
        rekonsiliasi("P-09", F, "omzet fakta (masuk_omzet) = omzet pesanan selesai berwaktu sah",
                     lambda t: t[F].total_bayar[t[F].masuk_omzet].sum(), lambda t: selesai(t).total_bayar.sum(), tol),
        rekonsiliasi("P-10", F, "pesanan pada fakta = baris tabel pesanan",
                     lambda t: t[F].id_pesanan.nunique(), lambda t: len(t["pesanan"])),
        Aturan("P-11", F, "konsistensi", "nilai_barang + ongkir = total_bayar",
               lambda t: (t[F].nilai_barang + t[F].ongkir).ne(t[F].total_bayar)),
        Aturan("P-12", F, "kelengkapan", "baris fakta bertanggal diketahui", lambda t: t[F].id_tanggal.eq(0), "tandai"),
        Aturan("P-13", "dim_produk", "kelengkapan", "produk berasal dari katalog (bukan anggota tersirat)",
               lambda t: ~t["dim_produk"].produk_dikenal, "tandai"),
    ]
    if "dim_pelanggan" in tabel:
        aturan += [unik("P-14", "dim_pelanggan", ["id_entitas"]),
                   rujukan("P-15", F, "id_entitas", "dim_pelanggan", "id_entitas"),
                   Aturan("P-16", F, "kelengkapan", "baris fakta berpelanggan terdaftar",
                          lambda t: t[F].id_entitas.isna(), "tandai")]
    if "ringkasan_bulanan" in tabel:
        R = "ringkasan_bulanan"
        aturan += [unik("P-17", R, ["bulan", "provinsi", "kategori", "metrik"]),
                   rekonsiliasi("P-18", R, "omzet ringkasan = omzet fakta",
                                lambda t: t[R].nilai[t[R].metrik.eq("omzet")].sum(),
                                lambda t: t[F].total_bayar[t[F].masuk_omzet].sum(), tol),
                   Aturan("P-19", R, "kelengkapan", "kisi lengkap tanpa nilai kosong", lambda t: t[R].nilai.isna())]
    return aturan


def l_validasi_keluar(k: Keadaan) -> None:
    k.tabel = validasi.terapkan(aturan_keluar(k.cfg, k.tabel), k.tabel, "validasi_keluar", k.mutu, k.karantina)


def l_muat(k: Keadaan) -> None:
    antara = {"transaksi_m09": k.tabel["transaksi"], "produk_m09": k.tabel["produk"], "pesanan_m09": k.tabel["pesanan"]}
    if "akun" in k.tabel:
        antara["akun_m09"] = k.tabel["akun"]
    mart = {n: k.tabel[n] for n in muat.URUTAN_SQLITE if n in k.tabel}
    karantina = {n: pd.concat(b, ignore_index=True) for n, b in k.karantina.items()}
    k.info["lapisan"] = {"antara": antara, "mart": mart, "karantina": karantina}
    muat.terbitkan(k.info["lapisan"], k.cfg["_keluaran"])


LANGKAH: dict[str, Langkah] = {
    "ekstrak": Langkah("ekstrak", (), l_ekstrak),
    "validasi_masuk": Langkah("validasi_masuk", ("ekstrak",), l_validasi_masuk),
    "produk": Langkah("bersihkan", ("validasi_masuk",), l_produk),
    "transaksi": Langkah("bersihkan", ("validasi_masuk", "produk"), l_transaksi),
    "deduplikasi": Langkah("deduplikasi", ("transaksi",), l_deduplikasi),
    "pelanggan": Langkah("deduplikasi", ("validasi_masuk",), l_pelanggan),
    "pesanan": Langkah("integrasi", ("deduplikasi", "produk"), l_pesanan, sesudah=("pelanggan",)),
    "mart": Langkah("integrasi", ("pesanan",), l_mart),
    "ringkasan": Langkah("integrasi", ("mart",), l_ringkasan),
    "validasi_keluar": Langkah("validasi_keluar", ("mart",), l_validasi_keluar, sesudah=("ringkasan",)),
    "muat": Langkah("muat", ("validasi_keluar",), l_muat),
}


def urutan_jalan(aktif: list[str]) -> list[str]:
    """Urutan jalan langkah aktif dari deklarasi ketergantungan (pengurutan topologis)."""
    asing = [n for n in aktif if n not in LANGKAH]
    if asing:
        raise KeyError(f"langkah tidak dikenal: {asing}; yang tersedia: {list(LANGKAH)}")
    for n in aktif:
        kurang = [b for b in LANGKAH[n].butuh if b not in aktif]
        if kurang:
            raise ValueError(f"langkah '{n}' membutuhkan {kurang}, yang tidak aktif di konfigurasi")
    graf = {n: {*LANGKAH[n].butuh, *(s for s in LANGKAH[n].sesudah if s in aktif)} for n in aktif}
    urut = list(LANGKAH)                    # simpul yang setara diurutkan menurut deklarasi: hasilnya tetap
    ts, hasil = TopologicalSorter(graf), []
    ts.prepare()
    while ts.is_active():
        siap = sorted(ts.get_ready(), key=urut.index)
        hasil += siap
        ts.done(*siap)
    return hasil


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def versi_kode(cfg: dict) -> str:
    """Sidik sumber paket dan konfigurasi: run dengan kode atau konfigurasi lain dapat dibedakan."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    h.update(cfg["_berkas"].read_bytes())
    return h.hexdigest()[:12]


def tabel_sidik(lapisan: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    baris = []
    for nama_lapisan, isi in lapisan.items():
        for tabel, df in isi.items():
            baris.append({"lapisan": nama_lapisan, "tabel": tabel, "baris": len(df), "kolom": df.shape[1],
                          "kunci": "; ".join(KUNCI[tabel]), "sidik_isi": sidik_tabel(df, KUNCI[tabel])})
    return pd.DataFrame(baris)


def jalankan(cfg: dict) -> dict:
    """Jalankan seluruh langkah aktif. Mengembalikan metadata run; melempar galat bila run gagal."""
    keluaran: Path = cfg["_keluaran"]
    keluaran.mkdir(parents=True, exist_ok=True)
    k = Keadaan(cfg)
    run = {"run_id": uuid.uuid4().hex[:12], "mulai_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versi_paket": __version__, "versi_kode": versi_kode(cfg), "konfigurasi": cfg["_berkas"].name,
           "urutan_bersihkan": list(cfg["urutan_bersihkan"]),
           "pustaka": {"python": platform.python_version(), "pandas": pd.__version__},
           "langkah": [], "status": "berjalan"}
    try:
        for nama in urutan_jalan(list(cfg["langkah"])):
            mulai = time.perf_counter()
            LANGKAH[nama].fungsi(k)
            run["langkah"].append({"langkah": nama, "tahap": LANGKAH[nama].tahap,
                                   "detik": round(time.perf_counter() - mulai, 3)})
        run["status"] = "berhasil"
    except Exception as galat:
        run["status"], run["galat"] = "gagal", f"{type(galat).__name__}: {galat}"
        validasi.laporan_mutu(k.mutu).to_csv(keluaran / "mutu_gagal_m09.csv", index=False)
        raise
    finally:
        run["selesai_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run["sidik_masukan"] = k.info.get("sidik_masukan", {})
        if run["status"] == "berhasil":
            lapisan = k.info["lapisan"]
            sidik = tabel_sidik(lapisan)
            sidik.to_csv(keluaran / "sidik_m09.csv", index=False)
            validasi.laporan_mutu(k.mutu).to_csv(keluaran / "mutu_m09.csv", index=False)
            pd.DataFrame(k.lineage).to_csv(keluaran / "lineage_m09.csv", index=False)
            (keluaran / "mutu_gagal_m09.csv").unlink(missing_ok=True)
            run["baris"] = {"mentah": k.info["baris_mentah"],
                            **{l_: {t_: len(d) for t_, d in isi.items()} for l_, isi in lapisan.items()}}
            run["toko_m07_tersedia"] = k.tabel.get("toko") is not None
            run["sidik_keluaran"] = hashlib.sha256("".join(sidik.sidik_isi).encode()).hexdigest()
        (keluaran / "run_m09.json").write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        riwayat = keluaran / "riwayat_run_m09.csv"
        ringkas = {kk: run.get(kk, "") for kk in ["run_id", "mulai_utc", "selesai_utc", "status", "versi_kode", "sidik_keluaran"]}
        ringkas["sidik_masukan"] = hashlib.sha256(json.dumps(run["sidik_masukan"], sort_keys=True).encode()).hexdigest()[:12]
        pd.DataFrame([ringkas]).to_csv(riwayat, mode="a", header=not riwayat.exists(), index=False)
    return run