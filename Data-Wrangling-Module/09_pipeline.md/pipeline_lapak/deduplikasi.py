"""Tahap deduplikasi: duplikat transaksi, duplikat pelanggan, dan resolusi entitas.

Duplikat tidak dihapus diam-diam: fungsi di sini hanya MENANDAI baris yang
berlebih; tahap validasi memindahkannya ke karantina beserta alasannya, dan
rekonsiliasi ``masuk = keluar + karantina`` diperiksa sesudahnya.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from . import bersihkan

KOLOM_AKUN = ["id_pelanggan", "sumber", "nama", "email", "no_hp", "kota", "provinsi", "jenis_kelamin",
              "tanggal_daftar", "tahun_lahir", "id_entitas", "duplikat", "nama_asli", "no_hp_asli",
              "jenis_kelamin_asli", "tanggal_daftar_asli", "lahir_asli", "salinan_eksak_dibuang"]


# ---------------------------------------------------------------------------
# Transaksi (K-04-006)
# ---------------------------------------------------------------------------
def tandai_duplikat_transaksi(mentah: pd.DataFrame, pola_id_salinan: str) -> pd.DataFrame:
    """Per baris mentah: apakah ia salinan yang dibuang, jenisnya, dan baris yang dipertahankan.

    Kelompok kembar = baris yang identik pada semua kolom selain ``id_pesanan``.
    Di setiap kelompok dipertahankan baris ber-id biasa yang paling awal; salinan
    eksak (id sama) dan salinan dekat (id berpola ``pola_id_salinan``) ditandai.
    Mengembalikan tabel sejajar ``mentah``: ``dibuang``, ``jenis``, ``posisi_tetap``,
    ``id_pesanan_dipertahankan``.
    """
    tanpa_id = [k for k in mentah.columns if k != "id_pesanan"]
    grup = mentah.groupby(tanpa_id, sort=False).ngroup()
    nomor_9 = mentah.id_pesanan.str.fullmatch(pola_id_salinan)
    urutan = pd.DataFrame({"grup": grup, "nomor_9": nomor_9, "posisi": np.arange(len(mentah))})
    pertahankan = urutan.sort_values(["grup", "nomor_9", "posisi"]).groupby("grup").posisi.first()
    posisi_tetap = grup.map(pertahankan).to_numpy()
    dibuang = posisi_tetap != np.arange(len(mentah))
    id_tetap = mentah.id_pesanan.to_numpy()[posisi_tetap]
    jenis = np.where(~dibuang, "", np.where(mentah.id_pesanan.to_numpy() == id_tetap, "eksak", "dekat"))
    if (nomor_9.to_numpy() & ~dibuang).any():
        raise AssertionError("ada id berpola salinan yang dipertahankan; periksa pola_id_salinan")
    return pd.DataFrame({"dibuang": dibuang, "jenis": jenis, "posisi_tetap": posisi_tetap,
                         "id_pesanan_dipertahankan": id_tetap}, index=mentah.index)


# ---------------------------------------------------------------------------
# Pelanggan (K-04-010 .. K-04-012) -- Tugas Individu
# ---------------------------------------------------------------------------
def normal_hp(teks: pd.Series) -> pd.Series:
    """Nomor HP Indonesia -> E.164 (+628...). Berhenti bila ada nomor di luar pola."""
    digit = teks.str.replace(r"\D", "", regex=True).str.replace(r"^0", "62", regex=True)
    e164 = "+" + digit
    salah = ~e164.str.fullmatch(r"\+628\d{7,11}")
    if salah.any():
        raise ValueError(f"{int(salah.sum())} nomor tidak dapat dinormalisasi: {teks[salah].unique()[:5]}")
    return e164


def kunci_nama(teks: pd.Series) -> pd.Series:
    """Nama untuk dibandingkan: huruf kecil, spasi dirapatkan."""
    return teks.str.casefold().str.strip().str.replace(r"\s+", " ", regex=True)


def komponen(simpul: list[str], tepi: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find: setiap simpul -> akar komponennya (id terkecil); *transitive closure*."""
    induk = {s: s for s in simpul}

    def akar(x: str) -> str:
        while induk[x] != x:
            induk[x] = induk[induk[x]]
            x = induk[x]
        return x

    for a, b in tepi:
        ra, rb = akar(a), akar(b)
        if ra != rb:
            induk[max(ra, rb)] = min(ra, rb)
    return {s: akar(s) for s in simpul}


FORMAT_TGL_WEB = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
                  "%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y")


def rapikan(teks: pd.Series) -> pd.Series:
    """Spasi tepi dibuang dan spasi ganda dirapatkan; huruf tidak diubah."""
    return teks.str.split().str.join(" ")


def urai_tanggal(teks: pd.Series, formats: tuple[str, ...], nama: str) -> pd.Series:
    """Urai tanggal dengan format eksplisit satu per satu; kosong menjadi NaT, yang tak cocok menghentikan."""
    hasil = pd.Series(pd.NaT, index=teks.index, dtype="datetime64[us]")
    for pola in formats:
        w = pd.to_datetime(teks, format=pola, errors="coerce")
        isi = w.notna() & hasil.isna()
        hasil[isi] = w[isi]
    gagal = hasil.isna() & teks.str.strip().ne("")
    if gagal.any():
        raise ValueError(f"{nama}: {int(gagal.sum())} nilai tidak cocok format mana pun: {teks[gagal].unique()[:5]}")
    return hasil


def jaro_winkler(a: str, b: str) -> float:
    """Kemiripan Jaro-Winkler (0 sampai 1), awalan paling banyak 4 huruf, bobot 0,1."""
    if a == b:
        return 1.0
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    jarak = max(max(na, nb) // 2 - 1, 0)
    cocok_a, cocok_b, m = [False] * na, [False] * nb, 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - jarak), min(nb, i + jarak + 1)):
            if not cocok_b[j] and b[j] == ca:
                cocok_a[i] = cocok_b[j] = True
                m += 1
                break
    if m == 0:
        return 0.0
    salah, j = 0, 0
    for i in range(na):
        if cocok_a[i]:
            while not cocok_b[j]:
                j += 1
            salah += a[i] != b[j]
            j += 1
    jaro = (m / na + m / nb + (m - salah // 2) / m) / 3
    if jaro <= 0.7:
        return jaro
    awalan = 0
    for ca, cb in zip(a[:4], b[:4]):
        if ca != cb:
            break
        awalan += 1
    return jaro + awalan * 0.1 * (1 - jaro)


def inisial_cocok(x: str, y: str) -> bool:
    """Nama sama kata demi kata; satu kata boleh berupa inisial dari kata pasangannya ('b. santoso' = 'budi santoso')."""
    tx, ty = x.replace(".", " ").split(), y.replace(".", " ").split()
    if not tx or len(tx) != len(ty):
        return False
    for u, v in zip(tx, ty):
        if u == v or (len(u) == 1 and v.startswith(u)) or (len(v) == 1 and u.startswith(v)):
            continue
        return False
    return True


def nama_cocok(x: str, y: str, ambang: float) -> bool:
    """Nama sudah berbentuk ``kunci_nama``: cocok bila Jaro-Winkler >= ambang atau inisial cocok."""
    return jaro_winkler(x, y) >= ambang or inisial_cocok(x, y)


def _kota(kota: pd.Series, cfg: dict) -> pd.Series:
    peta = bersihkan.susun_peta(kota, list(cfg["kota_layanan"]), cfg["peta_khusus"]["kota"], bersihkan.kunci_wilayah)
    return bersihkan.petakan(kota, peta, "pelanggan.kota")


def _jenis_kelamin(teks: pd.Series, peta: dict, nama: str) -> pd.Series:
    """L atau P; penulisan kosong menjadi NA."""
    hasil = bersihkan.petakan(teks, peta, nama)
    return hasil.where(hasil.ne(""))


def _akun_web(web: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    khusus = cfg["peta_khusus"]
    peta_prov = bersihkan.susun_peta(web.provinsi, sorted(set(cfg["kota_layanan"].values())), khusus["provinsi"],
                                     bersihkan.kunci_wilayah)
    lahir = urai_tanggal(web.tgl_lahir, ("%Y-%m-%d",), "tgl_lahir")
    lahir = lahir.mask(lahir.eq(pd.Timestamp(cfg["penanda"]["tanggal_lahir"])))
    return pd.DataFrame({
        "id_pelanggan": web.id_pelanggan, "sumber": "web", "nama": rapikan(web.nama).str.title(),
        "email": web.email.str.strip().str.lower(), "no_hp": normal_hp(web.no_hp), "kota": _kota(web.kota, cfg),
        "provinsi": bersihkan.petakan(web.provinsi, peta_prov, "pelanggan_web.provinsi"),
        "jenis_kelamin": _jenis_kelamin(web.jenis_kelamin, khusus["jenis_kelamin"], "pelanggan_web.jenis_kelamin"),
        "tanggal_daftar": urai_tanggal(web.tgl_daftar, FORMAT_TGL_WEB, "tgl_daftar"),
        "tahun_lahir": lahir.dt.year.astype("Int64"), "nama_asli": web.nama, "no_hp_asli": web.no_hp,
        "jenis_kelamin_asli": web.jenis_kelamin, "tanggal_daftar_asli": web.tgl_daftar, "lahir_asli": web.tgl_lahir,
        "salinan_eksak_dibuang": web.salinan_eksak_dibuang.astype("int64")}).reset_index(drop=True)


def _akun_app(app: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    kota = _kota(app.city, cfg)
    waktu, _ = bersihkan.urai_waktu(app.registered_at)
    lahir = pd.to_numeric(app.birth_year.where(app.birth_year.str.strip().ne("")), errors="raise")
    if not (lahir.dropna() % 1 == 0).all():
        raise ValueError("birth_year: ada nilai yang bukan bilangan bulat")
    return pd.DataFrame({
        "id_pelanggan": app.customer_id, "sumber": "app", "nama": rapikan(app.full_name).str.title(),
        "email": app.email_address.str.strip().str.lower(), "no_hp": normal_hp(app.phone), "kota": kota,
        "provinsi": kota.map(cfg["kota_layanan"]),
        "jenis_kelamin": _jenis_kelamin(app.gender, cfg["peta_khusus"]["jenis_kelamin"], "pelanggan_app.gender"),
        "tanggal_daftar": waktu, "tahun_lahir": lahir.astype("Int64"), "nama_asli": app.full_name,
        "no_hp_asli": app.phone, "jenis_kelamin_asli": app.gender, "tanggal_daftar_asli": app.registered_at,
        "lahir_asli": app.birth_year, "salinan_eksak_dibuang": 0}).reset_index(drop=True)


def _tautan(w: pd.DataFrame, p: pd.DataFrame, kunci: list[str], ambang: float | None = None) -> pd.DataFrame:
    """Pasangan web-aplikasi sekunci yang didukung: hari daftar WIB sama dan tahun lahir tidak bertentangan."""
    kolom = ["id_pelanggan", "hr", "tahun_lahir", "kunci_nama"]
    k = w[[*kunci, *kolom]].merge(p[[*kunci, *kolom]], on=kunci, suffixes=("_w", "_a"))
    bentrok = (k.tahun_lahir_w.notna() & k.tahun_lahir_a.notna() & k.tahun_lahir_w.ne(k.tahun_lahir_a)).fillna(False)
    diterima = k.hr_w.eq(k.hr_a) & ~bentrok.astype(bool)
    if ambang is not None:
        nama = pd.Series([nama_cocok(x, y, ambang) for x, y in zip(k.kunci_nama_w, k.kunci_nama_a)], index=k.index, dtype=bool)
        diterima = diterima & nama
    return k[diterima]


def satukan_pelanggan(web: pd.DataFrame, app: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Akun web (tanpa salinan eksak) + akun aplikasi dalam satu skema kanonik, dengan ``id_entitas``.

    Masukan: ``web`` SUDAH tanpa salinan eksak (karantina dilakukan tahap validasi) dan
    membawa kolom ``salinan_eksak_dibuang``; ``app`` mentah. Keluaran: satu baris per
    id sumber dengan kolom ``KOLOM_AKUN`` (kontrak ``pelanggan_m04``).

    Aturan tautan (K-04-010 .. K-04-012): web-web bila nomor HP E.164 sama dan nama
    cocok (Jaro-Winkler >= ambang atau inisial cocok); web-aplikasi bertingkat (HP,
    lalu email lokal, lalu nama sekota), masing-masing hanya diterima bila tanggal
    daftar WIB sama dan tahun lahir tidak bertentangan; lalu *transitive closure*.

    ``id_entitas`` berlabel ``E-nnnnn``: nomor urut akar komponen (id terkecil) pada urutan
    seluruh id aplikasi lebih dulu, lalu seluruh id web, tiap sumber urut menurut id.
    """
    a = cfg["ambang"]
    akun = pd.concat([_akun_web(web, cfg), _akun_app(app, cfg)], ignore_index=True)
    fitur = akun.assign(hari=akun.tanggal_daftar.dt.normalize(), hr=akun.tanggal_daftar.dt.normalize(),
                        kunci_nama=kunci_nama(akun.nama), email_lokal=akun.email.str.split("@").str[0])
    w, p = fitur[fitur.sumber.eq("web")], fitur[fitur.sumber.eq("app")]

    tepi, kembar = [], []
    for _, g in w.groupby("no_hp", sort=False):
        for i, j in combinations(range(len(g)), 2):
            if nama_cocok(g.kunci_nama.iat[i], g.kunci_nama.iat[j], a["jaro_winkler_nama"]):
                kembar.append((g.id_pelanggan.iat[i], g.id_pelanggan.iat[j]))
    tepi += kembar
    for tingkat in (_tautan(w, p, ["no_hp"]),
                    _tautan(w[w.email_lokal.ne("")], p[p.email_lokal.ne("")], ["email_lokal"]),
                    _tautan(w, p, ["kota", "hari"], a["jaro_winkler_nama_sekota"])):
        tepi += list(zip(tingkat.id_pelanggan_w, tingkat.id_pelanggan_a))

    akar = komponen(list(akun.id_pelanggan), tepi)
    urutan = pd.concat([akun.id_pelanggan[akun.sumber.eq("app")].sort_values(),
                        akun.id_pelanggan[akun.sumber.eq("web")].sort_values()])
    label = {i: f"E-{n:05d}" for n, i in enumerate(urutan, start=1)}
    akun["id_entitas"] = akun.id_pelanggan.map(akar).map(label)
    daftar = akun.set_index("id_pelanggan").tanggal_daftar
    ulang = {max(pasangan, key=lambda i: (daftar[i], i)) for pasangan in kembar}
    akun["duplikat"] = akun.id_pelanggan.isin(ulang)
    return akun[KOLOM_AKUN]
