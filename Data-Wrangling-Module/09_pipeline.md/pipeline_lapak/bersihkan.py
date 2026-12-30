"""Tahap bersihkan: keputusan Modul 2-4 pada katalog produk dan transaksi.

Setiap fungsi murni: menerima tabel, mengembalikan tabel baru, tidak membaca
atau menulis berkas. Nilai teramati tidak ditimpa tanpa jejak: setiap kolom yang
diubah membawa kolom ``<kolom>_metode`` / ``<kolom>_status`` dan, bila
penulisannya diseragamkan, kolom ``<kolom>_asli``.

Empat langkah transaksi (``format``, ``koreksi_nilai``, ``imputasi_ongkir``,
``total_bayar``) ditulis agar dapat dijalankan dalam urutan yang ditentukan
``urutan_bersihkan`` di konfigurasi: masing-masing bekerja pada keadaan kolom
saat ia dipanggil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORMAT_WAKTU = {"iso_wib": "%Y-%m-%d %H:%M:%S",     # web
                "dmy_wib": "%d/%m/%Y %H:%M",        # web, tanpa detik
                "iso_utc": "%Y-%m-%dT%H:%M:%SZ"}    # aplikasi, UTC

KOLOM_PRODUK = ["kode_produk", "nama_produk", "id_toko", "nama_toko", "kategori", "harga_katalog_rp",
                "berat_gram", "provinsi_toko", "perlu_pendingin", "rating_toko", "rating_toko_status",
                "kategori_asli", "harga_katalog_asli", "berat_asli", "perlu_pendingin_asli"]


# ---------------------------------------------------------------------------
# Pembantu teks dan pemetaan
# ---------------------------------------------------------------------------
def kunci_teks(x: str) -> str:
    """Bentuk pembanding: huruf kecil (casefold) dan spasi dirapatkan. BUKAN nilai kanonik."""
    return " ".join(str(x).casefold().split())


def kunci_wilayah(x: str) -> str:
    """Pembanding wilayah: huruf kecil, tanpa awalan 'kota', tanpa spasi dan tanda baca."""
    x = kunci_teks(x).removeprefix("kota ")
    return "".join(c for c in x if c.isalnum())


def susun_peta(nilai: pd.Series, kanonik: list[str], khusus: dict, pembanding=kunci_teks) -> dict:
    """Peta nilai_asli -> nilai_kanonik: otomatis bila pembandingnya sama, selain itu dari ``khusus``."""
    acuan = {pembanding(k): k for k in kanonik}
    peta = {v: acuan[pembanding(v)] for v in nilai.dropna().unique() if pembanding(v) in acuan}
    return peta | {a: k for a, k in khusus.items()}


def petakan(nilai: pd.Series, peta: dict, kolom: str) -> pd.Series:
    """Terapkan peta; berhenti bila ada nilai yang belum terpetakan (tidak ada yang lolos diam-diam)."""
    belum = sorted(set(nilai.dropna().unique()) - set(peta))
    if belum:
        raise KeyError(f"{kolom}: {len(belum)} nilai belum terpetakan, misalnya {belum[:8]}; "
                       "tambahkan ke peta_khusus pada konfigurasi")
    return nilai.map(peta)


def angka(s: pd.Series) -> pd.Series:
    """Kolom teks atau nullable -> float64 (kosong menjadi NaN). Token tak dikenal menghentikan pipeline."""
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.where(s.astype("str").str.strip().ne(""))
    return pd.to_numeric(s, errors="raise").astype("float64")


def rupiah(teks: pd.Series) -> pd.Series:
    """'Rp1.330.500', '1.330.500,00', 'Rp 79.000', '74500' -> 1330500 (int64)."""
    bersih = (teks.str.replace("Rp", "", regex=False).str.strip()
                  .str.replace(r",00$", "", regex=True).str.replace(".", "", regex=False))
    return pd.to_numeric(bersih, errors="raise").astype("int64")


def gram(teks: pd.Series) -> pd.Series:
    """'250 g', '250gr', '0,25 kg', '0.25kg' -> 250. Koma DAN titik di sini pemisah desimal."""
    t = teks.str.strip().str.casefold()
    kg = t.str.endswith("kg")
    nilai = pd.to_numeric(t.str.replace(r"\s*(kg|gr|g)$", "", regex=True).str.replace(",", ".", regex=False),
                          errors="raise") * np.where(kg, 1000, 1)
    if not np.allclose(nilai, nilai.round()):
        raise ValueError("berat bukan gram bulat")
    return nilai.round().astype("int64")


# ---------------------------------------------------------------------------
# Katalog produk (K-04-005, K-02-010)
# ---------------------------------------------------------------------------
def bersihkan_produk(produk: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Katalog kanonik, satu baris per ``kode_produk``; kolom asli disimpan.

    Kategori kanonik = ejaan terbanyak di antara penulisan yang pembandingnya
    sama (bukan ``str.title()``); ``rating_toko`` 0,0 adalah penanda belum
    dinilai dan menjadi NaN.
    """
    kelompok = produk.kategori.map(kunci_teks)
    ejaan = produk.groupby(kelompok).kategori.agg(lambda s: s.value_counts().idxmax())
    kategori = produk.kategori.map(lambda v: ejaan[kunci_teks(v)])
    dingin = petakan(produk.perlu_pendingin, cfg["peta_khusus"]["perlu_pendingin"], "produk.perlu_pendingin")
    rating = pd.to_numeric(produk.rating_toko)
    penanda = rating.eq(0)
    hasil = pd.DataFrame({
        "kode_produk": produk.kode_produk, "nama_produk": produk.nama_produk,
        "id_toko": produk.id_toko, "nama_toko": produk.nama_toko, "kategori": kategori,
        "harga_katalog_rp": rupiah(produk.harga_katalog), "berat_gram": gram(produk.berat),
        "provinsi_toko": produk.provinsi_toko, "perlu_pendingin": dingin.astype(bool),
        "rating_toko": rating.mask(penanda).astype("float64"),
        "rating_toko_status": np.where(penanda, "penanda", "teramati"),
        "kategori_asli": produk.kategori, "harga_katalog_asli": produk.harga_katalog,
        "berat_asli": produk.berat, "perlu_pendingin_asli": produk.perlu_pendingin})
    return hasil[KOLOM_PRODUK]


# ---------------------------------------------------------------------------
# Transaksi: mengungkap penanda (K-02-001, 004, 005, 006, 008)
# ---------------------------------------------------------------------------
def _ungkap(teks: pd.Series, teks_penanda: list, penanda_angka: list, berlaku: pd.Series):
    kosong = teks.str.strip().eq("")
    penanda_teks = teks.isin(teks_penanda)
    nilai = pd.to_numeric(teks.mask(kosong | penanda_teks), errors="raise")
    penanda = penanda_teks | nilai.isin(penanda_angka)
    nilai = nilai.mask(penanda)
    if (nilai.notna() & ~berlaku).any():
        raise ValueError(f"{teks.name}: ada nilai pada baris yang tidak berlaku")
    status = pd.Series(np.select([~berlaku, nilai.notna(), penanda],
                                 ["tidak_berlaku", "teramati", "penanda"], "kosong"), index=teks.index)
    return nilai, status


def ungkap_penanda(mentah: pd.DataFrame) -> pd.DataFrame:
    """Sel kosong dan penanda menjadi NaN, dengan status per sel. Tidak ada yang diisi di sini."""
    t = mentah.copy()
    status = mentah.status.str.lower()
    aturan = {"ongkir": (["-"], [], pd.Series(True, index=mentah.index)),
              "lama_kirim_hari": ([], [999, -1], status.isin(["selesai", "dikembalikan"])),
              "rating_ulasan": ([], [0], status.eq("selesai"))}
    for kolom, (teks_penanda, penanda_angka, berlaku) in aturan.items():
        t[kolom], t[f"{kolom}_status"] = _ungkap(mentah[kolom], teks_penanda, penanda_angka, berlaku)
    t["lama_kirim_hari"] = t.lama_kirim_hari.astype("Int64")
    t["rating_ulasan"] = t.rating_ulasan.astype("Int64")
    tamu = mentah.id_pelanggan.eq("") & mentah.kanal.eq("web")
    if (mentah.id_pelanggan.eq("") & ~tamu).any():
        raise ValueError("id_pelanggan kosong di luar kanal web")
    t["id_pelanggan"] = mentah.id_pelanggan.mask(tamu)
    t["id_pelanggan_status"] = np.where(tamu, "tidak_berlaku", "teramati")
    t["pembeli_tamu"] = tamu
    return t


# ---------------------------------------------------------------------------
# Langkah `format` (K-04-001 .. K-04-004)
# ---------------------------------------------------------------------------
def urai_waktu(teks: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Urai waktu dengan format eksplisit; UTC -> Asia/Jakarta naif. Berhenti bila ada yang tidak cocok."""
    waktu = pd.Series(pd.NaT, index=teks.index, dtype="datetime64[us]")
    nama = pd.Series(pd.NA, index=teks.index, dtype="str")
    for f, pola in FORMAT_WAKTU.items():
        w = pd.to_datetime(teks, format=pola, errors="coerce")
        if f == "iso_utc":
            w = w.dt.tz_localize("UTC").dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
        isi = w.notna() & waktu.isna()
        waktu[isi], nama[isi] = w[isi], f
    if nama.isna().any():
        raise ValueError(f"{int(nama.isna().sum())} waktu tidak cocok dengan format mana pun: "
                         f"{teks[nama.isna()].unique()[:5]}")
    return waktu, nama


def langkah_format(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Status, metode bayar, kota, provinsi, waktu, dan diskon ke bentuk kanonik."""
    t = t.copy()
    kota_layanan, khusus = cfg["kota_layanan"], cfg["peta_khusus"]
    peta = {"status": {s: s.lower() for s in t.status.unique()},
            "metode_bayar": susun_peta(t.metode_bayar, cfg["kategori_bayar"], khusus["metode_bayar"]),
            "kota_tujuan": susun_peta(t.kota_tujuan, list(kota_layanan), khusus["kota"], kunci_wilayah),
            "provinsi_tujuan": susun_peta(t.provinsi_tujuan, sorted(set(kota_layanan.values())),
                                          khusus["provinsi"], kunci_wilayah)}
    for kolom, p in peta.items():
        t[f"{kolom}_asli"] = t[kolom]
        t[kolom] = petakan(t[kolom], p, f"transaksi.{kolom}")

    waktu, nama = urai_waktu(t.waktu_pesan)
    awal, akhir = pd.Timestamp(cfg["masa_operasi"]["awal"]), pd.Timestamp(cfg["masa_operasi"]["akhir"])
    di_luar = ~waktu.between(awal, akhir)
    t["waktu_wib"] = waktu.mask(di_luar)
    t["waktu_format_asli"] = nama
    t["waktu_status_m04"] = np.where(di_luar, "di_luar_rentang", "valid")

    diskon = angka(t.diskon_persen)
    pecahan = diskon.gt(0) & diskon.lt(1)
    t["diskon_persen_asli"] = t.diskon_persen
    t["diskon_persen"] = diskon.where(~pecahan, (diskon * 100).round(6))
    t["diskon_persen_metode"] = np.where(pecahan, "pecahan_dikali_100", "teramati")
    return t


# ---------------------------------------------------------------------------
# Langkah `koreksi_nilai` (K-03-001, 003, 004, 005, 006)
# ---------------------------------------------------------------------------
def langkah_koreksi_nilai(t: pd.DataFrame, harga_katalog: pd.Series, cfg: dict) -> pd.DataFrame:
    """Harga x100 dibagi 100; jumlah negatif dibalik tandanya bila didukung bukti, selain itu dikosongkan.

    ``harga_katalog``: Series rupiah berindeks ``kode_produk``. Pembelian grosir dan
    lama kirim panjang adalah pencilan sah: diberi status, nilainya tidak diubah.
    """
    t = t.copy()
    a = cfg["ambang"]
    jumlah, harga, total = angka(t.jumlah), angka(t.harga_satuan), angka(t.total_bayar)
    diskon = angka(t.diskon_persen)
    diskon = diskon.where(~diskon.between(0, 1, inclusive="neither"), diskon * 100)   # pecahan dibaca sebagai persen
    ongkir = angka(t.ongkir)
    teramati = t.ongkir_status.eq("teramati")

    salah_harga = (harga / t.kode_produk.map(harga_katalog)).eq(a["rasio_harga_salah"])
    harga_baru = harga.where(~salah_harga, harga / a["rasio_harga_salah"])

    negatif = jumlah.lt(0)
    nilai_barang = jumlah.abs() * harga_baru * (1 - diskon / 100)
    cocok_mutlak = (total - (nilai_barang + ongkir)).abs().le(a["toleransi_rupiah"])
    turunan = total - nilai_barang                       # ongkir yang tersirat bila |jumlah| benar
    turunan_sah = turunan.ge(0) & turunan.round().mod(a["kelipatan_ongkir"]).eq(0)
    bukti = negatif & np.where(teramati, cocok_mutlak, turunan_sah)
    kosongkan = negatif & ~bukti
    grosir = jumlah.ge(a["grosir_minimum"])

    t["harga_satuan"] = harga_baru
    t["harga_satuan_metode"] = np.where(salah_harga, "koreksi_bagi_100", "teramati")
    t["harga_satuan_status_m03"] = np.where(salah_harga, "kesalahan_dikoreksi", "wajar")
    t["jumlah"] = jumlah.abs().astype("Int64").mask(kosongkan)
    t["jumlah_metode"] = np.select([bukti, kosongkan], ["koreksi_tanda", "dikosongkan"], "teramati")
    t["jumlah_status_m03"] = np.select([bukti, kosongkan, grosir],
                                       ["kesalahan_dikoreksi", "kesalahan_dikosongkan", "pencilan_sah"], "wajar")
    t["pembelian_grosir"] = grosir.astype(bool)

    lama = t.lama_kirim_hari.astype("Float64")
    pagar = lama.quantile(.75) + 1.5 * (lama.quantile(.75) - lama.quantile(.25))
    panjang = lama.gt(pagar).fillna(False).astype(bool)
    t["lama_kirim_hari_status_m03"] = np.select([lama.isna().to_numpy(dtype=bool), panjang],
                                                ["tidak_berlaku", "pencilan_sah"], "wajar")
    return t


# ---------------------------------------------------------------------------
# Langkah `imputasi_ongkir` (K-02-002, K-02-003)
# ---------------------------------------------------------------------------
def langkah_imputasi_ongkir(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Ongkir hilang: deduktif dari identitas total_bayar bila sah, selain itu median provinsi.

    Fungsi ini memakai jumlah, harga, diskon, dan provinsi SEPERTI ADANYA saat
    dipanggil. Bila dipanggil sebelum koreksi nilai, baris berharga x100, berjumlah
    negatif, atau berdiskon pecahan gagal prasyarat deduktif dan jatuh ke median.
    """
    t = t.copy()
    a = cfg["ambang"]
    jumlah, harga, diskon, total = angka(t.jumlah), angka(t.harga_satuan), angka(t.diskon_persen), angka(t.total_bayar)
    ongkir = angka(t.ongkir)
    turunan = total - jumlah * harga * (1 - diskon / 100)
    prasyarat = jumlah.ge(1) & ~diskon.between(0, 1, inclusive="neither")
    sah = (prasyarat & turunan.ge(0) & turunan.round().mod(a["kelipatan_ongkir"]).eq(0)).fillna(False)
    isi_deduktif = ongkir.isna() & sah
    median = ongkir.groupby(t.provinsi_tujuan).transform("median").fillna(ongkir.median())
    isi_median = ongkir.isna() & ~sah
    t["ongkir"] = ongkir.where(~isi_deduktif, turunan.round()).where(~isi_median, median)
    t["ongkir_metode"] = np.select([isi_deduktif, isi_median], ["deduktif", "median_provinsi"], "teramati")
    return t


# ---------------------------------------------------------------------------
# Langkah `total_bayar` (K-04-007)
# ---------------------------------------------------------------------------
def langkah_total_bayar(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """total_bayar yang lebih tepat ``selisih_total`` dari rumus dikoreksi, hanya bila ongkirnya teramati."""
    t = t.copy()
    a = cfg["ambang"]
    total = angka(t.total_bayar)
    rumus = angka(t.jumlah) * angka(t.harga_satuan) * (1 - angka(t.diskon_persen) / 100) + angka(t.ongkir)
    selisih = (total - rumus).round(2)
    teramati = t.ongkir_metode.eq("teramati")
    cocok = selisih.abs().le(a["toleransi_rupiah"]) & teramati
    lebih = (selisih - a["selisih_total"]).abs().le(a["toleransi_rupiah"]) & teramati
    t["total_bayar_asli"] = t.total_bayar
    t["total_bayar"] = total.where(~lebih, total - a["selisih_total"])
    t["total_bayar_metode"] = np.where(lebih, "koreksi_kurang_10000", "teramati")
    t["total_bayar_status_m04"] = np.select([lebih, cocok], ["kesalahan_dikoreksi", "wajar"], "tidak_dapat_diperiksa")
    return t


LANGKAH = {"format": lambda t, k, cfg: langkah_format(t, cfg),
           "koreksi_nilai": lambda t, k, cfg: langkah_koreksi_nilai(t, k, cfg),
           "imputasi_ongkir": lambda t, k, cfg: langkah_imputasi_ongkir(t, cfg),
           "total_bayar": lambda t, k, cfg: langkah_total_bayar(t, cfg)}


def bersihkan_transaksi(mentah: pd.DataFrame, produk: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Jalankan keempat langkah menurut ``cfg['urutan_bersihkan']``; jumlah dan urutan baris tidak berubah."""
    harga_katalog = pd.Series(produk.harga_katalog_rp.to_numpy(), index=produk.kode_produk)
    t = ungkap_penanda(mentah)
    for nama in cfg["urutan_bersihkan"]:
        t = LANGKAH[nama](t, harga_katalog, cfg)
    t["produk_dikenal"] = t.kode_produk.isin(produk.kode_produk)
    t["baris_m03"] = np.arange(len(t))            # posisi baris pada berkas mentah: jejak setiap baris
    if len(t) != len(mentah):
        raise AssertionError("bersihkan_transaksi mengubah jumlah baris")
    return t
