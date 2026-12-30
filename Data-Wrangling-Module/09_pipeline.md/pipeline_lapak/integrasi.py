"""Tahap integrasi: tabel pesanan, dimensi, fakta, dan ringkasan bulanan.

Butir setiap tabel dinyatakan pada docstring fungsinya. Fakta berbutir baris
pesanan; ukuran berbutir pesanan (waktu pesanan, masuk omzet atau tidak)
disiarkan ke baris sebagai atribut, bukan sebagai ukuran yang dijumlah.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAK_DIKENAL = "Tidak dikenal"
ID_TANGGAL_TAK_DIKETAHUI = 0
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

KOLOM_PESANAN = ["id_pesanan", "kanal", "id_pelanggan", "id_entitas", "pembeli_tamu", "waktu_wib", "bulan",
                 "kota_tujuan", "provinsi_tujuan", "kurir", "metode_bayar", "status",
                 "n_baris", "n_unit", "n_kategori", "nilai_barang", "ongkir", "total_bayar",
                 "ada_grosir", "ada_produk_tak_dikenal"]
KOLOM_FAKTA = ["id_pesanan", "baris_ke", "id_tanggal", "kode_produk", "id_pelanggan", "id_entitas", "kota_tujuan",
               "kanal", "metode_bayar", "kurir", "status", "waktu_pesanan", "masuk_omzet", "pembeli_tamu",
               "pembelian_grosir", "produk_dikenal", "jumlah", "harga_satuan", "diskon_persen",
               "nilai_barang", "ongkir", "total_bayar", "rating_ulasan"]
KOLOM_RINGKASAN = ["bulan", "provinsi", "kategori", "metrik", "nilai"]


def bulat(s: pd.Series) -> pd.Series:
    """Rupiah disimpan sebagai bilangan bulat agar jumlahnya eksak; berhenti bila ada pecahan."""
    if not (s.dropna() % 1 == 0).all():
        raise ValueError(f"{s.name}: ada nilai rupiah pecahan")
    return s.astype("int64")


# ---------------------------------------------------------------------------
# Butir pesanan (K-06-001, K-06-002, K-06-003)
# ---------------------------------------------------------------------------
def tabel_pesanan(t: pd.DataFrame, produk: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per ``id_pesanan`` (kontrak ``pesanan_m06``), urutan kemunculan pertama.

    Waktu pesanan = waktu sah paling awal di antara barisnya; ongkir dan total
    pesanan = jumlah barisnya (ongkir berbutir baris dan sudah termuat di total).
    """
    b = t.merge(produk[["kode_produk", "kategori"]], on="kode_produk", how="left", validate="many_to_one")
    b["nilai_barang"] = b.total_bayar - b.ongkir
    b["tak_dikenal"] = ~b.produk_dikenal
    if "id_entitas" not in b.columns:
        b["id_entitas"] = pd.Series(pd.NA, index=b.index, dtype="str")
    p = (b.groupby("id_pesanan", sort=False)
           .agg(kanal=("kanal", "first"), id_pelanggan=("id_pelanggan", "first"),
                id_entitas=("id_entitas", "first"), pembeli_tamu=("pembeli_tamu", "first"),
                waktu_wib=("waktu_wib", "min"), kota_tujuan=("kota_tujuan", "first"),
                provinsi_tujuan=("provinsi_tujuan", "first"), kurir=("kurir", "first"),
                metode_bayar=("metode_bayar", "first"), status=("status", "first"),
                n_baris=("baris_ke", "size"), n_unit=("jumlah", "sum"),
                n_kategori=("kategori", lambda s: s.nunique(dropna=False)),
                nilai_barang=("nilai_barang", "sum"), ongkir=("ongkir", "sum"),
                total_bayar=("total_bayar", "sum"), ada_grosir=("pembelian_grosir", "any"),
                ada_produk_tak_dikenal=("tak_dikenal", "any"))
           .reset_index())
    jumlah_kosong = b.jumlah.isna().groupby(b.id_pesanan).any()
    p["n_unit"] = p.n_unit.astype("Int64").mask(p.id_pesanan.map(jumlah_kosong).to_numpy())
    p["bulan"] = p.waktu_wib.dt.strftime("%Y-%m")
    p = p[KOLOM_PESANAN]
    if "id_entitas" not in t.columns:
        p = p.drop(columns="id_entitas")
    return p


# ---------------------------------------------------------------------------
# Dimensi
# ---------------------------------------------------------------------------
def dim_waktu(pesanan: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per tanggal kalender (WIB) dalam rentang data, ditambah anggota "tidak diketahui".

    Kelengkapan minggu dan bulan DIHITUNG dari hari yang tercakup rentang data,
    bukan diandaikan. ``id_tanggal`` = YYYYMMDD; 0 untuk pesanan tanpa waktu sah.
    """
    hari = pd.date_range(pesanan.waktu_wib.min().normalize(), pesanan.waktu_wib.max().normalize(), freq="D")
    d = pd.DataFrame({"tanggal": hari})
    d["id_tanggal"] = d.tanggal.dt.strftime("%Y%m%d").astype("int64")
    d["tahun"] = d.tanggal.dt.year.astype("Int64")
    d["bulan"] = d.tanggal.dt.strftime("%Y-%m")
    d["minggu"] = (d.tanggal - pd.to_timedelta(d.tanggal.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    d["hari_ke"] = d.tanggal.dt.dayofweek.astype("Int64")                 # 0 = Senin
    d["nama_hari"] = d.tanggal.dt.dayofweek.map(dict(enumerate(NAMA_HARI)))
    d["akhir_pekan"] = d.tanggal.dt.dayofweek.ge(5).astype("boolean")
    d["hari_dalam_bulan"] = d.tanggal.dt.days_in_month.astype("Int64")
    d["bulan_lengkap"] = d.groupby("bulan").tanggal.transform("size").eq(d.tanggal.dt.days_in_month).astype("boolean")
    d["minggu_lengkap"] = d.groupby("minggu").tanggal.transform("size").eq(7).astype("boolean")
    d["tanggal"] = d.tanggal.dt.strftime("%Y-%m-%d")
    kolom = ["id_tanggal", "tanggal", "tahun", "bulan", "minggu", "hari_ke", "nama_hari", "akhir_pekan",
             "hari_dalam_bulan", "bulan_lengkap", "minggu_lengkap"]
    tak = pd.DataFrame([{k: pd.NA for k in kolom} | {"id_tanggal": ID_TANGGAL_TAK_DIKETAHUI}]).astype(d[kolom].dtypes.to_dict())
    return pd.concat([tak, d[kolom]], ignore_index=True)


def dim_wilayah(cfg: dict) -> pd.DataFrame:
    """Satu baris per kota layanan (data acuan dari konfigurasi)."""
    return (pd.DataFrame({"kota": list(cfg["kota_layanan"]), "provinsi": list(cfg["kota_layanan"].values())})
            .sort_values("kota").reset_index(drop=True))


def dim_produk(produk: pd.DataFrame, t: pd.DataFrame, toko: pd.DataFrame | None) -> pd.DataFrame:
    """Satu baris per ``kode_produk``: katalog + anggota tersirat untuk kode di luar katalog.

    ``provinsi_asal`` dan ``rating_katalog`` adalah atribut BARIS PRODUK (di katalog
    keduanya berbeda antarproduk satu toko), sehingga tidak dinamai atribut toko.
    Atribut toko yang sebenarnya (``toko_*``) hanya berasal dari profil toko Modul 7;
    tanpa sumber itu nilainya kosong, bukan ditebak dari katalog.
    """
    d = (produk[["kode_produk", "nama_produk", "kategori", "id_toko", "nama_toko", "harga_katalog_rp",
                 "berat_gram", "perlu_pendingin", "provinsi_toko", "rating_toko"]]
         .rename(columns={"provinsi_toko": "provinsi_asal", "rating_toko": "rating_katalog"}))
    d["harga_katalog_rp"] = d.harga_katalog_rp.astype("Int64")
    d["berat_gram"] = d.berat_gram.astype("Int64")
    d["perlu_pendingin"] = d.perlu_pendingin.astype("boolean")
    d["produk_dikenal"] = True
    asing = sorted(set(t.kode_produk[~t.produk_dikenal]))
    tersirat = pd.DataFrame({"kode_produk": asing, "kategori": TAK_DIKENAL, "produk_dikenal": False})
    d = pd.concat([d, tersirat], ignore_index=True)
    profil = ["kota", "provinsi", "rating_toko", "status", "sumber_profil"]
    nama = {"kota": "toko_kota", "provinsi": "toko_provinsi", "rating_toko": "toko_rating",
            "status": "toko_status", "sumber_profil": "toko_sumber_profil"}
    if toko is not None:
        if not toko.id_toko.is_unique:
            raise ValueError("profil toko: id_toko tidak unik")
        d = d.merge(toko[["id_toko", *profil]].rename(columns=nama), on="id_toko", how="left", validate="many_to_one")
    else:
        for k in nama.values():
            d[k] = pd.Series(np.nan if k == "toko_rating" else pd.NA, index=d.index,
                             dtype="float64" if k == "toko_rating" else "str")
    d["toko_sumber_profil"] = d.toko_sumber_profil.where(d.toko_sumber_profil.notna() | d.id_toko.isna(), "katalog")
    return d.sort_values("kode_produk").reset_index(drop=True)


def dim_pelanggan(akun: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per ``id_entitas`` (orang), tanpa nama, email, dan nomor HP.

    Atribut yang sama di semua akun satu entitas (kota, jenis kelamin, tahun lahir)
    diambil dari nilai tidak kosong pertama menurut ``id_pelanggan``; atribut yang
    berbeda antar-akun (nama, email) adalah fakta tentang akun dan tinggal di tabel akun.
    """
    a = akun.sort_values("id_pelanggan", kind="mergesort")
    a = a.assign(jenis_kelamin=a.jenis_kelamin.where(a.jenis_kelamin.ne("")))
    d = a.groupby("id_entitas")[["kota", "provinsi", "jenis_kelamin", "tahun_lahir"]].first()
    pertama = a.sort_values(["tanggal_daftar", "id_pelanggan"], kind="mergesort").groupby("id_entitas").first()
    d["n_akun"] = a.groupby("id_entitas").size()
    d["kanal_daftar"] = pertama.sumber
    d["tanggal_daftar_pertama"] = pertama.tanggal_daftar
    return d.reset_index()[["id_entitas", "kota", "provinsi", "jenis_kelamin", "tahun_lahir", "n_akun",
                            "kanal_daftar", "tanggal_daftar_pertama"]]


# ---------------------------------------------------------------------------
# Fakta
# ---------------------------------------------------------------------------
def fakta_penjualan(t: pd.DataFrame, pesanan: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per baris pesanan; kunci ``(id_pesanan, baris_ke)``.

    Tidak ada baris yang dibuang: produk di luar katalog merujuk anggota tersirat
    ``dim_produk``, pesanan tanpa waktu merujuk ``id_tanggal`` 0, pembeli tamu
    ber-``id_pelanggan`` kosong. ``masuk_omzet`` mengikuti definisi berbutir
    PESANAN: status selesai dan waktu pesanan sah.
    """
    p = pesanan.set_index("id_pesanan")
    waktu = t.id_pesanan.map(p.waktu_wib)
    f = pd.DataFrame({
        "id_pesanan": t.id_pesanan, "baris_ke": t.baris_ke.astype("int64"),
        "id_tanggal": waktu.dt.strftime("%Y%m%d").fillna(str(ID_TANGGAL_TAK_DIKETAHUI)).astype("int64"),
        "kode_produk": t.kode_produk, "id_pelanggan": t.id_pelanggan,
        "id_entitas": t.id_entitas if "id_entitas" in t.columns else None,
        "kota_tujuan": t.kota_tujuan, "kanal": t.kanal, "metode_bayar": t.metode_bayar, "kurir": t.kurir,
        "status": t.status, "waktu_pesanan": waktu,
        "masuk_omzet": (t.status.eq("selesai") & waktu.notna()).astype(bool),
        "pembeli_tamu": t.pembeli_tamu.astype(bool), "pembelian_grosir": t.pembelian_grosir.astype(bool),
        "produk_dikenal": t.produk_dikenal.astype(bool), "jumlah": t.jumlah.astype("Int64"),
        "harga_satuan": bulat(t.harga_satuan), "diskon_persen": t.diskon_persen.astype("float64"),
        "nilai_barang": bulat((t.total_bayar - t.ongkir).rename("nilai_barang")),
        "ongkir": bulat(t.ongkir), "total_bayar": bulat(t.total_bayar),
        "rating_ulasan": t.rating_ulasan.astype("Int64")})
    f = f[KOLOM_FAKTA]
    if "id_entitas" not in t.columns:
        f = f.drop(columns="id_entitas")
    return f.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Agregat turunan (K-06-006, K-06-007) -- Tugas Individu
# ---------------------------------------------------------------------------
def ringkasan_bulanan(fakta: pd.DataFrame, d_produk: pd.DataFrame, d_wilayah: pd.DataFrame,
                      d_waktu: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan panjang pada kisi lengkap bulan x provinsi x kategori x metrik (kontrak Modul 6).

    Dibangun DARI mart (fakta digabung ke dimensinya), hanya baris ``masuk_omzet``.
    Kombinasi tanpa transaksi bernilai 0; metrik: omzet, pesanan, baris, unit.
    """
    g = (fakta[fakta.masuk_omzet]
         .merge(d_waktu[["id_tanggal", "bulan"]], on="id_tanggal", how="left", validate="many_to_one")
         .merge(d_produk[["kode_produk", "kategori"]], on="kode_produk", how="left", validate="many_to_one")
         .merge(d_wilayah.rename(columns={"kota": "kota_tujuan"}), on="kota_tujuan", how="left", validate="many_to_one"))
    if g[["bulan", "kategori", "provinsi"]].isna().any().any():
        raise ValueError("ringkasan_bulanan: ada baris fakta yang tidak dapat digabung ke dimensinya")
    kunci = ["bulan", "provinsi", "kategori"]
    agregat = (g.groupby(kunci).agg(omzet=("total_bayar", "sum"), pesanan=("id_pesanan", "nunique"),
                                    baris=("id_pesanan", "size"), unit=("jumlah", "sum")).astype("float64"))
    panjang = agregat.rename_axis(columns="metrik").stack().rename("nilai")
    kisi = pd.MultiIndex.from_product(
        [sorted(d_waktu.bulan.dropna().unique()), sorted(d_wilayah.provinsi.unique()),
         sorted(d_produk.kategori.unique()), ["omzet", "pesanan", "baris", "unit"]], names=[*kunci, "metrik"])
    hasil = panjang.reindex(kisi, fill_value=0.0).astype("float64").reset_index()
    return hasil[KOLOM_RINGKASAN].sort_values([*kunci, "metrik"]).reset_index(drop=True)
