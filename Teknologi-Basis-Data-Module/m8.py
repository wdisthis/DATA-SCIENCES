"""
MODUL 8 - SPATIAL-TEMPORAL DATABASE
Studi Kasus: Analisis Hotspot Kebakaran (dengan Peta Sungguhan)
Mata Kuliah : Teknologi Basis Data
Dosen       : Yoga Aji Sukma, S.Mat., M.Stat.
Tools       : Python (GeoPandas + contextily), dijalankan di Google Colab

Isi file:
  A. Instalasi dan import
  B. Konfigurasi dan fungsi bantu
  C. Data hotspot (koordinat nyata, 9-14 September 2022)
  D. GeoDataFrame dan batas provinsi
  E. Visualisasi di atas basemap Esri World Street Map
  F. Filter temporal
  G. Spatial join ke provinsi
  H. Analisis hotspot berturut-turut (streak)
  I. Peta per-waktu (statis)
  J. Peta animasi (GIF)
  K. Soal latihan mandiri (kerangka, belum diisi)

Catatan: membutuhkan koneksi internet untuk basemap dan batas provinsi.
Data hotspot pada modul adalah contoh dengan koordinat nyata. Bukan
data mentah dari FIRMS/NASA.
"""

import subprocess
import sys

# ============================================================
# A. INSTALASI DAN IMPORT (Langkah 1)
# ============================================================
# Di Colab, cukup jalankan: !pip install -q geopandas contextily
# Di Python biasa, instalasi dilakukan otomatis jika paket belum ada.

try:
    import geopandas  # noqa: F401
    import contextily  # noqa: F401
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "geopandas", "contextily"],
        check=True,
    )

import matplotlib.pyplot as plt
import pandas as pd
import geopandas as gpd
import contextily as cx
from matplotlib.animation import FuncAnimation, PillowWriter


# ============================================================
# B. KONFIGURASI DAN FUNGSI BANTU
# ============================================================

URL_PROV = (
    "https://raw.githubusercontent.com/superpikar/"
    "indonesia-geojson/master/indonesia-province.json"
)
BASEMAP = cx.providers.Esri.WorldStreetMap
TANGGAL = ["2022-09-09", "2022-09-10", "2022-09-11",
           "2022-09-12", "2022-09-13", "2022-09-14"]


def streak(tanggal):
    """Mengembalikan jumlah hari berturut-turut terpanjang dari daftar tanggal."""
    d = sorted(set(tanggal))
    terpanjang = berjalan = 1
    for i in range(1, len(d)):
        if (d[i] - d[i - 1]).days == 1:
            berjalan += 1
            terpanjang = max(terpanjang, berjalan)
        else:
            berjalan = 1
    return terpanjang


# ============================================================
# C. DATA HOTSPOT (Langkah 2)
# ============================================================
# Kolom: longitude, latitude, acq_date, brightness, confidence.
# Klaster Riau (101.45, 0.52) muncul 4 hari berturut-turut.

def buat_data_hotspot():
    rows = [
        # longitude, latitude, acq_date, brightness, confidence
        (101.45, 0.52, "2022-09-09", 330.1, "high"),
        (101.45, 0.52, "2022-09-10", 335.4, "high"),
        (101.45, 0.52, "2022-09-11", 340.2, "high"),
        (101.45, 0.52, "2022-09-12", 338.0, "high"),
        (104.05, -2.95, "2022-09-10", 322.5, "nominal"),
        (104.05, -2.95, "2022-09-11", 325.9, "nominal"),
        (102.10, 0.90, "2022-09-09", 310.0, "low"),
        (103.61, -1.61, "2022-09-11", 302.5, "nominal"),
        (100.37, -0.95, "2022-09-13", 308.8, "low"),
        (105.26, -5.45, "2022-09-12", 315.2, "nominal"),
        (113.90, -2.21, "2022-09-11", 345.9, "high"),
        (113.90, -2.21, "2022-09-13", 341.0, "high"),
        (109.33, -0.05, "2022-09-10", 333.0, "nominal"),
        (114.59, -3.32, "2022-09-12", 327.7, "nominal"),
        (116.89, -1.27, "2022-09-14", 319.4, "low"),
        (110.42, -1.50, "2022-09-13", 329.1, "nominal"),
    ]
    df = pd.DataFrame(
        rows,
        columns=["longitude", "latitude", "acq_date", "brightness", "confidence"],
    )
    df["acq_date"] = pd.to_datetime(df["acq_date"])  # 16 titik
    return df


df = buat_data_hotspot()


# ============================================================
# D. GEODATAFRAME DAN BATAS PROVINSI (Langkah 3 dan 4)
# ============================================================

def buat_gdf(df):
    """Mengubah lon/lat menjadi kolom geometry dengan CRS EPSG:4326."""
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.longitude, df.latitude),
        crs="EPSG:4326",
    )


def muat_provinsi(url):
    """Memuat batas provinsi Indonesia dari GeoJSON publik."""
    prov = gpd.read_file(url)[["Propinsi", "geometry"]]
    prov = prov.rename(columns={"Propinsi": "provinsi"})  # 32 provinsi
    if prov.crs is None:
        prov = prov.set_crs("EPSG:4326")
    return prov


gdf = buat_gdf(df)
prov = muat_provinsi(URL_PROV)


# ============================================================
# E. VISUALISASI DI ATAS BASEMAP (Langkah 5)
# ============================================================
# contextily membutuhkan data pada CRS EPSG:3857 (Web Mercator, meter).

gdf_3857 = gdf.to_crs(epsg=3857)


def plot_sebaran(gdf_m):
    fig, ax = plt.subplots(figsize=(10, 7))
    gdf_m.plot(ax=ax, color="red", markersize=60, edgecolor="black")
    cx.add_basemap(ax, source=BASEMAP, zoom=5)
    ax.set_title("Sebaran Hotspot di Atas Peta Esri World Street Map")
    ax.set_axis_off()
    plt.show()


plot_sebaran(gdf_3857)
# Hasil: 16 titik hotspot (merah) di atas basemap


# ============================================================
# F. FILTER TEMPORAL (Langkah 6)
# ============================================================

def filter_tanggal(gdf, tanggal):
    return gdf[gdf["acq_date"] == tanggal]


def filter_rentang(gdf, awal, akhir):
    mask = (gdf["acq_date"] >= awal) & (gdf["acq_date"] <= akhir)
    return gdf[mask]


hari = filter_tanggal(gdf, "2022-09-11")
rentang = filter_rentang(gdf, "2022-09-09", "2022-09-14")
print(len(hari), len(rentang))
# Hasil yang diharapkan: 4 16


# ============================================================
# G. SPATIAL JOIN KE PROVINSI (Langkah 7)
# ============================================================
# Padanan spatial join di PostGIS. Predicate 'within': titik berada di dalam polygon.

joined = gpd.sjoin(gdf, prov, how="left", predicate="within")
print(joined.groupby("provinsi").size().sort_values(ascending=False))
# Hasil yang diharapkan: RIAU 5, KALIMANTAN BARAT 2, KALIMANTAN TENGAH 2,
#                        SUMATERA SELATAN 2, dan 1 untuk provinsi lainnya.


# ============================================================
# H. ANALISIS HOTSPOT BERTURUT-TURUT / STREAK (Langkah 8)
# ============================================================
# Titik dikelompokkan per koordinat. Streak >= 3 hari ditandai potensi
# kebakaran besar.

def analisis_streak(gdf, ambang=3):
    hb = (
        gdf.groupby(["latitude", "longitude"])["acq_date"]
        .apply(lambda s: streak(list(s)))
        .reset_index(name="hari_berturut")
    )
    hb["potensi_kebakaran_besar"] = hb["hari_berturut"] >= ambang
    return hb


hb = analisis_streak(gdf)
print(hb.sort_values("hari_berturut", ascending=False).head())
# Hasil yang diharapkan: lat 0.52, lon 101.45, hari_berturut 4, True


# ============================================================
# I. PETA PER-WAKTU DI ATAS BASEMAP (Langkah 9)
# ============================================================
# Batas peta dibuat tetap agar semua frame sebanding.

def plot_per_waktu(gdf_m, tanggal_list):
    xmin, ymin, xmax, ymax = gdf_m.total_bounds
    pad = 3e5
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, t in zip(axes.flat, tanggal_list):
        sub = gdf_m[gdf_m["acq_date"] == t]
        if len(sub):
            sub.plot(ax=ax, color="red", markersize=55)
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        cx.add_basemap(ax, source=BASEMAP, zoom=5, attribution=False)
        ax.set_title(t)
        ax.set_axis_off()
    plt.tight_layout()
    plt.show()


plot_per_waktu(gdf_3857, TANGGAL)
# Hasil: enam peta (9-14 September) di atas basemap asli


# ============================================================
# J. PETA ANIMASI (GIF) DI ATAS BASEMAP (Langkah 10)
# ============================================================

def buat_animasi(gdf_m, tanggal_list, nama_file="hotspot.gif"):
    xmin, ymin, xmax, ymax = gdf_m.total_bounds
    pad = 3e5
    fig, ax = plt.subplots(figsize=(8, 7))

    def update(i):
        ax.clear()
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        sub = gdf_m[gdf_m["acq_date"] == tanggal_list[i]]
        if len(sub):
            sub.plot(ax=ax, color="red", markersize=80)
        cx.add_basemap(ax, source=BASEMAP, zoom=5, attribution=False)
        ax.set_title("Hotspot " + tanggal_list[i])
        ax.set_axis_off()

    anim = FuncAnimation(fig, update, frames=len(tanggal_list))
    anim.save(nama_file, writer=PillowWriter(fps=1))
    print("Animasi tersimpan:", nama_file)
    return anim


anim = buat_animasi(gdf_3857, TANGGAL)


# ============================================================
# K. SOAL LATIHAN MANDIRI (kerangka, belum diisi)
# ============================================================
# Kerjakan pada bagian TODO berikut.

# --- Soal 1 ---
# Tambahkan 3-4 titik hotspot baru dengan koordinat nyata (boleh cek koordinat
# kota di Google Maps), lalu tampilkan ulang peta sebaran di atas basemap.
#
# TODO:


# --- Soal 2 ---
# Hitung ulang jumlah hotspot per provinsi dengan gpd.sjoin setelah data
# ditambah, lalu tentukan provinsi dengan titik api terbanyak.
#
# TODO:


# --- Soal 3 ---
# Buat satu klaster baru (koordinat sama persis) yang muncul 4 hari berturut-turut,
# lalu jalankan ulang analisis streak dan buktikan lokasi tersebut tertandai
# potensi_kebakaran_besar.
#
# TODO:


# --- Soal 4 ---
# Ganti basemap ke sumber lain (misalnya cx.providers.CartoDB.Positron atau
# cx.providers.Esri.WorldImagery) dan bandingkan dengan Esri World Street Map.
#
# TODO:


# --- Soal 5 ---
# Buat peta animasi (GIF) untuk rentang tanggal yang sudah diperluas, lalu
# jelaskan pola pergerakan titik api yang diamati.
#
# TODO:


# ============================================================
# CATATAN TERPISAH (KESALAHAN ATAU KEKURANGAN MODUL)
# ============================================================
# 1. Langkah 1 modul memakai perintah shell !pip. Perintah ini tidak
#    dapat dijalankan sebagai Python biasa. Bagian A menggantinya dengan
#    subprocess yang hanya berjalan jika paket belum ada.
# 2. Data pada Langkah 2 adalah contoh yang disusun modul dengan koordinat
#    nyata. Nilai brightness dan confidence bukan data mentah dari FIRMS/NASA.
#    Hasil analisis hanya berlaku untuk data contoh ini.
# 3. Batas provinsi dimuat dari URL GitHub pihak ketiga. Jika file berubah
#    atau kolom 'Propinsi' tidak ada, langkah ini gagal. Modul tidak
#    menyediakan salinan lokal.
# 4. Hasil jumlah hotspot per provinsi (Langkah 7) di modul tidak dapat
#    diverifikasi tanpa mengunduh batas provinsi. Angka tersebut bergantung
#    pada batas wilayah dari GeoJSON.
# 5. Bagian muat_provinsi menambahkan set_crs jika CRS belum ada. Ini
#    mencegah error saat sjoin, dan tidak mengubah hasil bila CRS sudah ada.
# 6. Modul tidak menyediakan solusi soal latihan. Bagian K hanya kerangka.
