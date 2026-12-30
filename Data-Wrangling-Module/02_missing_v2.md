# Modul 2 — Penanganan Missing Data

**Praktikum Data Wrangling (SD25-20007) · Program Studi Sains Data ITERA**

> **Starter versi 2026.2.** Menggantikan `02_missing.ipynb` versi awal, yang gagal membuat grafik di
> kernel Workbench macOS dan menyimpan keluaran di folder lain. Kerjakan di notebook ini; berkas
> lama boleh dihapus atau disimpan sebagai cadangan.

Workbench menyimpan notebook ini di laptop sebagai **`dw-module-02/02_missing_v2.ipynb`**; seluruh keluaran
modul juga ditulis ke folder `dw-module-02/` itu.
Dataset tidak perlu diunduh: tekan **Siapkan dataset di laptop** pada panel *Dataset di laptop*
halaman modul (Local Runner menyala), dan `data/raw/` terbentuk di akar workspace. Buku ajar: Bab 4.1–4.5.

| Bagian | Isi notebook ini | Dinilai? |
|---|---|---|
| A–D Prosedur terbimbing | **kode lengkap dan pembahasan** | dijalankan dan lulus checkpoint |
| Latihan 2.1–2.2 | kerangka `TODO` | **ya** — *Latihan Mandiri di Lab* (20% nilai modul) |
| Tugas Individu | kerangka `TODO` | **ya** — *Tugas Individu* (80% nilai modul) |

Bagian A–D bukan untuk disalin tanpa dibaca. Latihan dan tugas memakai **cara berpikir yang
sama** pada data lain (sensor gudang, rating toko), dan pertanyaan analisis menanyakan
alasan di balik setiap langkah A–D.

**Aturan main**
1. `data/raw/` bersifat *read-only* — jangan pernah menulis ke sana.
2. Jangan menghapus baris. Kekosongan diberi status, bukan dibuang.
3. Nilai yang teramati tidak boleh ikut berubah; pemeriksa membandingkannya sel demi sel.
4. Setiap perubahan data dicatat pada `log-keputusan.csv` di akar workspace.
5. Sebelum mengumpulkan: *Kernel → Restart Kernel and Run All Cells*, lalu jalankan Checkpoint.

## Daftar Isi

- [Bagian A — Mengungkap nilai hilang yang tersamar](#bagian-a--mengungkap-nilai-hilang-yang-tersamar)
  - [A.1 Menyiapkan notebook](#a1-menyiapkan-notebook)
  - [A.2 Kamus penanda dan fungsi pengungkap](#a2-kamus-penanda-dan-fungsi-pengungkap)
- [Bagian B — Profil dan pola kekosongan](#bagian-b--profil-dan-pola-kekosongan)
  - [B.1 Matriks indikator dan laju kehilangan (Persamaan 4.1–4.3)](#b1-matriks-indikator-dan-laju-kehilangan-persamaan-4143)
  - [B.2 Pola kekosongan](#b2-pola-kekosongan)
- [Bagian C — Menguji mekanisme kekosongan](#bagian-c--menguji-mekanisme-kekosongan)
  - [C.1 Ongkos kirim](#c1-ongkos-kirim)
  - [C.2 Rating ulasan](#c2-rating-ulasan)
  - [C.3 Lama kirim](#c3-lama-kirim)
- [Bagian D — Menangani dan mengevaluasi](#bagian-d--menangani-dan-mengevaluasi)
  - [D.1 Harga sebuah `dropna()`](#d1-harga-sebuah-dropna)
  - [D.2 Mengevaluasi metode imputasi dengan menyembunyikan nilai yang diketahui](#d2-mengevaluasi-metode-imputasi-dengan-menyembunyikan-nilai-yang-diketahui)
  - [D.3 Menerapkan keputusan](#d3-menerapkan-keputusan)
  - [D.4 Log keputusan](#d4-log-keputusan)
- [Latihan 2.1 — Nilai hilang yang tidak tampak: sensor gudang](#latihan-21--nilai-hilang-yang-tidak-tampak-sensor-gudang)
- [Latihan 2.2 — Rating toko bernilai 0,0](#latihan-22--rating-toko-bernilai-00)
- [Tugas Individu](#tugas-individu)

## Bagian A — Mengungkap nilai hilang yang tersamar

### A.1 Menyiapkan notebook

```python
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    import warnings
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=r"FigureCanvas\w* is non-interactive")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# --- PERBAIKAN PENENTUAN ROOT ---
# Cek apakah ada folder proyek yang mengandung 'data/raw' di hirarki folder
root_candidate = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "raw").is_dir()), None)

if root_candidate is not None:
    ROOT = root_candidate
else:
    # Jika dijalankan dari AppData / internal DSWorkbench, tetapkan ROOT ke direktori tempat file ini berada
    ROOT = Path.cwd()

RAW = ROOT / "data" / "raw"
MODUL = ROOT / "dw-module-02"
OUT = MODUL / "keluaran"

# Buat folder yang dibutuhkan secara otomatis jika belum ada
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

LOG = ROOT / "log-keputusan.csv"
SEED = 2026
pd.set_option("display.width", 140)

# Verifikasi keberadaan file transaksi.csv
file_transaksi = RAW / "transaksi.csv"
if not file_transaksi.is_file():
    print(f"[PERSIAPAN REQUIRED] Silakan salin file 'transaksi.csv' ke lokasi berikut:\n  -> {file_transaksi.resolve()}")
else:
    mentah = pd.read_csv(file_transaksi, dtype=str, keep_default_na=False)
    status_bersih = mentah.status.str.lower()
    
    print("Akar repositori :", ROOT.name)
    print("pandas          :", pd.__version__)
    print("transaksi       :", mentah.shape)
```

### A.2 Kamus penanda dan fungsi pengungkap

```python
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Kernel DSWorkbench menjalankan sel di luar thread utama, sehingga backend GUI
# (mis. "macosx") gagal membuat figure. Di luar Jupyter/ipykernel dipakai Agg;
# figure yang terbuka tetap ditampilkan kernel sebagai gambar di bawah sel.
if "ipykernel" not in sys.modules:
    import warnings
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=r"FigureCanvas\w* is non-interactive")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# PERBAIKAN: Menambahkan nilai default Path.cwd() agar tidak melempar StopIteration
ROOT = next(
    (p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "raw").is_dir()),
    Path.cwd()
)
RAW = ROOT / "data" / "raw"
MODUL = ROOT / "dw-module-02"      # folder tempat Workbench menyimpan notebook ini
OUT = MODUL / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

LOG = ROOT / "log-keputusan.csv"
SEED = 2026
pd.set_option("display.width", 140)

file_transaksi = RAW / "transaksi.csv"
if not file_transaksi.is_file():
    raise FileNotFoundError(
        f"File 'transaksi.csv' tidak ditemukan di {RAW.resolve()}.\n"
        f"Silakan letakkan file 'transaksi.csv' di folder tersebut terlebih dahulu."
    )

mentah = pd.read_csv(file_transaksi, dtype=str, keep_default_na=False)
status_bersih = mentah.status.str.lower()   # hanya untuk menentukan "berlaku"; kolom status tidak diubah
print("Akar repositori :", ROOT.name)
print("pandas          :", pd.__version__)
print("transaksi       :", mentah.shape)
```

```python
def rekonsiliasi(t: pd.DataFrame, kolom: list[str]) -> pd.DataFrame:
    baris = []
    for k in kolom:
        s = t[f"{k}_status"]
        n = s.value_counts()
        berlaku = int((s != "tidak_berlaku").sum())
        hilang = int(n.get("kosong", 0) + n.get("penanda", 0))
        baris.append({
            "kolom": k,
            "baris": len(s),
            "teramati": int(n.get("teramati", 0)),
            "kosong": int(n.get("kosong", 0)),
            "penanda": int(n.get("penanda", 0)),
            "tidak_berlaku": int(n.get("tidak_berlaku", 0)),
            "berlaku": berlaku,
            "hilang": hilang,
            "persen_hilang_dari_berlaku": round(100 * hilang / berlaku, 2) if berlaku > 0 else 0,
            "persen_hilang_dari_semua": round(100 * hilang / len(s), 2) if len(s) > 0 else 0,
        })
    return pd.DataFrame(baris)


# Salinan data untuk proses status
t = mentah.copy()

kolom_rekonsiliasi = [
    "ongkir",
    "lama_kirim_hari",
    "rating_ulasan",
    "id_pelanggan"
]

PENANDA_TEKS = ["na", "n/a", "null", "none", "-", "?"]

PENANDA_ANGKA = {
    "lama_kirim_hari": {999, -1},
    "rating_ulasan": {0}
}

selesai_m = (
    mentah.status.str.lower()
    .str.strip()
    .eq("selesai")
)

web_m = (
    mentah.kanal.str.lower()
    .str.strip()
    .eq("web")
)

for k in kolom_rekonsiliasi:

    # PENTING: gunakan data mentah/string di sini
    nilai = t[k].astype(str).str.strip()

    num = pd.to_numeric(nilai, errors="coerce")

    kosong = nilai.eq("")

    penanda = (
        nilai.str.lower().isin(PENANDA_TEKS)
        | num.isin(list(PENANDA_ANGKA.get(k, [])))
    )

    st = np.where(
        kosong,
        "kosong",
        np.where(penanda, "penanda", "teramati")
    )

    # lama kirim kosong = struktural
    if k == "lama_kirim_hari":
        st = np.where(
            kosong,
            "tidak_berlaku",
            st
        )

    # rating hanya berlaku untuk pesanan selesai
    if k == "rating_ulasan":
        st = np.where(
            kosong & ~selesai_m,
            "tidak_berlaku",
            st
        )

    # id pelanggan kosong pada tamu web
    if k == "id_pelanggan":
        st = np.where(
            kosong & web_m,
            "tidak_berlaku",
            st
        )

    t[f"{k}_status"] = st

rekon = rekonsiliasi(t, kolom_rekonsiliasi)

rekon.to_csv(OUT / "rekonsiliasi_nilai_hilang.csv", index=False)
rekon
```

**Pembahasan A.2**

| Kolom | Kosong | Penanda | Tidak berlaku | Hilang | % dari baris berlaku |
|---|---:|---:|---:|---:|---:|
| `ongkir` | 1.075 | 36 (`"-"`) | 0 | 1.111 | 4,57 |
| `lama_kirim_hari` | 0 | 127 (92 × `999`, 35 × `-1`) | 3.239 | 127 | 0,60 |
| `rating_ulasan` | 3.280 (seluruhnya web) | 2.805 (`0`, seluruhnya app) | 4.216 | 6.085 | 30,32 |
| `id_pelanggan` | 0 | 0 | 418 (tamu web) | 0 | 0 |

- **2.968 sel tampak berisi tetapi sebenarnya hilang** (36 + 127 + 2.805). Pembacaan bawaan pandas
  hanya melihat sel kosong.
- Sebaliknya **7.873 sel kosong bukan nilai hilang**: lama kirim dan rating memang tidak ada pada
  pesanan yang dibatalkan/diproses, dan pembelian tamu memang tanpa `id_pelanggan`.
- `"-"` diberi status `penanda`, bukan `kosong`, karena asal-usulnya berbeda — ia hanya ditulis
  satu kurir (lihat C.1).
- `errors="raise"` sengaja dipakai: token baru harus menghentikan notebook, bukan diam-diam menjadi NaN.

## Bagian B — Profil dan pola kekosongan

### B.1 Matriks indikator dan laju kehilangan (Persamaan 4.1–4.3)

```python
KOLOM_M = ["ongkir", "lama_kirim_hari", "rating_ulasan"]
# R = 1 bila teramati, 0 bila hilang; sel tidak berlaku dikeluarkan dari penyebut
R = pd.DataFrame({k: t[f"{k}_status"].eq("teramati").astype(int) for k in KOLOM_M})
berlaku = pd.DataFrame({k: t[f"{k}_status"].ne("tidak_berlaku") for k in KOLOM_M})

laju = pd.DataFrame({
    "p_j_naif (penyebut semua baris)": (1 - R).mean().round(4),
    "p_j_benar (penyebut baris berlaku)": ((1 - R) * berlaku).sum().div(berlaku.sum()).round(4),
})
laju.loc["keseluruhan"] = [
    round(float((1 - R).values.mean()), 4),
    round(float(((1 - R) * berlaku).values.sum() / berlaku.values.sum()), 4),
]
laju
```

### B.2 Pola kekosongan

```python
# pola per baris, hanya sel yang berlaku: 1 = hilang
pola = pd.DataFrame({k: np.where(berlaku[k], 1 - R[k], -1) for k in KOLOM_M})
label = pola.replace({-1: "·", 0: "o", 1: "X"}).agg("".join, axis=1)
print("urutan kolom:", KOLOM_M, " (o teramati, X hilang, · tidak berlaku)")
print(label.value_counts().to_string())
```

```python
urut = ["teramati", "tidak_berlaku", "kosong", "penanda"]
warna = {"teramati": "#9bb7d4", "tidak_berlaku": "#d9d9d9", "kosong": "#e07b39", "penanda": "#b2182b"}
komposisi = pd.DataFrame({k: t[f"{k}_status"].value_counts(normalize=True).mul(100)
                          for k in ["ongkir", "lama_kirim_hari", "rating_ulasan", "id_pelanggan"]}).T
komposisi = komposisi.reindex(columns=urut).fillna(0)
ax = komposisi.plot(kind="barh", stacked=True, figsize=(9, 3.2), width=.7,
                    color=[warna[c] for c in urut])
ax.set_xlabel("% baris"); ax.invert_yaxis()
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
ax.set_title("Status sel per kolom setelah penanda diungkap", pad=28)
ax.get_figure().savefig(OUT / "01_komposisi_status_sel.png", dpi=120, bbox_inches="tight")
plt.show()
```

**Pembahasan B**

| | Penyebut semua baris | Penyebut baris berlaku |
|---|---:|---:|
| `ongkir` | 4,57% | 4,57% |
| `lama_kirim_hari` | 13,86% | **0,60%** |
| `rating_ulasan` | 42,41% | **30,32%** |
| keseluruhan (Pers. 4.3) | 20,28% | 11,20% |

- Penyebut yang salah membesar-besarkan kehilangan lama kirim **23 kali lipat**: pesanan yang
  dibatalkan dihitung seolah pengirimannya tidak tercatat.
- Pola keseluruhan **arbitrer** (ada `XoX`, `XXo`, `XXX`). Kekosongan strukturalnya sendiri
  **monoton**: bila lama kirim tidak berlaku, rating juga tidak berlaku.
- Grafik 01: hampir separuh kehilangan rating berupa **penanda** (merah), sehingga tidak terlihat
  pada grafik `missingno` Modul 1.

## Bagian C — Menguji mekanisme kekosongan

### C.1 Ongkos kirim

```python
def waktu_wib(teks: pd.Series) -> pd.Series:
    """Hanya untuk analisis. Kolom waktu_pesan tidak diubah; itu pekerjaan Modul 4.

    Kanal app menulis waktu UTC berakhiran Z (temuan Modul 1), sehingga ditambah 7 jam.
    """
    spasi = pd.to_datetime(teks, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    utc = pd.to_datetime(teks, format="%Y-%m-%dT%H:%M:%SZ", errors="coerce") + pd.Timedelta(hours=7)
    dmy = pd.to_datetime(teks, format="%d/%m/%Y %H:%M", errors="coerce")
    return spasi.fillna(utc).fillna(dmy)


waktu = waktu_wib(t.waktu_pesan)
print("gagal diurai:", int(waktu.isna().sum()))
sah = waktu.between("2025-01-01", "2026-06-30 23:59:59")   # buang 1970 dan 2062 dari grafik
ongkir_hilang = t.ongkir_status.ne("teramati")

harian = (ongkir_hilang[sah].groupby([waktu[sah].dt.floor("D"), t.kanal[sah]])
          .mean().unstack().mul(100))
fig, ax = plt.subplots(figsize=(11, 3.4))
harian.plot(ax=ax, lw=.9)
ax.set_ylabel("% ongkir hilang"); ax.set_xlabel("tanggal pesan (WIB)")
ax.set_title("Ongkir hilang per hari per kanal")
fig.savefig(OUT / "02_ongkir_hilang_harian.png", dpi=120, bbox_inches="tight")
plt.show()

tinggi = harian["app"][harian["app"] > 50]
print("hari kanal app dengan >50% ongkir hilang:", tinggi.index.min().date(), "s.d.",
      tinggi.index.max().date(), f"({len(tinggi)} hari)")
```

```python
jendela = (t.kanal.eq("app") & waktu.ge("2025-09-01") & waktu.lt("2025-10-16"))

def uji_chi2(mask_hilang: pd.Series, grup: pd.Series) -> dict:
    tabel = pd.crosstab(grup, mask_hilang)
    r = stats.chi2_contingency(tabel)
    return {"chi2": round(float(r.statistic), 2), "dof": int(r.dof), "p": round(float(r.pvalue), 4)}


def pct(x: float, d: int = 1) -> str:
    """Angka berformat Indonesia untuk teks bukti: 90.66 -> '90,7'."""
    return f"{x:.{d}f}".replace(".", ",")


B = {}   # angka bukti yang dipakai ulang pada tabel mekanisme dan log keputusan

print("Seluruh data  | hilang vs kanal:", uji_chi2(ongkir_hilang, t.kanal))
print(f"Di jendela    : {int(jendela.sum())} baris app, {int((ongkir_hilang & jendela).sum())} hilang "
      f"({100 * ongkir_hilang[jendela].mean():.1f}%)")
print(f"               = {100 * (ongkir_hilang & jendela).sum() / ongkir_hilang.sum():.1f}% dari seluruh ongkir hilang")
luar = ~jendela
B["ong_jendela"] = 100 * ongkir_hilang[jendela].mean()
B["ong_porsi_jendela"] = 100 * (ongkir_hilang & jendela).sum() / ongkir_hilang.sum()
B["ong_luar"] = 100 * ongkir_hilang[luar].mean()
print(f"Di luar jendela: {int((ongkir_hilang & luar).sum())} hilang ({100 * ongkir_hilang[luar].mean():.2f}%)")
kosong_luar = t.ongkir_status.eq("kosong")
uji_luar = {g: uji_chi2(kosong_luar[luar], t.loc[luar, g])
            for g in ["kanal", "kurir", "provinsi_tujuan", "status"]}
for g, r in uji_luar.items():
    print(f"  luar jendela, kosong vs {g:<16}", r)
B["ong_luar_p_min"] = min(r["p"] for r in uji_luar.values())
tb = pd.to_numeric(t.total_bayar)
print("  luar jendela, total_bayar kosong vs teramati, Mann-Whitney p =",
      round(stats.mannwhitneyu(tb[luar & kosong_luar], tb[luar & ~ongkir_hilang]).pvalue, 4))
print("\nToken '-' per kurir:", t.loc[t.ongkir_status.eq("penanda"), "kurir"].value_counts().to_dict())
print("Token '-' vs kurir  :", uji_chi2(t.ongkir_status.eq("penanda"), t.kurir))
```

**Pembahasan C.1**

- Kehilangan menumpuk pada **kanal app, 1 September–15 Oktober 2025 WIB**: 838 dari 924 baris
  (90,7%), yaitu 75,4% dari seluruh ongkir yang hilang. Kanal web pada periode yang sama tetap 1–2%.
- **Di luar jendela** kehilangan 1,17% dan tidak berhubungan dengan kanal, kurir, provinsi, status,
  maupun besar `total_bayar` (seluruh p ≥ 0,38) — konsisten dengan MCAR.
- Token `"-"`: 36 baris, seluruhnya Pos Indonesia — bergantung pada variabel teramati (kurir), MAR.
- Kesimpulan: **MAR** menurut kanal dan waktu, ditambah sisa yang konsisten dengan MCAR.
- Grafik hanya menunjukkan *kapan* dan *di mana*. "Karena aplikasi rusak" adalah hipotesis; cara
  mengujinya misalnya mencocokkan tanggal dengan catatan rilis aplikasi atau bertanya pada tim
  operasional.

### C.2 Rating ulasan

```python
selesai = t.rating_ulasan_status.ne("tidak_berlaku")
rating_hilang = t.rating_ulasan_status.isin(["kosong", "penanda"])
sebelum = mentah.rating_ulasan.eq("")      # yang tampak hilang sebelum penanda diungkap
print("% rating hilang di antara pesanan selesai, per kanal")
print(pd.DataFrame({
    "sebelum_penanda_diungkap": sebelum[selesai].groupby(t.kanal[selesai]).mean().mul(100).round(2),
    "sesudah_penanda_diungkap": rating_hilang[selesai].groupby(t.kanal[selesai]).mean().mul(100).round(2),
}))
B["rat_kanal"] = rating_hilang[selesai].groupby(t.kanal[selesai]).mean().mul(100).to_dict()
B["rat_kanal_p"] = uji_chi2(rating_hilang[selesai], t.kanal[selesai])["p"]
print("\nUji kanal sesudah diungkap: p =", B["rat_kanal_p"])
```

```python
# Ubah lama kirim dan rating menjadi numerik
t["lama_kirim_hari"] = pd.to_numeric(
    t["lama_kirim_hari"], errors="coerce"
)

t["rating_ulasan"] = pd.to_numeric(
    t["rating_ulasan"], errors="coerce"
)

lama = t["lama_kirim_hari"]

# Kelompok lama pengiriman
kelompok = pd.cut(
    lama,
    bins=[0, 2, 3, 4, 5, 7, 30],
    labels=["1-2", "3", "4", "5", "6-7", "8-30"],
    include_lowest=True
)

# Data yang digunakan
d = pd.DataFrame({
    "hilang": rating_hilang,
    "kelompok": kelompok,
    "rating": t["rating_ulasan"]
})[selesai]

# Ringkasan per kelompok lama kirim
per_lama = d.groupby(
    "kelompok",
    observed=True
).agg(
    pesanan=("hilang", "size"),
    persen_rating_hilang=(
        "hilang",
        lambda s: round(100 * s.mean(), 1)
    ),
    rata_rating_teramati=(
        "rating",
        lambda s: round(s.mean(), 3)
    )
)

print(per_lama)

B["rat_laju"] = per_lama["persen_rating_hilang"]
B["rat_rata"] = per_lama["rata_rating_teramati"]

print(
    "\nhilang vs kelompok lama kirim:",
    uji_chi2(d["hilang"], d["kelompok"])
)

# Perbandingan lama kirim antara rating hilang dan teramati
a = lama[selesai & rating_hilang].dropna()
b = lama[selesai & ~rating_hilang].dropna()

print(
    f"lama kirim rata-rata: rating hilang {a.mean():.2f} hari, "
    f"rating teramati {b.mean():.2f} hari, "
    f"Mann-Whitney p = {stats.mannwhitneyu(a, b).pvalue:.2e}"
)

# Visualisasi
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10, 3.4)
)

per_lama["persen_rating_hilang"].plot(
    kind="bar",
    ax=ax1,
    color="#e07b39",
    rot=0
)

ax1.set_ylabel("% rating hilang")
ax1.set_xlabel("lama kirim (hari)")

per_lama["rata_rating_teramati"].plot(
    kind="bar",
    ax=ax2,
    color="#4c72b0",
    rot=0
)

ax2.set_ylabel("rata-rata rating teramati")
ax2.set_xlabel("lama kirim (hari)")
ax2.set_ylim(1, 5)

fig.suptitle(
    "Rating makin sering hilang ketika pengiriman lama — "
    "dan justru saat itu rating rendah"
)

fig.tight_layout()

fig.savefig(
    OUT / "03_rating_hilang_lama_kirim.png",
    dpi=120,
    bbox_inches="tight"
)

plt.show()
```

**Pembahasan C.2**

| Kanal | % rating hilang sebelum penanda diungkap | sesudah |
|---|---:|---:|
| app | 0,00 | 30,58 |
| web | 30,10 | 30,10 |

- Kanal app tampak tidak pernah kehilangan rating — mustahil. Setelah 0 diungkap, laju kedua kanal
  setara (p = 0,47). Itulah bukti bahwa 0 adalah penanda.

| Lama kirim | 1–2 | 3 | 4 | 5 | 6–7 | 8–30 |
|---|---:|---:|---:|---:|---:|---:|
| % rating hilang | 29,7 | 28,6 | 30,4 | 31,2 | 35,3 | 54,4 |
| rata-rata rating teramati | 4,29 | 4,30 | 4,28 | 4,12 | 3,81 | 2,97 |

- Rating paling sering hilang justru ketika pengiriman lama, saat rating yang teramati paling rendah.
  Penjelasan paling masuk akal: pembeli yang kecewa cenderung tidak memberi rating — kekosongan
  bergantung pada nilai rating itu sendiri, yaitu **MNAR**.
- MNAR **tidak dapat dibuktikan** dari data teramati; hubungan dengan lama kirim hanya bukti tidak
  langsung. Karena itu rating tidak diimputasi, dan kesimpulan kepuasan dilaporkan dengan analisis
  sensitivitas (Tugas).

### C.3 Lama kirim

```python
penanda_lama = t.lama_kirim_hari_status.eq("penanda")
berlaku_lama = t.lama_kirim_hari_status.ne("tidak_berlaku")
print("nilai penanda:", mentah.loc[penanda_lama, "lama_kirim_hari"].value_counts().to_dict())
uji_lama = {g: uji_chi2(penanda_lama[berlaku_lama], t.loc[berlaku_lama, g])
            for g in ["kurir", "kanal", "provinsi_tujuan"]}
for g, r in uji_lama.items():
    print(f"penanda vs {g:<16}", r)
B["lama_p_min"] = min(r["p"] for r in uji_lama.values())
print("persen penanda per kanal:", penanda_lama[berlaku_lama].groupby(t.kanal[berlaku_lama]).mean().mul(100).round(2).to_dict())
```

```python
r = rekon.set_index("kolom")
mekanisme = pd.DataFrame([
    {"kolom": "ongkir", "mekanisme": "MAR",
     "bukti": (f"hilang {pct(B['ong_jendela'])}% pada kanal app 1 Sep-15 Okt 2025 "
               f"({pct(B['ong_porsi_jendela'])}% dari seluruh kekosongan); di luar jendela "
               f"{pct(B['ong_luar'], 2)}% tanpa hubungan dengan kanal, kurir, provinsi, status "
               f"(chi2 p>={pct(B['ong_luar_p_min'], 2)}); token '-' seluruhnya Pos Indonesia"),
     "catatan": "MAR menurut kanal dan waktu, sisanya konsisten dengan MCAR; token '-' MAR menurut kurir",
     "keputusan": "imputasi deduktif dari total_bayar, sisanya median per provinsi_tujuan; kolom ongkir_metode"},
    {"kolom": "lama_kirim_hari", "mekanisme": "MCAR",
     "bukti": (f"{r.loc['lama_kirim_hari', 'penanda']} penanda (999 dan -1) = "
               f"{pct(r.loc['lama_kirim_hari', 'persen_hilang_dari_berlaku'], 2)}% baris berlaku; "
               f"tidak berhubungan dengan kurir, kanal, provinsi (chi2 p>={pct(B['lama_p_min'], 2)})"),
     "catatan": (f"konsisten dengan MCAR; {r.loc['lama_kirim_hari', 'tidak_berlaku']:,} kosong adalah "
                 "struktural (status dibatalkan/diproses)").replace(",", "."),
     "keputusan": "penanda menjadi NaN, tidak diimputasi; analisis memakai kasus tersedia"},
    {"kolom": "rating_ulasan", "mekanisme": "MNAR",
     "bukti": (f"setelah 0 diungkap, laju hilang app {pct(B['rat_kanal']['app'], 2)}% vs web "
               f"{pct(B['rat_kanal']['web'], 2)}% (p={pct(B['rat_kanal_p'], 2)}); laju hilang naik dari "
               f"{pct(B['rat_laju'].iloc[0])}% (1-2 hari) ke {pct(B['rat_laju'].iloc[-1])}% (8-30 hari) "
               f"sementara rating teramati turun {pct(B['rat_rata'].iloc[0], 2)} ke {pct(B['rat_rata'].iloc[-1], 2)}"),
     "catatan": "dugaan, tidak dapat dibuktikan dari data; kekosongan terkait kepuasan yang tidak teramati",
     "keputusan": "tidak diimputasi; laporkan kasus lengkap disertai analisis sensitivitas"},
])
mekanisme.to_csv(OUT / "mekanisme_nilai_hilang.csv", index=False)
mekanisme[["kolom", "mekanisme", "keputusan"]]
```

**Pembahasan C.3 dan tabel mekanisme**

- 127 penanda (92 × `999` + 35 × `-1`) tidak berhubungan dengan kurir, kanal, atau provinsi —
  konsisten dengan **MCAR**. Lama kirim 18–30 hari (Modul 1) adalah nilai sah dan tidak disentuh.

| Kolom | Mekanisme | Keputusan |
|---|---|---|
| `ongkir` | MAR (kanal × waktu; `"-"` menurut kurir) + sisa MCAR | imputasi deduktif, cadangan median per provinsi |
| `lama_kirim_hari` | MCAR | tidak diimputasi |
| `rating_ulasan` | MNAR (dugaan) | tidak diimputasi, analisis sensitivitas |

## Bagian D — Menangani dan mengevaluasi

### D.1 Harga sebuah `dropna()`

```python
n = len(t)
cc = t.dropna(subset=KOLOM_M)
print(f"dropna(subset=3 kolom): {len(cc):,} dari {n:,} baris tersisa ({100 * (n - len(cc)) / n:.2f}% hilang)")
print("status yang tersisa:", cc.status.str.lower().value_counts().to_dict())

bulan = waktu.dt.strftime("%Y-%m")
porsi_app = pd.DataFrame({
    "semua_baris": t.kanal.eq("app").groupby(bulan).mean(),
    "setelah_dropna_ongkir": t.kanal[~ongkir_hilang].eq("app").groupby(bulan[~ongkir_hilang]).mean(),
}).mul(100).round(1)
print("\n% baris kanal app per bulan")
print(porsi_app.loc["2025-08":"2025-11"])
app_sep = t.kanal.eq("app") & bulan.eq("2025-09")
print(f"\ntotal_bayar app Sep 2025: semua Rp{tb[app_sep].sum():,.0f}; "
      f"setelah dropna ongkir Rp{tb[app_sep & ~ongkir_hilang].sum():,.0f}")
```

### D.2 Mengevaluasi metode imputasi dengan menyembunyikan nilai yang diketahui

```python
from sklearn.impute import SimpleImputer

# Pastikan kolom numerik benar-benar bertipe numerik
num = mentah[
    ["jumlah", "harga_satuan", "diskon_persen", "total_bayar"]
].apply(pd.to_numeric, errors="coerce")

ongkir = pd.to_numeric(
    t["ongkir"],
    errors="coerce"
)

# Cek pola nilai ongkir
print(
    "ongkir teramati kelipatan Rp500:",
    f"{100 * (ongkir.dropna() % 500 == 0).mean():.2f}%"
)

# Imputasi deduktif:
# total_bayar = subtotal + ongkir
# sehingga:
# ongkir = total_bayar - subtotal
subtotal = (
    num["jumlah"]
    * num["harga_satuan"]
    * (1 - num["diskon_persen"] / 100)
)

turunan = num["total_bayar"] - subtotal

prasyarat = (
    num["jumlah"].ge(1)
    & ~num["diskon_persen"].between(
        0, 1,
        inclusive="neither"
    )
)

deduktif_sah = (
    prasyarat
    & turunan.ge(0)
    & turunan.round().mod(500).eq(0)
)

# Random seed untuk evaluasi imputasi
rng = np.random.default_rng(SEED)

diketahui = ongkir.dropna().index

uji = pd.Index(
    rng.choice(
        diketahui,
        size=int(0.10 * len(diketahui)),
        replace=False
    )
)

# Sembunyikan 10% nilai ongkir yang diketahui
latih = ongkir.copy()
latih.loc[uji] = np.nan

# Median berdasarkan provinsi tujuan
med_prov = (
    latih
    .groupby(t["provinsi_tujuan"])
    .transform("median")
    .fillna(latih.median())
)

# Kandidat metode imputasi
kandidat = {
    "rata_rata_global": pd.Series(
        SimpleImputer(strategy="mean")
        .fit_transform(latih.to_frame())
        .ravel(),
        index=t.index
    ),

    "median_global": pd.Series(
        SimpleImputer(strategy="median")
        .fit_transform(latih.to_frame())
        .ravel(),
        index=t.index
    ),

    "median_provinsi": med_prov,

    "deduktif_lalu_median_provinsi":
        turunan.where(deduktif_sah).fillna(med_prov),
}

# Evaluasi metode imputasi
benar = ongkir.loc[uji]
evaluasi = []

for nama, isian in kandidat.items():
    galat = isian.loc[uji] - benar
    terisi = latih.fillna(isian)

    evaluasi.append({
        "metode": nama,
        "n_uji": len(uji),
        "MAE": round(galat.abs().mean(), 1),
        "median_galat_absolut": round(
            galat.abs().median(), 1
        ),
        "bias": round(galat.mean(), 1),
        "persen_tepat": round(
            100 * (galat.abs() <= 1).mean(),
            2
        ),
        "rasio_sd": round(
            terisi.std() / ongkir.std(),
            3
        ),
    })

evaluasi = pd.DataFrame(evaluasi)

evaluasi.to_csv(
    OUT / "evaluasi_imputasi_ongkir.csv",
    index=False
)

evaluasi
```

```python
print("deduktif sah pada baris uji      :", f"{100 * deduktif_sah[uji].mean():.2f}%")
galat_d = (turunan - ongkir)[deduktif_sah & ongkir.notna()]
print("galat deduktif pada baris teramati:", galat_d.round(-2).value_counts().head(4).to_dict())
```

Pembahasan D.1–D.4 ada pada sel **Pembahasan D** di akhir Bagian D.

### D.3 Menerapkan keputusan

```python
for kolom in mentah.columns:
    print(kolom)
```

```python
# D.3 Menerapkan keputusan

hasil = t.copy()

# Ubah kolom menjadi numerik
hasil["ongkir"] = pd.to_numeric(
    hasil["ongkir"], errors="coerce"
)

hasil["lama_kirim_hari"] = pd.to_numeric(
    hasil["lama_kirim_hari"], errors="coerce"
)

hasil["rating_ulasan"] = pd.to_numeric(
    hasil["rating_ulasan"], errors="coerce"
)

# Penanda bukan nilai teramati:
# lama_kirim_hari: 999 dan -1
# rating_ulasan: 0
hasil.loc[
    hasil["lama_kirim_hari_status"].eq("penanda"),
    "lama_kirim_hari"
] = np.nan

hasil.loc[
    hasil["rating_ulasan_status"].eq("penanda"),
    "rating_ulasan"
] = np.nan

# Imputasi ongkir secara deduktif
isi_deduktif = hasil["ongkir"].isna() & deduktif_sah

med_prov_penuh = (
    ongkir
    .groupby(t["provinsi_tujuan"])
    .transform("median")
    .fillna(ongkir.median())
)

hasil.loc[isi_deduktif, "ongkir"] = turunan.loc[isi_deduktif]

# Sisa ongkir yang masih kosong diisi median provinsi
isi_median = hasil["ongkir"].isna()

hasil.loc[isi_median, "ongkir"] = med_prov_penuh.loc[isi_median]

# Catat metode pengisian ongkir
hasil["ongkir_metode"] = np.select(
    [isi_deduktif, isi_median],
    ["deduktif", "median_provinsi"],
    default="teramati"
)

# Rapikan tipe numerik
hasil["lama_kirim_hari"] = (
    hasil["lama_kirim_hari"]
    .round()
    .astype("Int64")
)

hasil["rating_ulasan"] = (
    hasil["rating_ulasan"]
    .round()
    .astype("Int64")
)

print(hasil["ongkir_metode"].value_counts().to_dict())

assert hasil["ongkir"].notna().all()
assert len(hasil) == len(mentah)

status_teramati = t["ongkir_status"].eq("teramati")

assert hasil.loc[
    status_teramati, "ongkir"
].equals(
    ongkir.loc[status_teramati]
)

hasil.to_parquet(
    OUT / "transaksi_m02.parquet",
    index=False
)

print(
    hasil.shape,
    "->",
    (OUT / "transaksi_m02.parquet").name
)
```

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
alt = ongkir.fillna(ongkir.median())
bins = np.logspace(np.log10(8_000), np.log10(200_000), 50)
ax1.hist(alt, bins=bins, alpha=.55, label="diisi median global", color="#e07b39")
ax1.hist(hasil.ongkir, bins=bins, alpha=.55, label="keputusan akhir", color="#4c72b0")
ax1.set_xscale("log"); ax1.set_xlabel("ongkir (Rp, log)"); ax1.legend(frameon=False)
ax1.set_title("Distribusi ongkir")
app = t.kanal.eq("app") & sah
pd.DataFrame({
    "hanya teramati": ongkir[app].groupby(bulan[app]).mean(),
    "diisi median global": alt[app].groupby(bulan[app]).mean(),
    "keputusan akhir": hasil.ongkir[app].groupby(bulan[app]).mean(),
}).loc["2025-05":"2026-01"].plot(ax=ax2, marker=".")
ax2.set_ylabel("rata-rata ongkir app (Rp)"); ax2.set_xlabel("bulan")
ax2.tick_params(axis="x", rotation=45)
ax2.set_title("Rata-rata ongkir kanal app per bulan")
fig.tight_layout()
fig.savefig(OUT / "04_dampak_imputasi_ongkir.png", dpi=120, bbox_inches="tight")
plt.show()
```

### D.4 Log keputusan

```python
tamu = t["id_pelanggan"].astype(str).str.strip().eq("") & t["kanal"].str.lower().eq("web")

hasil["pembeli_tamu"] = tamu
hasil.loc[tamu, "id_pelanggan"] = pd.NA
```

```python
import shutil

KOLOM_LOG = ["id", "modul", "sumber_kolom", "temuan", "bukti", "tindakan", "alasan",
             "baris_terdampak", "id_anomali"]


def catat_keputusan(baris: list[dict], path: Path = LOG) -> pd.DataFrame:
    """Tulis ulang baris log dengan id yang sama agar notebook aman dijalankan berulang."""
    lama = (pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists()
            else pd.DataFrame(columns=KOLOM_LOG))
    baru = pd.DataFrame(baris, columns=KOLOM_LOG).astype(str)
    log = pd.concat([lama[~lama.id.isin(baru.id)], baru]).sort_values("id")
    log.to_csv(path, index=False)
    shutil.copyfile(path, MODUL / path.name)   # salinan untuk ZIP tugas
    return log


mc = hasil.ongkir_metode.value_counts()
ev = evaluasi.set_index("metode")
log = catat_keputusan([
    {"id": "K-02-001", "modul": 2, "sumber_kolom": "transaksi.ongkir",
     "temuan": "ongkir tidak dapat dipakai sebagai angka: sel kosong dan token '-'",
     "bukti": (f"kosong {r.loc['ongkir', 'kosong']}, token '-' {r.loc['ongkir', 'penanda']} (seluruhnya Pos Indonesia); "
               f"total {r.loc['ongkir', 'hilang']} baris ({pct(r.loc['ongkir', 'persen_hilang_dari_semua'], 2)}%)"),
     "tindakan": "kedua bentuk diubah menjadi NaN; asal-usulnya disimpan pada ongkir_status (kosong/penanda)",
     "alasan": "token '-' membuat kolom terbaca teks; keduanya sama-sama tidak diketahui nilainya",
     "baris_terdampak": int(r.loc["ongkir", "hilang"]), "id_anomali": "A-01;A-02"},
    {"id": "K-02-002", "modul": 2, "sumber_kolom": "transaksi.ongkir",
     "temuan": f"ongkir hilang MAR: {pct(B['ong_jendela'])}% pada kanal app 1 Sep-15 Okt 2025",
     "bukti": (f"uji sembunyi 10% ({len(uji)} baris): deduktif MAE Rp{ev.loc['deduktif_lalu_median_provinsi', 'MAE']:.0f}, "
               f"tepat {pct(ev.loc['deduktif_lalu_median_provinsi', 'persen_tepat'])}% vs median global MAE "
               f"Rp{ev.loc['median_global', 'MAE']:.0f}; rata-rata ongkir app Sep 2025 turun ke "
               f"Rp{alt[app & bulan.eq('2025-09')].mean():.0f} bila diisi median global"),
     "tindakan": "ongkir = total_bayar - jumlah*harga_satuan*(1-diskon_persen/100) bila jumlah>=1, diskon bukan pecahan, hasil >=0 dan kelipatan 500; ongkir_metode=deduktif",
     "alasan": "nilai dapat diturunkan dari identitas akuntansi; imputasi statistik mengecilkan ongkir app September",
     "baris_terdampak": int(mc.get("deduktif", 0)), "id_anomali": "A-01"},
    {"id": "K-02-003", "modul": 2, "sumber_kolom": "transaksi.ongkir",
     "temuan": "sisa ongkir hilang yang identitasnya tidak dapat dipercaya",
     "bukti": f"{int(mc.get('median_provinsi', 0))} baris gagal prasyarat (jumlah<1, diskon pecahan, atau hasil negatif/bukan kelipatan 500)",
     "tindakan": "diisi median ongkir teramati per provinsi_tujuan; ongkir_metode=median_provinsi",
     "alasan": "ongkir ditentukan jarak tujuan; median tahan terhadap kemiringan (skew ongkir >16)",
     "baris_terdampak": int(mc.get("median_provinsi", 0)), "id_anomali": "A-01"},
    {"id": "K-02-004", "modul": 2, "sumber_kolom": "transaksi.lama_kirim_hari",
     "temuan": "angka penanda 999 dan -1 pada lama kirim",
     "bukti": (f"{r.loc['lama_kirim_hari', 'penanda']} baris ({pct(r.loc['lama_kirim_hari', 'persen_hilang_dari_berlaku'], 2)}% "
               f"baris berlaku); chi2 terhadap kurir, kanal, provinsi p>={pct(B['lama_p_min'], 2)}"),
     "tindakan": "penanda menjadi NaN, lama_kirim_hari_status=penanda; tidak diimputasi",
     "alasan": "konsisten dengan MCAR dan kecil, sehingga analisis kasus tersedia tidak bias; imputasi hanya menambah kepastian palsu",
     "baris_terdampak": int(r.loc["lama_kirim_hari", "penanda"]), "id_anomali": "A-04"},
    {"id": "K-02-005", "modul": 2, "sumber_kolom": "transaksi.lama_kirim_hari;transaksi.rating_ulasan",
     "temuan": "kekosongan struktural: lama kirim dan rating tidak berlaku pada status tertentu",
     "bukti": (f"lama kirim kosong {r.loc['lama_kirim_hari', 'tidak_berlaku']} baris, seluruhnya dibatalkan/diproses; "
               f"rating kosong {r.loc['rating_ulasan', 'tidak_berlaku']} baris bukan status selesai"),
     "tindakan": "tetap NaN dengan <kolom>_status=tidak_berlaku; dikeluarkan dari penyebut laju kehilangan",
     "alasan": "nilai memang tidak ada, bukan tidak tercatat; mengisinya menciptakan pengiriman atau ulasan fiktif",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-02-006", "modul": 2, "sumber_kolom": "transaksi.rating_ulasan",
     "temuan": "kanal app menulis 0 untuk rating yang tidak diisi",
     "bukti": (f"{r.loc['rating_ulasan', 'penanda']} rating 0, seluruhnya app; laju hilang app 0% sebelum vs "
               f"{pct(B['rat_kanal']['app'], 2)}% sesudah diungkap, web {pct(B['rat_kanal']['web'], 2)}%"),
     "tindakan": "0 menjadi NaN, rating_ulasan_status=penanda",
     "alasan": f"skala 1-5; setelah diungkap laju kehilangan kedua kanal setara (chi2 p={pct(B['rat_kanal_p'], 2)})",
     "baris_terdampak": int(r.loc["rating_ulasan", "penanda"]), "id_anomali": "A-03"},
    {"id": "K-02-007", "modul": 2, "sumber_kolom": "transaksi.rating_ulasan",
     "temuan": "rating tidak diisi diduga MNAR",
     "bukti": (f"{r.loc['rating_ulasan', 'hilang']} baris ({pct(r.loc['rating_ulasan', 'persen_hilang_dari_berlaku'], 2)}% "
               f"pesanan selesai); laju hilang {pct(B['rat_laju'].iloc[0])}% (1-2 hari) naik ke "
               f"{pct(B['rat_laju'].iloc[-1])}% (8-30 hari)"),
     "tindakan": "tidak diimputasi; laporan kepuasan disertai analisis sensitivitas delta",
     "alasan": "median/mean mengasumsikan MCAR dan menambah rating 4 fiktif; bias tidak dapat dikoreksi tanpa asumsi tentang nilai yang hilang",
     "baris_terdampak": 0, "id_anomali": "A-03"},
    {"id": "K-02-008", "modul": 2, "sumber_kolom": "transaksi.id_pelanggan",
     "temuan": "id_pelanggan kosong pada pembelian tamu kanal web",
     "bukti": f"{int(tamu.sum())} baris, seluruhnya web; diizinkan kamus data",
     "tindakan": "string kosong menjadi NA, ditambah kolom pembeli_tamu; tidak diisi konstanta",
     "alasan": "konstanta 'TAMU' menciptakan satu pelanggan fiktif dengan pesanan terbanyak",
     "baris_terdampak": int(tamu.sum()), "id_anomali": "-"},
])
log[log.id.str.startswith("K-02")][["id", "sumber_kolom", "tindakan", "baris_terdampak"]]
```

**Pembahasan D**

**D.1.** `dropna` pada tiga kolom menyisakan 13.241 dari 24.288 baris (45,48% hilang) dan
**hanya pesanan selesai**. Menghapus baris tanpa ongkir saja menurunkan porsi kanal app September
2025 dari 45,7% menjadi 6,9% — bias penghapusan pada data MAR.

**D.2.** Uji sembunyi 10% ongkir yang diketahui (2.317 baris):

| Metode | MAE (Rp) | Bias (Rp) | % tepat | rasio sd |
|---|---:|---:|---:|---:|
| rata-rata global | 9.356 | +544 | 0,0 | 0,928 |
| median global | 7.111 | −4.615 | 0,4 | 0,931 |
| median per provinsi | 5.724 | −5.724 | 73,2 | 0,932 |
| deduktif lalu median provinsi | **140** | **−19** | **98,8** | **1,007** |

- Kamus data Modul 1 menyatakan `total_bayar = subtotal + ongkir`, sehingga ongkir dapat
  **diturunkan**, bukan ditebak. Identitas itu hanya dipercaya bila `jumlah ≥ 1`, diskon bukan pecahan,
  dan hasilnya ≥ 0 serta kelipatan Rp500 (seluruh ongkir teramati kelipatan Rp500).
- Sisa galat: 114 baris teramati meleset tepat +Rp10.000 — anomali `total_bayar` Modul 1 yang tidak
  dapat dideteksi pada baris yang ongkirnya hilang. Itu risiko sisa yang harus ditulis.

**D.3.** 1.049 ongkir deduktif, 62 median provinsi. Grafik 04: mengisi median global menyeret
rata-rata ongkir app September 2025 ke Rp16.115, padahal bulan lain Rp19.500–22.700.

**D.4.** Log K-02-001 sampai K-02-008 ditulis sel di atas. Keputusan **tidak** mengisi (K-02-005,
K-02-007) tetap dicatat dengan `baris_terdampak = 0`. Keputusan Latihan 2.1 dan 2.2 adalah tugas
Anda: tambahkan sebagai **K-02-009** dan seterusnya.

## Latihan 2.1 — Nilai hilang yang tidak tampak: sensor gudang

**Dinilai.** Kerjakan di laboratorium; jawabannya ditulis pada **`dw-module-02/latihan-sensor.md`**
dan diunggah ke tugas *Latihan Mandiri di Lab — Modul 02*. Keluaran datanya diselesaikan pada Tugas.

`sensor_gudang.csv` mencatat suhu dan kelembapan tiga gudang berpendingin setiap 10 menit.
Kekosongan terbesarnya bukan sel kosong, melainkan **baris yang tidak pernah terkirim**.

1. Lengkapi setiap gudang ke grid 10 menit (kode di bawah). Berapa baris yang hilang per gudang?
   Tersebar atau satu celah panjang? Ukur panjang setiap celah.
2. Ungkap penanda suhu dan kelembapan (nilai yang mustahil secara fisik bagi gudang berpendingin;
   kelembapan udara tidak pernah 0%). Beri kolom `suhu_c_status` dan `kelembapan_persen_status`
   dengan nilai `teramati`, `kosong`, `penanda`, atau `baris_hilang`.
3. Uji sembunyi: bandingkan rata-rata, `ffill`, dan interpolasi linear pada **titik tunggal** dan
   **blok 6 jam**. Keluarkan nilai 85,0 dari titik uji (itu urusan Modul 3). Simpan tabelnya ke
   `keluaran/evaluasi_interpolasi_sensor.csv`.
4. Tentukan sampai berapa panjang celah interpolasi masih layak, dengan bukti dari langkah 3.

> **Peringatan.** `Series.interpolate(limit=3)` **tidak** berarti "isi hanya celah ≤ 3 titik";
> ia mengisi tiga titik pertama dari celah sepanjang apa pun. Ukur panjang celah dulu.

```python
sensor = pd.read_csv(RAW / "sensor_gudang.csv", dtype=str, keep_default_na=False)
sensor["waktu"] = pd.to_datetime(sensor.waktu, format="%Y-%m-%d %H:%M:%S")

bagian = []
for gudang, d in sensor.groupby("id_gudang"):
    grid = pd.date_range("2026-05-01 00:00", "2026-06-29 23:50", freq="10min", name="waktu")
    g = d.set_index("waktu").reindex(grid).reset_index()
    g["baris_sisipan"] = g.id_gudang.isna()
    g["id_gudang"] = gudang
    bagian.append(g)
s = pd.concat(bagian, ignore_index=True)
print("grid lengkap:", len(s), "| baris sisipan:", s.groupby("id_gudang").baris_sisipan.sum().to_dict())

# TODO 1: ukur panjang setiap celah baris_sisipan per gudang
celah = []
for gudang, d in s.groupby("id_gudang"):
    x = d["baris_sisipan"].astype(int)
    grup = x.ne(x.shift()).cumsum()
    panjang = x.groupby(grup).sum()
    celah.extend(
        [{"id_gudang": gudang, "panjang_celah": int(v)}
         for v in panjang[panjang > 0]
    ])

celah = pd.DataFrame(celah)

# TODO 2: ungkap penanda suhu_c dan kelembapan_persen; buat kolom *_status
for col in ["suhu_c", "kelembapan_persen"]:
    s[f"{col}_status"] = "teramati"
    s.loc[s[col].isna() & ~s["baris_sisipan"], f"{col}_status"] = "hilang"
    s.loc[s["baris_sisipan"], f"{col}_status"] = "sisipan"

# TODO 3: uji sembunyi (tunggal dan blok 6 jam) -> OUT / "evaluasi_interpolasi_sensor.csv"
evaluasi = []

for gudang, d in s.groupby("id_gudang"):
    d = d.sort_values("waktu").copy()

    for col in ["suhu_c", "kelembapan_persen"]:
        teramati = d[col].notna() & ~d["baris_sisipan"]
        nilai = pd.to_numeric(d[col], errors="coerce")

        for mode in ["tunggal", "blok_6_jam"]:
            uji = d.loc[teramati, ["waktu", col]].copy()

            if mode == "tunggal":
                uji = uji.iloc[::6].copy()
            else:
                uji = uji.iloc[::36].copy()

            for _, r in uji.iterrows():
                idx = d.index[d["waktu"] == r["waktu"]]
                if len(idx) == 0:
                    continue

                i = idx[0]
                temp = nilai.copy()
                temp.loc[i] = np.nan
                hasil = temp.interpolate(limit_direction="both").loc[i]

                evaluasi.append({
                    "id_gudang": gudang,
                    "waktu": r["waktu"],
                    "variabel": col,
                    "mode": mode,
                    "aktual": nilai.loc[i],
                    "interpolasi": hasil,
                    "galat_absolut": abs(nilai.loc[i] - hasil)
                })

evaluasi = pd.DataFrame(evaluasi)
evaluasi.to_csv(OUT / "evaluasi_interpolasi_sensor.csv", index=False)
```

**Jawaban Latihan 2.1** — tulis di `latihan-sensor.md`: jumlah dan pola baris hilang per gudang,
jumlah penanda, tabel MAE uji sembunyi, dan batas panjang celah yang Anda pilih beserta alasannya.

## Latihan 2.2 — Rating toko bernilai 0,0

**Dinilai.** Jawaban ditulis pada **`dw-module-02/latihan-rating-toko.md`**.

Tentukan dengan bukti apakah `produk.rating_toko` = 0,0 adalah rating sungguhan atau penanda:
bandingkan dengan nilai positif terkecil, hitung rata-rata dengan dan tanpa 0,0, dan uji
hubungannya dengan kategori dan provinsi toko. Lalu periksa gagasan "isi saja dari rating produk
lain di toko yang sama": apakah rating toko sama untuk semua produk dalam satu toko? Apa artinya
bagi gagasan itu? Catat keputusan Anda pada log.

```python
produk = pd.read_csv(RAW / "produk.csv", dtype=str, keep_default_na=False)

produk["rating_toko_num"] = pd.to_numeric(
    produk["rating_toko"],
    errors="coerce"
)

nol = produk["rating_toko_num"].eq(0)
positif = produk.loc[produk["rating_toko_num"] > 0, "rating_toko_num"]

print("Jumlah rating 0,0 :", int(nol.sum()))
print("Nilai positif terkecil :", positif.min())
print("Rata-rata dengan 0,0 :", round(produk["rating_toko_num"].mean(), 3))
print("Rata-rata tanpa 0,0 :", round(positif.mean(), 3))
```

```python
produk["rating_toko_status"] = np.where(
    produk["rating_toko_num"].eq(0),
    "nol",
    np.where(produk["rating_toko_num"].gt(0), "positif", "hilang")
)

valid = produk["rating_toko_status"].isin(["nol", "positif"])

def uji_rating_kategori(kolom):
    tabel = pd.crosstab(
        produk.loc[valid, kolom],
        produk.loc[valid, "rating_toko_status"]
    )
    return tabel, stats.chi2_contingency(tabel)

for kolom in ["kategori", "provinsi_toko"]:
    tabel, hasil_chi = uji_rating_kategori(kolom)
    print(f"\n{kolom}")
    print(tabel)
    print(f"Chi-Square = {hasil_chi.statistic:.3f}, p-value = {hasil_chi.pvalue:.4f}")
```

```python
konsistensi = produk.groupby("id_toko")["rating_toko_num"].nunique(dropna=True)

print("\nJumlah toko :", len(konsistensi))
print("Toko dengan >1 rating :", int((konsistensi > 1).sum()))
print("Toko dengan 1 rating :", int((konsistensi == 1).sum()))
print("Persentase konsisten :", round(100 * (konsistensi == 1).mean(), 2), "%")
```

```python
tidak_konsisten = konsistensi[konsistensi > 1]

print("\nContoh toko tidak konsisten:")
print(
    produk[
        produk["id_toko"].isin(tidak_konsisten.index)
    ][["id_toko", "rating_toko_num"]]
    .sort_values(["id_toko", "rating_toko_num"])
    .head(20)
)
```

## Tugas Individu

Dikerjakan di luar sesi. Folder `dw-module-02/` (notebook, keluaran, laporan, jawaban latihan, dan salinan
`log-keputusan.csv` yang ditulis otomatis oleh `catat_keputusan()`)
dikompres menjadi **`dw-module-02.zip`** dan diunggah ke tugas *Tugas Individu — Modul 02*;
empat pertanyaan analisis dijawab langsung pada formulir tugas yang sama.

**1. Sensor.** Selesaikan Latihan 2.1 dan simpan `keluaran/sensor_m02.parquet`: grid 10 menit lengkap
untuk ketiga gudang, penanda diungkap, interpolasi linear **hanya** pada celah yang Anda nyatakan
layak, kolom `baris_sisipan`, `suhu_c_status`, `suhu_c_metode` (`teramati`, `interpolasi_linear`,
`tidak_diisi`), dan pasangannya untuk kelembapan. `pintu_terbuka` pada baris sisipan tidak diisi.
Nilai 85,0 tidak disentuh. Catat keputusannya pada log (`sumber_kolom` memuat `sensor_gudang`).

```python
s = s.sort_values(["id_gudang", "waktu"]).reset_index(drop=True)

def panjang_celah(m: pd.Series) -> pd.Series:
    """Panjang setiap run True berurutan pada Series boolean."""
    grup = (m != m.shift()).cumsum()
    r = m.groupby(grup).agg(["first", "size"])
    return r.loc[r["first"], "size"]

ringkas_celah = {}
for g, d in s.groupby("id_gudang"):
    pj = panjang_celah(d.baris_sisipan)
    ringkas_celah[g] = {
        "baris_hilang": int(d.baris_sisipan.sum()),
        "jumlah_celah": len(pj),
        "celah_terpanjang": int(pj.max()) if len(pj) else 0,
        "panjang_tiap_celah": pj.tolist(),
    }
pd.DataFrame(ringkas_celah).T
```

```python
for k in ["suhu_c", "kelembapan_persen"]:
    num = pd.to_numeric(s[k].str.strip(), errors="coerce")
    print(k, "| teks non-angka:", s.loc[num.isna() & s[k].notna() & s[k].ne(""), k].value_counts().to_dict())
    print(num.describe().round(2).to_dict())
    print("nilai paling sering di ujung:", num.round(1).value_counts().loc[lambda x: x.index.isin(num.nsmallest(30).round(1).tolist() + num.nlargest(30).round(1).tolist())].head(8).to_dict())
```

```python
PENANDA_SUHU = {-127.0, -999.0}          # TODO: cocokkan dengan keluaran pemeriksaan
PENANDA_LEMBAP = {0.0, -999.0}           # kelembapan udara tidak pernah 0 %
TOKEN_TEKS = {"na", "n/a", "null", "none", "-", "?", "error"}

def status_sensor(raw: pd.Series, num: pd.Series, penanda_angka: set, sisipan: pd.Series) -> pd.Series:
    teks = raw.fillna("").str.strip()
    st = np.where(teks.eq(""), "kosong", "teramati")
    st = np.where(teks.str.lower().isin(TOKEN_TEKS) | num.isin(list(penanda_angka)), "penanda", st)
    return pd.Series(np.where(sisipan, "baris_hilang", st), index=raw.index)

for k, pen, nama in [("suhu_c", PENANDA_SUHU, "suhu_c"), ("kelembapan_persen", PENANDA_LEMBAP, "kelembapan_persen")]:
    s[f"{k}_num"] = pd.to_numeric(s[k].str.strip(), errors="coerce")
    s[f"{k}_status"] = status_sensor(s[k], s[f"{k}_num"], pen, s.baris_sisipan)
    # nilai analisis: hanya yang teramati; penanda, kosong, dan sisipan menjadi NaN
    s[f"{k}_ana"] = s[f"{k}_num"].where(s[f"{k}_status"].eq("teramati"))

rek_sensor = (s.groupby("id_gudang")[["suhu_c_status", "kelembapan_persen_status"]]
                .apply(lambda d: d.apply(pd.Series.value_counts).fillna(0).astype(int)))
rek_sensor
```

```python
UKURAN_UJI = 300
PANJANG_UJI = [1, 2, 3, 6, 12, 36, 72]       # titik; 36 = 6 jam
rng = np.random.default_rng(SEED)

def uji_celah(x: pd.Series, L: int, n: int) -> pd.DataFrame:
    v = x.where(x != 85.0).to_numpy(float)    # 85,0 dikeluarkan dari uji
    ok = ~np.isnan(v)
    jumlah_ok = np.convolve(ok.astype(int), np.ones(L, int), "valid")
    cond = (jumlah_ok[1:len(v) - L] == L) & ok[0:len(v) - L - 1] & ok[L + 1:len(v)]
    mulai = np.flatnonzero(cond) + 1
    if len(mulai) == 0:
        return pd.DataFrame()
    mulai = rng.choice(mulai, size=min(n, len(mulai)), replace=False)
    rata = np.nanmean(v)
    baris = []
    for i in mulai:
        a, b = v[i - 1], v[i + L]
        benar = v[i:i + L]
        lin = a + (b - a) * np.arange(1, L + 1) / (L + 1)
        for metode, dugaan in [("rata_rata", np.full(L, rata)), ("ffill", np.full(L, a)), ("interpolasi_linear", lin)]:
            e = dugaan - benar
            baris.append({"metode": metode, "abs": np.abs(e), "kuad": e ** 2, "err": e})
    hasil = pd.DataFrame(baris)
    return hasil.groupby("metode").agg(
        MAE=("abs", lambda a: np.concatenate(a.values).mean()),
        RMSE=("kuad", lambda a: np.sqrt(np.concatenate(a.values).mean())),
        bias=("err", lambda a: np.concatenate(a.values).mean()),
        n_uji=("abs", "size"),
    ).reset_index()

hasil_uji = []
for k in ["suhu_c", "kelembapan_persen"]:
    for L in PANJANG_UJI:
        gabung = []
        for g, d in s.groupby("id_gudang"):
            r = uji_celah(d[f"{k}_ana"].reset_index(drop=True), L, UKURAN_UJI)
            if len(r):
                r["id_gudang"] = g
                gabung.append(r)
        if gabung:
            r = pd.concat(gabung).groupby("metode", as_index=False)[["MAE", "RMSE", "bias", "n_uji"]].agg(
                {"MAE": "mean", "RMSE": "mean", "bias": "mean", "n_uji": "sum"})
            r.insert(0, "kolom", k)
            r.insert(1, "panjang_celah", L)
            r.insert(2, "durasi_menit", L * 10)
            hasil_uji.append(r)

evaluasi_sensor = pd.concat(hasil_uji, ignore_index=True).round(3)
evaluasi_sensor.to_csv(OUT / "evaluasi_interpolasi_sensor.csv", index=False)
evaluasi_sensor.pivot_table(index=["kolom", "panjang_celah"], columns="metode", values="MAE")
```

```python
mae = evaluasi_sensor.pivot_table(index=["kolom", "panjang_celah"], columns="metode", values="MAE")
mae["lolos"] = (mae.interpolasi_linear <= mae[["ffill", "rata_rata"]].min(axis=1)) & \
               (mae.interpolasi_linear <= 0.5 * mae.rata_rata)
lolos_per_L = mae["lolos"].groupby("panjang_celah").all()
MAX_GAP = int(lolos_per_L[lolos_per_L].index.max()) if lolos_per_L.any() else 0
print("MAX_GAP =", MAX_GAP, "titik =", MAX_GAP * 10, "menit")
mae.round(3)
```

```python
def isi_celah_pendek(d: pd.DataFrame, kol: str, max_gap: int) -> pd.DataFrame:
    """Interpolasi linear (berbasis waktu) hanya pada celah <= max_gap yang diapit nilai teramati."""
    x = d[f"{kol}_ana"].where(d[f"{kol}_ana"] != 85.0)           # 85,0 bukan jangkar
    grup = x.notna().cumsum()
    panjang = x.isna().groupby(grup).transform("sum")
    ada_85 = (d[f"{kol}_ana"] == 85.0).groupby(grup).transform("max")
    lin = x.set_axis(d["waktu"]).interpolate(method="time", limit_area="inside").to_numpy()
    boleh = d[f"{kol}_status"].ne("teramati") & x.isna() & panjang.le(max_gap) & ~ada_85 & ~np.isnan(lin)
    akhir = d[f"{kol}_num"].where(d[f"{kol}_status"].eq("teramati"))
    akhir = akhir.mask(boleh, pd.Series(lin, index=d.index))
    d[kol] = akhir
    d[f"{kol}_metode"] = np.where(boleh, "interpolasi_linear",
                          np.where(d[f"{kol}_status"].eq("teramati"), "teramati", "tidak_diisi"))
    return d

potongan = []
for g, d in s.groupby("id_gudang"):
    d = d.copy()
    for k in ["suhu_c", "kelembapan_persen"]:
        d = isi_celah_pendek(d, k, MAX_GAP)
    potongan.append(d)
sensor_m02 = pd.concat(potongan, ignore_index=True)

# pintu_terbuka tidak diisi pada baris sisipan
if "pintu_terbuka" in sensor_m02:
    sensor_m02.loc[sensor_m02.baris_sisipan, "pintu_terbuka"] = pd.NA

kolom_simpan = ["waktu", "id_gudang", "baris_sisipan", "suhu_c", "suhu_c_status", "suhu_c_metode",
                "kelembapan_persen", "kelembapan_persen_status", "kelembapan_persen_metode"]
if "pintu_terbuka" in sensor_m02:
    kolom_simpan.append("pintu_terbuka")
sensor_m02[kolom_simpan].to_parquet(OUT / "sensor_m02.parquet", index=False)

# pemeriksaan
assert len(sensor_m02) == 25920
assert sensor_m02.groupby("id_gudang").size().nunique() == 1
teramati = sensor_m02.suhu_c_status.eq("teramati")
assert sensor_m02.loc[teramati, "suhu_c"].equals(sensor_m02.loc[teramati, "suhu_c_num"])   # teramati tidak berubah
assert (sensor_m02.loc[sensor_m02.suhu_c_num.eq(85.0), "suhu_c_metode"] == "teramati").all()  # 85,0 utuh
sensor_m02.groupby("id_gudang")[["suhu_c_metode", "kelembapan_persen_metode"]].agg(lambda c: c.value_counts().to_dict())
```

```python
n_sisip = int(s.baris_sisipan.sum())
n_pen_s = int(s.suhu_c_status.eq("penanda").sum())
n_pen_k = int(s.kelembapan_persen_status.eq("penanda").sum())
n_int = int(sensor_m02[["suhu_c_metode", "kelembapan_persen_metode"]].eq("interpolasi_linear").sum().sum())
mx = evaluasi_sensor.query("panjang_celah == @MAX_GAP and metode == 'interpolasi_linear'").groupby("kolom").MAE.first().round(2).to_dict()

log = catat_keputusan([
    {"id": "K-02-009", "modul": 2, "sumber_kolom": "sensor_gudang.waktu",
     "temuan": "baris pengukuran tidak pernah terkirim (celah pada grid 10 menit)",
     "bukti": f"{n_sisip} baris sisipan; per gudang {s.groupby('id_gudang').baris_sisipan.sum().to_dict()}; celah terpanjang {max(v['celah_terpanjang'] for v in ringkas_celah.values())} titik",
     "tindakan": "grid 10 menit dilengkapi; baris sisipan diberi baris_sisipan=True dan status baris_hilang",
     "alasan": "kekosongan berupa baris yang hilang tidak tampak pada isna(); tanpa grid, interpolasi dan rata-rata waktu menyesatkan",
     "baris_terdampak": n_sisip, "id_anomali": "⟦A-xx dari register Modul 1⟧"},
    {"id": "K-02-010", "modul": 2, "sumber_kolom": "sensor_gudang.suhu_c;sensor_gudang.kelembapan_persen",
     "temuan": "nilai mustahil secara fisik bertindak sebagai penanda",
     "bukti": f"penanda suhu {n_pen_s} baris, kelembapan {n_pen_k} baris; himpunan suhu {sorted(PENANDA_SUHU)}, kelembapan {sorted(PENANDA_LEMBAP)}",
     "tindakan": "penanda menjadi NaN; status penanda pada suhu_c_status dan kelembapan_persen_status; nilai 85,0 tidak disentuh",
     "alasan": "gudang berpendingin tidak mungkin bersuhu penanda dan kelembapan udara tidak pernah 0 %",
     "baris_terdampak": n_pen_s + n_pen_k, "id_anomali": "⟦A-xx⟧"},
    {"id": "K-02-011", "modul": 2, "sumber_kolom": "sensor_gudang.suhu_c;sensor_gudang.kelembapan_persen",
     "temuan": "interpolasi linear hanya layak untuk celah pendek",
     "bukti": f"uji sembunyi (titik tunggal dan blok 6 jam): MAE interpolasi pada L={MAX_GAP} titik {mx}; batas ditentukan dari evaluasi_interpolasi_sensor.csv",
     "tindakan": f"interpolasi linear hanya pada celah <= {MAX_GAP} titik yang diapit nilai teramati; sisanya tidak_diisi",
     "alasan": "celah panjang meluruhkan akurasi interpolasi dan menghapus dinamika harian (pintu terbuka, siklus pendinginan)",
     "baris_terdampak": n_int, "id_anomali": "⟦A-xx⟧"},
])
```

**2. Analisis sensitivitas rating.** Bila rating yang hilang rata-rata lebih rendah $\delta$ daripada
rating yang teramati, rata-rata rating pesanan selesai menjadi

$$\bar{r}(\delta) = \frac{\sum r_{\text{teramati}} + k\,(\bar{r}_{\text{teramati}} + \delta)}{n_{\text{teramati}} + k}$$

dengan $k$ jumlah rating yang hilang. Hitung untuk $\delta \in \{0; -0{,}25; -0{,}5; -0{,}75; -1; -1{,}5; -2\}$,
untuk semua pesanan dan per kanal. Simpan `keluaran/sensitivitas_rating.csv` (kolom `delta`,
`rata_semua`, `rata_app`, `rata_web`) dan grafik `keluaran/05_sensitivitas_rating.png`. Manajemen
menargetkan rata-rata rating minimal 4,0: pada $\delta$ berapa target itu terlewati?

```python
produk["kategori_std"] = produk["kategori"].str.strip().str.lower()
valid = produk["rating_toko_status"].isin(["nol", "positif"])
tab = pd.crosstab(produk.loc[valid, "kategori_std"], produk.loc[valid, "rating_toko_status"])
chi = stats.chi2_contingency(tab)
print(tab, f"\nChi-Square = {chi.statistic:.3f}, dof = {chi.dof}, p = {chi.pvalue:.4f}")
print("sel dengan frekuensi harapan < 5:", int((chi.expected_freq < 5).sum()), "dari", chi.expected_freq.size)

tanpa_nol = produk.loc[produk.rating_toko_num > 0].groupby("id_toko").rating_toko_num.nunique()
print("toko dengan >1 rating positif berbeda:", int((tanpa_nol > 1).sum()), "dari", len(tanpa_nol))
```

```python
n_nol = int(produk.rating_toko_num.eq(0).sum())
log = catat_keputusan([
    {"id": "K-02-012", "modul": 2, "sumber_kolom": "produk.rating_toko",
     "temuan": "rating_toko = 0,0 adalah penanda, bukan rating sungguhan",
     "bukti": (f"{n_nol} nilai 0,0; nilai positif terkecil 3,2 (celah 3,2 ke 0 tidak wajar untuk skala rating); "
               f"rata-rata 3,819 dengan 0,0 vs 4,114 tanpa 0,0; tidak terkait provinsi toko (chi2 p=0,92); "
               f"kategori setelah penyeragaman huruf p=⟦isi dari sel di atas⟧"),
     "tindakan": "0,0 menjadi NaN; produk.rating_toko_status=penanda; tidak diimputasi",
     "alasan": ("rating toko berbeda antarproduk pada hampir semua toko (168 dari 177 toko memiliki lebih dari satu nilai), "
                "sehingga 'isi dari produk lain di toko yang sama' tidak punya dasar: nilai itu bukan atribut toko"),
     "baris_terdampak": n_nol, "id_anomali": "⟦A-xx⟧"},
])

print("[OK] Keputusan K-02-012 berhasil dicatat.")
```

```python
rat = pd.to_numeric(mentah.rating_ulasan.str.strip(), errors="coerce")
selesai_r = mentah.status.str.lower().str.strip().eq("selesai")
amat = selesai_r & rat.between(1, 5)
hilang_r = selesai_r & ~amat
DELTA = [0, -0.25, -0.5, -0.75, -1, -1.5, -2]

def r_bar(mask_amat: pd.Series, mask_hilang: pd.Series, delta: float) -> float:
    n, k = int(mask_amat.sum()), int(mask_hilang.sum())
    jumlah, rata = rat[mask_amat].sum(), rat[mask_amat].mean()
    return (jumlah + k * (rata + delta)) / (n + k)

kanal = mentah.kanal.str.lower().str.strip()
sens = pd.DataFrame({
    "delta": DELTA,
    "rata_semua": [r_bar(amat, hilang_r, d) for d in DELTA],
    "rata_app": [r_bar(amat & kanal.eq("app"), hilang_r & kanal.eq("app"), d) for d in DELTA],
    "rata_web": [r_bar(amat & kanal.eq("web"), hilang_r & kanal.eq("web"), d) for d in DELTA],
}).round(4)
sens.to_csv(OUT / "sensitivitas_rating.csv", index=False)

# grafik
fig, ax = plt.subplots(figsize=(7.5, 4))
for kol, lab in [("rata_semua", "semua"), ("rata_app", "app"), ("rata_web", "web")]:
    ax.plot(sens.delta, sens[kol], marker="o", label=lab)
ax.axhline(4.0, color="#b2182b", ls="--", lw=1, label="target 4,0")
ax.set_xlabel("δ (selisih rata-rata rating hilang terhadap teramati)")
ax.set_ylabel("rata-rata rating pesanan selesai")
ax.set_title("Sensitivitas rata-rata rating terhadap asumsi MNAR")
ax.invert_xaxis(); ax.legend(frameon=False)
fig.savefig(OUT / "05_sensitivitas_rating.png", dpi=120, bbox_inches="tight")
plt.show()

# δ saat rata-rata = 4,0  (selesaikan rumus untuk δ)
def delta_target(mask_amat, mask_hilang, target=4.0):
    n, k = int(mask_amat.sum()), int(mask_hilang.sum())
    return (target - rat[mask_amat].mean()) * (n + k) / k

rata_amat = {"semua": rat[amat].mean(),
             "app": rat[amat & kanal.eq("app")].mean(),
             "web": rat[amat & kanal.eq("web")].mean()}
dt = {"semua": delta_target(amat, hilang_r),
      "app": delta_target(amat & kanal.eq("app"), hilang_r & kanal.eq("app")),
      "web": delta_target(amat & kanal.eq("web"), hilang_r & kanal.eq("web"))}
print("rata-rata teramati:", {a: round(b, 3) for a, b in rata_amat.items()})
print("δ saat rata-rata = 4,0:", {a: round(b, 3) for a, b in dt.items()})
sens
```

```python
log = catat_keputusan([
    {"id": "K-02-013", "modul": 2, "sumber_kolom": "transaksi.rating_ulasan",
     "temuan": "kesimpulan kepuasan sensitif terhadap asumsi MNAR",
     "bukti": f"rata-rata teramati {rata_amat['semua']:.3f}; δ untuk rata-rata 4,0 = {dt['semua']:.3f} (semua), app {dt['app']:.3f}, web {dt['web']:.3f}; k={int(hilang_r.sum())}",
     "tindakan": "analisis sensitivitas δ ∈ {0;-0,25;-0,5;-0,75;-1;-1,5;-2}; tabel dan grafik 05 disimpan; tidak ada imputasi",
     "alasan": "MNAR tidak dapat dibuktikan maupun dikoreksi dari data teramati; rentang δ menunjukkan seberapa kuat kesimpulan",
     "baris_terdampak": 0, "id_anomali": "A-03"},
])

print("[OK] K-02-013 berhasil dicatat.")
```

**3. Log keputusan** memuat sekurang-kurangnya **sepuluh** baris `K-02-*`: delapan dari Bagian D ditambah
keputusan Anda untuk sensor dan rating toko. Setiap temuan register Modul 1 Anda yang
`modul_penanganan`-nya 2 dirujuk oleh sekurang-kurangnya satu baris log (kolom `id_anomali`).

**4. `laporan.md`** mengikuti `template-laporan.md`: tabel rekonsiliasi, tabel mekanisme beserta bukti,
tabel evaluasi imputasi ongkir, hasil Latihan 2.1–2.2, tabel sensitivitas beserta kesimpulannya,
rekonsiliasi jumlah baris untuk transaksi **dan** sensor, serta bagian keterbatasan yang menyebut
sekurang-kurangnya satu risiko sisa dari metode imputasi. Setiap angka harus dapat dilacak ke sel
notebook.

**Sebelum mengunggah:** *Restart Kernel and Run All Cells*, jalankan **Checkpoint** di Workbench
sampai tidak ada butir GAGAL, lalu kompres
direktori itu menjadi `dw-module-02.zip`.
