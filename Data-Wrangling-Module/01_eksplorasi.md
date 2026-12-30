# Modul 1 — Eksplorasi Data untuk Deteksi Anomali

**Praktikum Data Wrangling (SD25-20007) · Program Studi Sains Data ITERA**

> **Starter versi 2026.4.** Menggantikan `01_pembuka.ipynb` versi awal yang seluruhnya berupa `TODO`.
> Prosedur terbimbing Bagian A–D kini berisi kode lengkap dan pembahasan, seperti Modul 2 dan
> seterusnya. Berkas lama boleh dihapus atau disimpan sebagai cadangan.

Salin notebook ini ke `modul-01-eksplorasi/01_eksplorasi.ipynb` pada workspace Anda; seluruh keluaran
ditulis ke `modul-01-eksplorasi/keluaran/`. Buku ajar: Bab 2 (Masalah Umum pada Data Mentah) dan
Bab 3 (Eksplorasi Data).

| Bagian | Isi notebook ini | Dikerjakan sendiri? |
|---|---|---|
| A–D Prosedur terbimbing | **kode lengkap dan pembahasan** | dijalankan, dibaca, dan lulus checkpoint |
| Latihan 1.1–1.2 | kerangka `TODO` | **ya** |
| Tugas Individu | petunjuk | **ya** — `profil-data.md`, register ≥ 12 temuan, `jawaban-analisis.md` |

Bagian A–D bukan untuk disalin tanpa dibaca. Angka pada sel pembahasan berlaku untuk dataset
Lapak Sumatera 2026.1; cocokkan dengan keluaran sel Anda sendiri. Latihan dan tugas memakai
**cara berpikir yang sama** pada `produk.csv` dan pada temuan yang belum masuk register.

**Aturan main**
1. `data/raw/` bersifat *read-only* — jangan pernah menulis ke sana.
2. Modul ini **tidak memperbaiki** data. Tugasnya menemukan dan mengukur.
3. Setiap angka pada register anomali harus berasal dari sel kode.
4. Sebelum dikumpulkan: *Kernel → Restart Kernel and Run All Cells*.

## Bagian A — Membaca data mentah secara aman

### A.1 Menentukan akar repositori

```python
import sys
from pathlib import Path
import matplotlib

if "ipykernel" not in sys.modules:
    import warnings
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=r"FigureCanvas\w* is non-interactive")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import missingno as msno

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "raw").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError(
        "Folder data/raw/ (dataset mentah) belum ada di folder data-wrangling/. Di aplikasi "
        "DSWorkbench, nyalakan Local Runner lalu tekan Siapkan berkas modul pada modul ini; "
        "dataset disiapkan ke data/raw/. Setelah itu jalankan ulang sel ini."
    )
RAW = ROOT / "data" / "raw"

OUT = ROOT / "dw-module-01" / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 140)
print("Akar repositori:", ROOT.name)
print("Folder keluaran siap di:", OUT.resolve())
```

### A.2 Membaca dua kali

`transaksi.csv` dibaca sebagai teks apa adanya (`dtype=str`, `keep_default_na=False`), lalu dengan
inferensi tipe bawaan pandas. Jumlah barisnya sama; yang dibandingkan adalah *isi* selnya.

```python
# 1) Apa adanya: semua kolom teks, tidak ada token yang diubah menjadi NaN.
mentah = pd.read_csv(RAW / "transaksi.csv", dtype=str, keep_default_na=False)

# 2) Dengan inferensi tipe bawaan pandas.
tebak = pd.read_csv(RAW / "transaksi.csv")

print(mentah.shape, tebak.shape)
pd.DataFrame({"tebakan_pandas": tebak.dtypes.astype(str),
              "nilai_kosong_setelah_tebak": tebak.isna().sum()})
```

```python
def token_bukan_angka(seri: pd.Series) -> pd.Series:
    """Frekuensi nilai teks yang gagal dikonversi menjadi angka."""
    angka = pd.to_numeric(seri, errors="coerce")
    return seri[angka.isna()].value_counts(dropna=False)

for kolom in ["jumlah", "harga_satuan", "diskon_persen", "ongkir",
              "total_bayar", "lama_kirim_hari", "rating_ulasan"]:
    token = token_bukan_angka(mentah[kolom])
    if len(token):
        print(f"{kolom:<16}", {repr(k): int(v) for k, v in token.items()})
```

**Pembahasan A.2**

- Kedua pembacaan menghasilkan **24.288 baris × 18 kolom**.
- `ongkir` secara makna adalah angka, tetapi ditebak sebagai **teks**. Penyebabnya token **`"-"` pada
  36 baris**: satu token saja cukup untuk mengubah tipe seluruh kolom.
- Pada pembacaan bawaan `ongkir` kosong terhitung **1.075**, padahal sel yang tidak dapat dipakai
  sebagai angka ada **1.111** (1.075 kosong + 36 `"-"`). Token `"-"` lolos sebagai teks dan tidak
  terhitung kosong.
- `lama_kirim_hari` (3.239 kosong) dan `rating_ulasan` (7.496 kosong) ditebak `float64` karena ada
  kekosongan, bukan karena nilainya pecahan.
- `id_pelanggan` kosong pada **418 baris**. Pembacaan bawaan mengubahnya menjadi `NaN`, sehingga
  string kosong tidak dapat lagi dibedakan dari nilai yang memang tidak ada.
- `pd.to_numeric(errors="coerce")` di sini dipakai sebagai alat **diagnosis**: token dicatat dulu
  jenis dan jumlahnya, baru kemudian (di modul berikutnya) diputuskan penanganannya.

## Bagian B — Profil struktur dan kualitas

### B.1 Profil per kolom

Profil dibangun dari data teks apa adanya agar string kosong ikut terhitung sebagai kekosongan.

```python
def profil_kolom(df_teks: pd.DataFrame) -> pd.DataFrame:
    baris = []
    for kolom in df_teks.columns:
        s = df_teks[kolom]
        kosong = s.str.strip().eq("")
        angka = pd.to_numeric(s[~kosong], errors="coerce")
        porsi_angka = angka.notna().mean() if (~kosong).any() else 0.0
        baris.append({
            "kolom": kolom,
            "kosong": int(kosong.sum()),
            "persen_kosong": round(100 * kosong.mean(), 2),
            "nilai_unik": s[~kosong].nunique(),
            "porsi_numerik": round(porsi_angka, 3),
            "min_numerik": angka.min() if porsi_angka > 0.9 else None,
            "maks_numerik": angka.max() if porsi_angka > 0.9 else None,
            "contoh": list(s[~kosong].drop_duplicates().head(3)),
        })
    return pd.DataFrame(baris)

profil = profil_kolom(mentah)
profil.to_csv(OUT / "profil_transaksi.csv", index=False)
profil
```

**Pembahasan B.1**

- Kolom campuran (`porsi_numerik` di antara 0 dan 1): hanya **`ongkir`** (0,998), konsisten dengan
  temuan A.2.
- `nilai_unik` terlalu besar untuk kolom kategorikal: `metode_bayar` **16** (kamus data: 5),
  `status` **8** (4), `provinsi_tujuan` **20** (10), `kota_tujuan` **28** (10).
- `kanal` 2 dan `kurir` 5 sesuai kamus data. Temuan nol tetap dilaporkan; itu juga informasi.
- Nilai ekstrem yang melanggar kamus data: `jumlah` minimum **−5**, `lama_kirim_hari` minimum **−1**
  dan maksimum **999**, `rating_ulasan` minimum **0**.
- Profil harus dibangun dari `mentah`. Bila dibangun dari hasil inferensi, token `"-"` pada `ongkir`
  tidak pernah muncul.

### B.2 Statistik deskriptif

Data hasil konversi berikut **hanya** dipakai untuk statistik. Rasio rata-rata terhadap median yang
jauh dari 1 adalah petunjuk; minimum, maksimum, dan persentil adalah buktinya.

```python
kolom_angka = ["jumlah", "harga_satuan", "diskon_persen", "ongkir",
               "total_bayar", "lama_kirim_hari", "rating_ulasan"]
angka = mentah[kolom_angka].apply(pd.to_numeric, errors="coerce")

ringkas = angka.describe(percentiles=[.01, .25, .5, .75, .99]).T
ringkas["rasio_mean_median"] = (ringkas["mean"] / ringkas["50%"]).round(2)
ringkas.round(2)
```

**Pembahasan B.2**

| Kolom | Rata-rata | Median | Rasio | Yang terlihat |
|---|---:|---:|---:|---|
| `harga_satuan` | 248.658 | 63.000 | **3,95** | Maksimum 146.250.000 dan p99 1.405.500: ada nilai sekitar 100 kali harga wajar |
| `total_bayar` | 405.108 | 144.000 | **2,81** | Ikut terdorong harga yang terlalu besar dan pembelian berjumlah besar |
| `lama_kirim_hari` | 7,37 | 3 | **2,46** | Maksimum **999** dan minimum **−1**, padahal p99 hanya 14 |
| `diskon_persen` | 9,04 | 5 | 1,81 | Distribusi diskret dengan banyak 0; rasio besar di sini **bukan** tanda pencilan |
| `jumlah` | 2,81 | 2 | 1,41 | p99 = 5 tetapi maksimum 198, dan minimum −5 |
| `ongkir` | 21.105 | 15.500 | 1,36 | Maksimum 1.029.000 |
| `rating_ulasan` | 3,53 | 4 | **0,88** | Rasio di bawah 1: ada nilai **0**, di luar skala 1–5 |

Rasio saja tidak cukup. `lama_kirim_hari` (p99 = 14, maksimum 999) dan `rating_ulasan` (minimum 0)
baru terlihat janggal ketika minimum, maksimum, dan persentilnya dibaca berdampingan.

### B.3 Nilai kategorikal

```python
for kolom in ["kanal", "metode_bayar", "status", "kurir", "provinsi_tujuan"]:
    print(f"\n== {kolom} ({mentah[kolom].nunique()} nilai unik)")
    print(mentah[kolom].value_counts().to_string())

# kota_tujuan terlalu banyak untuk dibaca satu per satu: 30 teratas, dengan repr
# supaya spasi di ujung nilai ikut terlihat.
print("\n== kota_tujuan, 30 teratas")
print({repr(k): int(v) for k, v in mentah.kota_tujuan.value_counts().head(30).items()})
```

**Pembahasan B.3**

| Kolom | Nilai unik | Kamus data | Varian yang ditemukan |
|---|---:|---:|---|
| `metode_bayar` | 16 | 5 | `E-Wallet`/`e-wallet`/`EWALLET`/`OVO`/`GoPay`; `Transfer Bank`/`Transfer bank`/`transfer`; `COD`/`cod`/`Bayar di Tempat`; `Kartu Kredit`/`kartu kredit`/`CC`; `Paylater`/`PayLater` |
| `status` | 8 | 4 | penulisan huruf kapital (`SELESAI`, `DIBATALKAN`, …) |
| `provinsi_tujuan` | 20 | 10 | singkatan (`Sumut`, `Sumsel`, `Babel`, `Kepri`, `NAD`), ejaan `Sumatra Utara`, huruf kapital |
| `kota_tujuan` | 28 | 10 | `Kota X`, huruf kapital, `Plg`, `B. Lampung`, `Bandarlampung`, `Pekan Baru`, `Pangkal Pinang`, dan `'MEDAN '` dengan spasi di ujung |

- `'MEDAN '` tampak identik dengan `MEDAN` pada `value_counts()` biasa; baru terlihat dengan `repr`
  atau `str.strip()`.
- `OVO` dan `GoPay` adalah **merek**, bukan sekadar variasi penulisan. Memetakannya ke `E-Wallet`
  adalah keputusan yang harus dicatat ketika data dibakukan (Modul 4).

## Bagian C — Mendeteksi anomali

### C.1 Menguji aturan bisnis

Satu aturan, satu *boolean mask*, satu nama yang jelas. Nama aturan dipakai lagi pada kolom
`cara_deteksi` register, sehingga setiap angka dapat ditelusuri ke satu baris kode.

```python
t = mentah.copy()
num = angka   # hasil konversi dari B.2, indeks sama dengan t
subtotal = num.jumlah * num.harga_satuan * (1 - num.diskon_persen / 100)
status_bersih = t.status.str.lower()

aturan = {
    "jumlah_tidak_positif":   num.jumlah < 1,
    "diskon_di_luar_0_50":    ~num.diskon_persen.between(0, 50),
    "diskon_pecahan":         num.diskon_persen.between(0, 1, inclusive="neither"),
    "total_tidak_cocok":      (num.total_bayar - (subtotal + num.ongkir)).abs() > 1,
    "lama_kirim_di_luar_1_30": num.lama_kirim_hari.notna()
                               & ~num.lama_kirim_hari.between(1, 30),
    "lama_kirim_pada_status_salah":
        num.lama_kirim_hari.notna() & ~status_bersih.isin(["selesai", "dikembalikan"]),
    "rating_di_luar_1_5":     num.rating_ulasan.notna() & ~num.rating_ulasan.between(1, 5),
    "status_huruf_kapital":   t.status.ne(status_bersih),
    "pelanggan_kosong_di_app": t.id_pelanggan.eq("") & t.kanal.eq("app"),
}

hasil = pd.DataFrame({
    "baris_melanggar": {k: int(m.sum()) for k, m in aturan.items()},
    "persen": {k: round(100 * m.mean(), 2) for k, m in aturan.items()},
})
hasil.sort_values("baris_melanggar", ascending=False)
```

```python
# Membedah pelanggaran: nilai apa saja yang melanggar, dan di kanal mana.
lama = num.lama_kirim_hari
print("lama_kirim di luar 1-30 :", lama[aturan["lama_kirim_di_luar_1_30"]].value_counts().to_dict())
print("rating di luar 1-5      :", num.rating_ulasan[aturan["rating_di_luar_1_5"]].value_counts().to_dict(),
      "| kanal:", t.loc[aturan["rating_di_luar_1_5"], "kanal"].value_counts().to_dict())
print("jumlah tidak positif    :", num.jumlah[aturan["jumlah_tidak_positif"]].value_counts().sort_index().to_dict())
print("diskon pecahan          :", sorted(num.diskon_persen[aturan["diskon_pecahan"]].unique()))
print("pelanggan kosong        :", t.loc[t.id_pelanggan.eq(""), "kanal"].value_counts().to_dict())
print("baris yang tidak dapat diperiksa total_tidak_cocok (ongkir bukan angka):", int(num.ongkir.isna().sum()))
```

**Pembahasan C.1**

| Aturan | Baris | % | Catatan |
|---|---:|---:|---|
| `rating_di_luar_1_5` | 2.805 | 11,55 | Seluruhnya bernilai **0** dan seluruhnya kanal **`app`** |
| `total_tidak_cocok` | 751 | 3,09 | Selisih dari rumus kamus data lebih dari Rp1 |
| `diskon_pecahan` | 515 | 2,12 | Diskon ditulis 0,05–0,25, bukan 5–25 |
| `status_huruf_kapital` | 466 | 1,92 | |
| `lama_kirim_di_luar_1_30` | 127 | 0,52 | 92 baris bernilai `999` dan 35 baris bernilai `-1` |
| `jumlah_tidak_positif` | 70 | 0,29 | −1 sampai −5 |
| tiga aturan lain | 0 | 0,00 | `diskon_di_luar_0_50`, `lama_kirim_pada_status_salah`, `pelanggan_kosong_di_app` — temuan nol tetap dilaporkan |

- Rating 0 hanya ada pada satu kanal dan berada di luar skala. Itu pola **penanda**, bukan penilaian
  pelanggan; `999` dan `-1` pada lama kirim berpola sama. Akibatnya bagi perbandingan antarkanal
  Anda hitung sendiri pada Pertanyaan Analisis 2.
- **1.111 baris tidak dapat diperiksa** oleh `total_tidak_cocok`: `ongkir`-nya kosong atau `"-"`,
  selisihnya `NaN`, dan `NaN > 1` bernilai `False`. Baris itu tidak terhitung melanggar bukan karena
  benar, melainkan karena tidak dapat diperiksa. Keterbatasan ini dicatat pada register.
- `id_pelanggan` kosong (418 baris) seluruhnya kanal web. Kamus data mengizinkan pembelian tamu di
  web, jadi ini **bukan** anomali.

### C.2 Format dan rentang waktu

Kolom waktu tidak diubah menjadi `datetime` dahulu. Polanya dikenali dengan ekspresi reguler, lalu
diperiksa pola mana yang muncul pada kanal mana.

```python
pola = {
    "iso_spasi":  r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$",
    "iso_T_Z":    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
    "dd/mm/yyyy": r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
}
t["pola_waktu"] = "lainnya"
for nama, regex in pola.items():
    t.loc[t.waktu_pesan.str.match(regex), "pola_waktu"] = nama

print(pd.crosstab(t.pola_waktu, t.kanal))

# Tahun yang tertulis, tanpa mengubah tipe kolom.
tahun = t.waktu_pesan.str.extract(r"(\d{4})")[0].astype(int)
print("\n", tahun.value_counts().sort_index().to_dict())
tahun_di_luar = ~tahun.between(2024, 2026)
print("\nTahun di luar 2024-2026:", t.loc[tahun_di_luar, "waktu_pesan"].value_counts().head(3).to_dict(),
      "| kanal:", t.loc[tahun_di_luar, "kanal"].value_counts().to_dict())
print("\nBaris bertahun 2024:")
print(t.loc[tahun == 2024, ["id_pesanan", "waktu_pesan", "kanal"]].to_string())
```

**Pembahasan C.2**

- Ada tiga pola dan tidak ada baris berpola `lainnya`. Tabel silang memisah sempurna: `iso_T_Z`
  **11.114 baris, hanya kanal `app`**; `iso_spasi` 11.217 dan `dd/mm/yyyy` 1.957, hanya kanal `web`.
- Tahun yang tertulis: 1970 (**13**), 2024 (5), 2025 (14.951), 2026 (9.314), 2062 (**5**). Yang di luar
  masa operasi ada **18 baris** (1970 dan 2062).
- `1970-01-01 07:00:00` adalah epoch Unix 0 yang ditulis dalam WIB (UTC+7): nilai bawaan sistem
  ketika waktu tidak terisi. `2062` berpola seperti 2026 dengan digit tertukar.
- **Lima baris bertahun 2024 bukan anomali keterkinian.** Semuanya kanal app, pukul 19:45–20:23
  pada 31 Desember 2024 dengan akhiran `Z` (UTC), yaitu 1 Januari 2025 pukul 02:45–03:23 WIB.
  Dugaan yang didukung tabel silang: kanal app mencatat waktu dalam UTC dan kanal web dalam WIB,
  sehingga pembandingan jam antarkanal bergeser tujuh jam (ditangani Modul 4).

### C.3 Visualisasi

Empat grafik disimpan ke `keluaran/` dengan awalan `01_` sampai `04_`.

```python
import missingno as msno

# 1) Pola nilai hilang. String kosong diubah menjadi NaN hanya untuk grafik.
ax = msno.matrix(t.replace("", np.nan).drop(columns="pola_waktu"),
                 figsize=(10, 4), fontsize=8, sparkline=False)
ax.get_figure().savefig(OUT / "01_pola_nilai_hilang.png", dpi=120, bbox_inches="tight")
plt.show()

# 2) Boxplot harga satuan per kategori produk, sumbu logaritmik.
produk = pd.read_csv(RAW / "produk.csv", dtype=str, keep_default_na=False)
kat = t.merge(produk[["kode_produk", "kategori"]], on="kode_produk", how="left")
kat["harga_satuan"] = pd.to_numeric(kat.harga_satuan, errors="coerce")
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=kat, x="harga_satuan", y="kategori", ax=ax)
ax.set_xscale("log")
fig.savefig(OUT / "02_boxplot_harga.png", dpi=120, bbox_inches="tight")
plt.show()
```

```python
# 3) Jumlah baris per bulan (dari teks tanggal, format ISO saja).
iso = t[t.pola_waktu.isin(["iso_spasi", "iso_T_Z"])].copy()
iso["bulan"] = iso.waktu_pesan.str[:7]
per_bulan = iso[iso.bulan.between("2024-07", "2026-06")] \
    .groupby(["bulan", "kanal"]).size().unstack()
ax = per_bulan.plot(figsize=(10, 3.5), marker=".")
ax.get_figure().savefig(OUT / "03_baris_per_bulan.png", dpi=120, bbox_inches="tight")
plt.show()

# 4) Persentase ongkir kosong per bulan per kanal.
iso["ongkir_kosong"] = iso.ongkir.eq("")
kosong = iso[iso.bulan.between("2024-07", "2026-06")] \
    .groupby(["bulan", "kanal"]).ongkir_kosong.mean().unstack() * 100
ax = kosong.plot(kind="bar", figsize=(11, 3.5), width=.8)
ax.set_ylabel("% ongkir kosong")
ax.get_figure().savefig(OUT / "04_ongkir_kosong_per_bulan.png", dpi=120, bbox_inches="tight")
plt.show()

print(kosong.round(1).loc["2025-07":"2025-11"])
```

**Pembahasan C.3 — dua kalimat per grafik**

1. **Pola nilai hilang.** Kekosongan hanya ada pada `id_pelanggan`, `ongkir`, `lama_kirim_hari`, dan
   `rating_ulasan`; empat belas kolom lain lengkap. Kekosongan `ongkir` menumpuk sebagai satu pita,
   sedangkan `rating_ulasan` tersebar di seluruh berkas — dan grafik ini tidak memperlihatkan 36
   token `"-"` maupun 2.805 rating 0, karena penanda yang tidak kosong tidak tampak sebagai kekosongan.
2. **Boxplot harga per kategori.** Tiap kategori punya titik di ujung kanan yang terpisah sekitar dua
   orde besaran dari kotaknya, pola yang sejalan dengan rasio 3,95 pada B.2. Jumlah kotaknya lebih
   banyak daripada jumlah kategori pada katalog: hitung dan jelaskan sebabnya pada Latihan 1.1.
3. **Baris per bulan.** Volume kedua kanal naik bertahap sepanjang 2025–2026 tanpa bulan yang
   kosong. Titik kanal app pada 2024-12 (5 baris) adalah baris berakhiran `Z` dari C.2, bukan
   transaksi sebelum 2025.
4. **Ongkir kosong per bulan.** Di luar satu periode, kekosongan sekitar 1% di kedua kanal. Pada kanal
   app **September 2025 mencapai 91,5% dan Oktober 43,3%**, sementara web tetap sekitar 1,5%.

Grafik keempat menunjukkan *kapan* dan *di kanal mana* kekosongan menumpuk; ia tidak membuktikan
penyebabnya. Hipotesis penyebab dan cara mengujinya adalah Pertanyaan Analisis 4.

### C.4 Duplikasi dan integritas relasi

```python
dup_eksak = t.drop(columns="pola_waktu").duplicated(keep=False)
dup_kunci = t.duplicated(["id_pesanan", "baris_ke"], keep=False)
print("Baris terlibat duplikat eksak      :", int(dup_eksak.sum()))
print("  ... salinan berlebih (keep=first):", int(t.drop(columns="pola_waktu").duplicated().sum()))
print("Baris terlibat duplikat kunci      :", int(dup_kunci.sum()))
print("Duplikat kunci yang bukan eksak    :", int((dup_kunci & ~dup_eksak).sum()))

yatim = ~t.kode_produk.isin(produk.kode_produk)
print("Baris dengan kode_produk tak dikenal:", int(yatim.sum()))
```

**Pembahasan C.4**

- Duplikat eksak: **384 baris terlibat**, yaitu **192 salinan berlebih**. Kedua angka benar asalkan
  definisinya disebut (`keep=False` menghitung semua anggota kelompok, `keep="first"` hanya salinannya).
- Duplikat kunci 384 dan duplikat kunci yang bukan eksak **0**: seluruh duplikat kunci adalah
  duplikat eksak, tidak ada dua baris berkunci sama dengan isi berbeda.
- Kode produk yang tidak ada di katalog: **77 baris**. Baris-baris inilah yang kategorinya kosong
  setelah `merge` pada grafik kedua.
- Nol pada baris ketiga bukan bukti data bebas duplikat. Pesanan yang terkirim ulang dengan nomor
  pesanan *baru* lolos dari kedua pemeriksaan ini; mencarinya adalah bagian dari Tugas Individu.

## Bagian D — Register anomali

Setiap temuan dicatat dengan cara yang dapat diperiksa ulang: `jumlah_baris` dan `persen` dihitung
dari *mask*, bukan diketik. Register berikut memuat **sepuluh** temuan dari `transaksi.csv` —
syarat checkpoint — dan mencakup kelima jenis masalah serta keenam dimensi kualitas.

```python
def temuan(id_, sumber, jenis, dimensi, deskripsi, cara, mask, contoh_kolom,
           sebab, dampak, prioritas, modul):
    """Satu baris register; jumlah, persen, dan contoh diambil dari mask."""
    return {"id_anomali": id_, "sumber_kolom": sumber, "jenis": jenis,
            "dimensi_kualitas": dimensi, "deskripsi": deskripsi, "cara_deteksi": cara,
            "jumlah_baris": int(mask.sum()), "persen": round(100 * mask.mean(), 2),
            "contoh": t.loc[mask, contoh_kolom].iloc[0],
            "dugaan_penyebab": sebab, "dampak": dampak,
            "prioritas": prioritas, "modul_penanganan": modul}

# Pencilan harga: dibandingkan dengan median harga produk yang SAMA, bukan dengan seluruh kolom.
rasio_harga = num.harga_satuan / num.harga_satuan.groupby(t.kode_produk).transform("median")
harga_jauh = rasio_harga >= 50
salinan = t.drop(columns="pola_waktu").duplicated()

register = pd.DataFrame([
    temuan("A-01", "transaksi.ongkir", "nilai hilang", "kelengkapan",
           "ongkir berupa string kosong",
           "ongkir == ''; persen kosong per bulan per kanal (grafik 04)",
           t.ongkir.eq(""), "id_pesanan",
           "menumpuk pada kanal app September-Oktober 2025; penyebab belum diuji",
           "rata-rata ongkir dan biaya kirim per wilayah bias bila baris kosong diabaikan",
           "tinggi", 2),
    temuan("A-02", "transaksi.ongkir", "inkonsistensi", "validitas",
           "ongkir berisi token '-' sehingga seluruh kolom terbaca sebagai teks",
           "token_bukan_angka()",
           t.ongkir.eq("-"), "id_pesanan",
           "tanda strip dipakai sebagai pengganti nilai yang belum ada",
           "kolom tidak dapat dijumlahkan; to_numeric(coerce) menghapus token tanpa jejak",
           "sedang", 2),
    temuan("A-03", "transaksi.rating_ulasan", "anomali", "validitas",
           "rating bernilai 0, di luar skala 1-5, seluruhnya kanal app",
           "aturan rating_di_luar_1_5",
           aturan["rating_di_luar_1_5"], "id_pesanan",
           "aplikasi menulis 0 untuk rating yang tidak diisi (penanda)",
           "rata-rata rating kanal app tertarik turun; perbandingan kepuasan antarkanal keliru",
           "tinggi", 2),
    temuan("A-04", "transaksi.lama_kirim_hari", "anomali", "validitas",
           "lama kirim bernilai 999 atau -1",
           "aturan lama_kirim_di_luar_1_30",
           aturan["lama_kirim_di_luar_1_30"], "id_pesanan",
           "nilai penanda untuk lama kirim yang belum tercatat",
           "rata-rata lama kirim 7,4 hari padahal mediannya 3; laporan waktu kirim salah",
           "tinggi", 2),
    temuan("A-05", "transaksi.jumlah", "anomali", "validitas",
           "jumlah bernilai negatif (-1 sampai -5)",
           "aturan jumlah_tidak_positif",
           aturan["jumlah_tidak_positif"], "id_pesanan",
           "tanda minus dari pencatatan retur atau salah input",
           "unit terjual dan pendapatan terlalu rendah",
           "tinggi", 3),
    temuan("A-06", "transaksi.harga_satuan", "pencilan", "akurasi",
           "harga satuan sekurang-kurangnya 50 kali median harga produk yang sama",
           "rasio harga_satuan terhadap median harga per produk; boxplot (grafik 02)",
           harga_jauh, "id_pesanan",
           "dugaan salah ketik dua nol tambahan",
           "rata-rata harga 3,95 kali median; pendapatan per kategori melonjak",
           "tinggi", 3),
    temuan("A-07", "transaksi.diskon_persen", "inkonsistensi", "konsistensi",
           "diskon ditulis sebagai pecahan 0,05-0,25, bukan persen 5-25",
           "aturan diskon_pecahan",
           aturan["diskon_pecahan"], "id_pesanan",
           "sebagian sumber mengirim proporsi, bukan persen",
           "rata-rata diskon terlalu kecil; total bayar tidak cocok dengan rumus",
           "sedang", 4),
    temuan("A-08", "transaksi.total_bayar", "anomali", "akurasi",
           "total bayar berbeda dari rumus kamus data lebih dari Rp1",
           "aturan total_tidak_cocok; 1.111 baris tanpa ongkir tidak dapat diperiksa",
           aturan["total_tidak_cocok"], "id_pesanan",
           "sebagian bersamaan dengan diskon pecahan dan harga yang terlalu besar",
           "tidak jelas kolom mana yang benar untuk pelaporan pendapatan",
           "tinggi", 4),
    temuan("A-09", "transaksi.*", "duplikasi", "keunikan",
           "baris duplikat eksak pada seluruh 18 kolom (salinan berlebih)",
           "duplikat eksak, duplicated() dengan keep='first'",
           salinan, "id_pesanan",
           "pesanan terkirim berulang atau batch dimuat dua kali",
           "jumlah pesanan dan pendapatan terhitung ganda",
           "tinggi", 4),
    temuan("A-10", "transaksi.waktu_pesan", "anomali", "keterkinian",
           "tahun 1970 dan 2062, di luar masa operasi",
           "tahun_di_luar rentang 2024-2026",
           tahun_di_luar, "waktu_pesan",
           "1970-01-01 07:00 adalah epoch 0 dalam WIB (nilai bawaan); 2062 digit 2026 tertukar",
           "tren bulanan dan umur pelanggan salah",
           "sedang", 4),
])
register.to_csv(OUT / "register-anomali.csv", index=False)
register[["id_anomali", "sumber_kolom", "jenis", "dimensi_kualitas", "jumlah_baris", "persen", "prioritas"]]
```

**Pembahasan D**

| id | Kolom | Jenis | Dimensi | Baris | % | Prioritas |
|---|---|---|---|---:|---:|---|
| A-01 | `ongkir` | nilai hilang | kelengkapan | 1.075 | 4,43 | tinggi |
| A-02 | `ongkir` | inkonsistensi | validitas | 36 | 0,15 | sedang |
| A-03 | `rating_ulasan` | anomali | validitas | 2.805 | 11,55 | tinggi |
| A-04 | `lama_kirim_hari` | anomali | validitas | 127 | 0,52 | tinggi |
| A-05 | `jumlah` | anomali | validitas | 70 | 0,29 | tinggi |
| A-06 | `harga_satuan` | pencilan | akurasi | 119 | 0,49 | tinggi |
| A-07 | `diskon_persen` | inkonsistensi | konsistensi | 515 | 2,12 | sedang |
| A-08 | `total_bayar` | anomali | akurasi | 751 | 3,09 | tinggi |
| A-09 | seluruh kolom | duplikasi | keunikan | 192 | 0,79 | tinggi |
| A-10 | `waktu_pesan` | anomali | keterkinian | 18 | 0,07 | sedang |

- **Prioritas ditentukan dampak, bukan jumlah baris.** A-06 hanya 119 baris (0,49%) tetapi mengubah
  rata-rata harga menjadi hampir empat kali mediannya, sehingga tetap tinggi.
- **Yang sengaja tidak dicatat sebagai kerusakan:** `id_pelanggan` kosong pada 418 baris web
  (pembelian tamu yang diizinkan kamus data) dan lima baris bertahun 2024 (waktu UTC yang sah).
- **Keterbatasan dicatat, bukan disembunyikan:** A-08 menyebut 1.111 baris yang tidak dapat diperiksa.
- Register ini dipakai sepanjang semester. Untuk Tugas Individu ia dilengkapi menjadi sekurang-kurangnya
  **dua belas** temuan, termasuk dua dari `produk.csv` atau dari hubungan `transaksi.csv` dengan
  `produk.csv` — bahan mentahnya sudah muncul pada B.3, C.3, dan C.4.

## Latihan 1.1 — Memprofilkan katalog produk

**Dikerjakan sendiri.** Terapkan `profil_kolom()` pada `produk.csv`. Kolom `harga_katalog` dan `berat`
tidak dapat langsung dijadikan angka: kelompokkan nilainya menurut pola dengan `str.match` atau
`str.extract`, lalu hitung frekuensi tiap pola. Berapa pola berbeda yang harus ditangani sebelum
kolom `berat` dapat dijumlahkan? Jangan melakukan konversinya; itu pekerjaan Modul 4.

```python
profil_produk = profil_kolom(produk)
profil_produk.to_csv(OUT / "profil_produk.csv", index=False)

h = produk.harga_katalog
pola_harga = pd.Series(np.select(
    [h.str.match(r"^Rp\d"), h.str.match(r"^Rp \d"),
     h.str.match(r"^\d{1,3}(\.\d{3})+,\d{2}$"), h.str.match(r"^\d+$")],
    ["Rp tanpa spasi (Rp45.000)", "Rp dengan spasi (Rp 45.000)",
     "titik ribuan + koma desimal (45.000,00)", "angka polos (45000)"],
    "lainnya"), index=produk.index)

b = produk.berat
pola_berat = pd.Series(np.select(
    [b.str.match(r"^\d+ g$"), b.str.match(r"^\d+gr$"),
     b.str.match(r"^\d+(,\d+)? kg$"), b.str.match(r"^\d+(\.\d+)?kg$")],
    ["gram, spasi, 'g' (250 g)", "gram, tanpa spasi, 'gr' (250gr)",
     "kg, koma desimal, spasi (0,25 kg)", "kg, titik desimal, tanpa spasi (0.25kg)"],
    "lainnya"), index=produk.index)

rating_toko_nol = pd.to_numeric(produk.rating_toko.str.replace(",", "."), errors="coerce").eq(0)  # ditambahkan: tidak ada di notebook asli

print("Pola harga_katalog:\n", pola_harga.value_counts().to_string(), "\n")
print("Pola berat:\n", pola_berat.value_counts().to_string(), "\n")
print("Satuan berat:", produk.berat.str.extract(r"(kg|gr|g)\s*$")[0].value_counts().to_dict())
print("kategori unik:", produk.kategori.nunique(), "| perlu_pendingin:",
      produk.perlu_pendingin.value_counts().to_dict(),
      "| rating_toko 0:", int(rating_toko_nol.sum()))
```

**Jawaban Latihan 1.1**

`harga_katalog` — **4 pola**, tanpa pola `lainnya`: `Rp` tanpa spasi 357, angka polos 252, titik ribuan + koma desimal 124, `Rp` dengan spasi 117.

`berat` — **4 pola** yang harus ditangani sebelum dapat dijumlahkan:

| Pola | Baris | Masalah yang harus diselesaikan |
|---|---:|---|
| `250 g` | 368 | spasi |
| `0,25 kg` | 163 | koma desimal **dan** satuan kg |
| `0.25kg` | 161 | titik desimal **dan** satuan kg |
| `250gr` | 158 | satuan ditulis `gr` |

Jawaban bernilai penuh menyebut **tiga dimensi** yang harus diseragamkan: satuan (g/gr/kg → gram), pemisah desimal (koma/titik), dan spasi — bukan sekadar "ada 4 pola". Jawaban kuat juga mencatat jebakan: `0,25 kg` dan `0.25kg` bernilai sama tetapi `pd.to_numeric` gagal pada yang pertama, dan titik pada `45.000` (harga) adalah pemisah ribuan sedangkan titik pada `0.25kg` adalah desimal — satu aturan ganti titik tidak berlaku untuk kedua kolom.

Temuan tambahan: `kategori` 23 penulisan untuk 7 kategori; `perlu_pendingin` 6 kode (`Ya/Tidak/Y/T/1/0`) untuk dua nilai; `rating_toko` 0,0 pada 61 toko.

*Tidak boleh ada konversi pada latihan ini* — itu pekerjaan Modul 4. Mahasiswa yang langsung mengonversi tanpa menghitung pola dahulu kehilangan buktinya.

## Latihan 1.2 — Pencilan atau anomali?

**Dikerjakan sendiri.** Ambil seluruh baris dengan `jumlah` di atas batas atas aturan IQR, gabungkan
dengan `produk.csv`, dan periksa kategori serta toko penjualnya. Tentukan dengan bukti apakah
baris-baris itu pencilan yang sah, anomali, atau keduanya. Bandingkan pula batas dan jumlah baris
yang ditandai aturan IQR dan aturan $3\sigma$, di sisi atas maupun sisi bawah.

```python
x = num.jumlah
q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
bawah_iqr, atas_iqr = q1 - 1.5 * iqr, q3 + 1.5 * iqr
mu, sd = x.mean(), x.std()
bawah_3s, atas_3s = mu - 3 * sd, mu + 3 * sd

ringkas_batas = pd.DataFrame({
    "batas_bawah": [bawah_iqr, bawah_3s], "batas_atas": [atas_iqr, atas_3s],
    "ditandai_bawah": [int((x < bawah_iqr).sum()), int((x < bawah_3s).sum())],
    "ditandai_atas": [int((x > atas_iqr).sum()), int((x > atas_3s).sum())],
}, index=["IQR 1,5", "3 sigma"]).round(2)
print(ringkas_batas, "\n")

atas = t[x > atas_iqr].merge(produk[["kode_produk", "kategori", "id_toko"]],
                             on="kode_produk", how="left")
print("Kategori baris di atas batas IQR:", atas.kategori.value_counts().to_dict())
print("Toko unik:", atas.id_toko.nunique(), "| produk unik:", atas.kode_produk.nunique())
print("Rentang jumlah:", int(pd.to_numeric(atas.jumlah).min()), "-", int(pd.to_numeric(atas.jumlah).max()))
print("Status:", atas.status.str.lower().value_counts().to_dict())
print("Nilai jumlah di antara 6 dan 49:", int(x.between(6, 49).sum()))

# Mengapa sd jauh lebih besar dari IQR: pengaruh 84 baris grosir terhadap simpangan baku
tanpa = x[(x >= 1) & (x <= atas_iqr)]
print(f"\nsd seluruh data  : {sd:.2f}   | IQR: {iqr:.1f}")
print(f"sd tanpa grosir & negatif : {tanpa.std():.2f} -> batas 3 sigma menjadi {tanpa.mean() + 3 * tanpa.std():.2f}")
```

**Jawaban acuan Latihan 1.2**

| Aturan | Batas bawah | Batas atas | Ditandai bawah | Ditandai atas |
|---|---:|---:|---:|---:|
| IQR 1,5 | −3,5 | **8,5** | 13 (−4, −5) | **84** |
| 3σ | −21,9 | **27,6** | 0 | **84** |

**Pencilan atau anomali?** 84 baris di atas batas IQR bernilai **50–198 unit**, **seluruhnya Kopi dan Rempah** (termasuk varian `Kopi `/`KOPI`), tersebar pada **63 toko dan 75 produk**, dengan status wajar (65 selesai, 8 diproses, 8 dibatalkan, 3 dikembalikan). Pola ini konsisten dengan pembelian grosir yang sah: secara numerik **pencilan**, tetapi **bukan anomali**. Mengapus atau memotongnya justru menghapus segmen pembeli grosir.

**Mengapa batas atas sama-sama menandai 84?** Tidak ada satu pun nilai di antara 6 dan 49 — terdapat celah lebar antara pembelian eceran (≤5) dan grosir (≥50). Batas 8,5 maupun 27,6 jatuh di dalam celah itu, sehingga keduanya menandai himpunan yang sama.

**Mengapa berbeda di sisi bawah?** IQR menandai 13 baris −4 dan −5; 3σ tidak menandai satu pun nilai negatif karena batas bawahnya −21,9. Padahal nilai negatif adalah **anomali sungguhan** (A-05), sedangkan grosir adalah pencilan sah — kebalikan dari yang disiratkan oleh kata "pencilan".

**Simpangan baku vs IQR.** sd = 8,25 sementara IQR = 3; tanpa 84 baris grosir dan 70 baris negatif sd turun menjadi **1,41** sehingga batas 3σ menjadi **6,60**. Pencilan **menggelembungkan simpangan baku yang dipakai untuk mendeteksinya sendiri** (efek *masking*): nilai janggal yang lebih kecil — misalnya jumlah 20 atau −4 — tidak akan pernah melewati batas 27,6. Inilah alasan Modul 3 memakai ukuran yang robust (median, MAD, IQR).

## Tugas Individu

Dikerjakan di luar sesi, mengikuti bagian *Tugas Individu* pada naskah modul.

1. **`profil-data.md`** untuk `transaksi.csv` dan `produk.csv`: jumlah baris dan kolom, tabel profil,
   statistik deskriptif beserta interpretasi rasio, frekuensi nilai kategorikal dan jumlah variannya,
   hasil aturan bisnis, dan keempat grafik dengan interpretasinya.
2. **Register anomali** dilengkapi menjadi sekurang-kurangnya **dua belas** temuan: tiap dimensi
   kualitas terwakili, dan sekurang-kurangnya dua temuan berasal dari `produk.csv` atau dari hubungan
   `transaksi.csv` dengan `produk.csv`.
3. **`jawaban-analisis.md`** menjawab empat Pertanyaan Analisis pada naskah, dengan angka dari sel kode.

```python
if "produk" not in globals():
    produk = pd.read_csv(RAW / "produk.csv", dtype=str, keep_default_na=False)

def temuan_df(df, id_, sumber, jenis, dimensi, deskripsi, cara, mask, contoh_kolom,
              sebab, dampak, prioritas, modul):
    """Seperti temuan(), tetapi mask dan contoh diambil dari df yang ditentukan."""
    return {"id_anomali": id_, "sumber_kolom": sumber, "jenis": jenis,
            "dimensi_kualitas": dimensi, "deskripsi": deskripsi, "cara_deteksi": cara,
            "jumlah_baris": int(mask.sum()), "persen": round(100 * mask.mean(), 2),
            "contoh": df.loc[mask, contoh_kolom].iloc[0] if mask.any() else "",
            "dugaan_penyebab": sebab, "dampak": dampak,
            "prioritas": prioritas, "modul_penanganan": modul}

# A-11: kode_produk di transaksi yang tidak ada di katalog (integritas referensial)
yatim = ~t.kode_produk.isin(produk.kode_produk)

# A-12: berat di produk.csv yang tidak langsung berupa angka (satuan, koma desimal, dsb.)
berat_isi = produk.berat.str.strip().ne("")
berat_bukan_angka = berat_isi & pd.to_numeric(produk.berat, errors="coerce").isna()

baru = pd.DataFrame([
    temuan_df(t, "A-11", "transaksi.kode_produk -> produk.kode_produk", "inkonsistensi", "konsistensi",
              "kode_produk pada transaksi tidak ditemukan di katalog produk",
              "~transaksi.kode_produk.isin(produk.kode_produk)",
              yatim, "id_pesanan",
              "kode produk salah ketik atau produk sudah dihapus dari katalog (belum diuji)",
              "setelah merge kategori/toko kosong; pendapatan per kategori terlalu rendah",
              "tinggi", 5),
    temuan_df(produk, "A-12", "produk.berat", "inkonsistensi", "konsistensi",
              "berat ditulis dengan pola campuran (satuan, spasi, pemisah desimal), tidak dapat dijumlahkan",
              "to_numeric(coerce) gagal pada nilai yang tidak kosong; pola dikelompokkan dengan str.extract",
              berat_bukan_angka, "berat",
              "katalog diisi dari beberapa sumber dengan format berbeda",
              "total berat pesanan dan estimasi ongkir tidak dapat dihitung",
              "sedang", 4),
])

register = register[~register.id_anomali.isin(baru.id_anomali)]
register = pd.concat([register, baru], ignore_index=True)
register.to_csv(OUT / "register-anomali.csv", index=False)

print("Jumlah temuan:", len(register), "| dimensi:", sorted(register.dimensi_kualitas.unique()))
print("Temuan dari produk/relasi:", register.sumber_kolom.str.contains("produk").sum())
print("Contoh pola berat:", produk.loc[berat_bukan_angka, "berat"].drop_duplicates().head(8).tolist())
register[["id_anomali", "sumber_kolom", "jenis", "dimensi_kualitas", "jumlah_baris", "persen", "prioritas"]].tail(4)
```
