# Modul 6 — Operasi Agregasi dan Transformasi Struktural

**Praktikum Data Wrangling (SD25-20007) · Program Studi Sains Data ITERA**

## Daftar Isi

- [Bagian A — Butir dan kunci: dari baris pesanan ke pesanan](#bagian-a--butir-dan-kunci-dari-baris-pesanan-ke-pesanan)
  - [A.1 Menyiapkan notebook](#a1-menyiapkan-notebook)
  - [A.2 Satu baris mewakili apa?](#a2-satu-baris-mewakili-apa)
  - [A.3 Ongkir: butir siapa?](#a3-ongkir-butir-siapa)
  - [A.4 Tabel pesanan](#a4-tabel-pesanan)
  - [Pembahasan A](#pembahasan-a)
- [Bagian B — Mengelompokkan dan merangkum: pembilang, penyebut, dan bobot](#bagian-b--mengelompokkan-dan-merangkum-pembilang-penyebut-dan-bobot)
  - [B.1 Omzet dan status pesanan](#b1-omzet-dan-status-pesanan)
  - [B.2 Rata-rata nilai pesanan: penyebut yang mana?](#b2-rata-rata-nilai-pesanan-penyebut-yang-mana)
  - [B.3 agg meringkas, transform menyiarkan](#b3-agg-meringkas-transform-menyiarkan)
  - [B.4 Rata-rata tertimbang](#b4-rata-rata-tertimbang)
  - [Pembahasan B](#pembahasan-b)
- [Bagian C — Mengubah bentuk: lebar, panjang, dan tabel yang lengkap](#bagian-c--mengubah-bentuk-lebar-panjang-dan-tabel-yang-lengkap)
  - [C.1 pivot_table: provinsi × bulan](#c1-pivot_table-provinsi--bulan)
  - [C.2 melt: kembali ke bentuk panjang](#c2-melt-kembali-ke-bentuk-panjang)
  - [C.3 Sel yang kosong dan tabel yang lengkap](#c3-sel-yang-kosong-dan-tabel-yang-lengkap)
  - [C.4 crosstab, kolom bertingkat, dan grafik dari dua bentuk](#c4-crosstab-kolom-bertingkat-dan-grafik-dari-dua-bentuk)
  - [Pembahasan C](#pembahasan-c)
- [Bagian D — Deret waktu: periode, rata-rata bergulir, dan tren](#bagian-d--deret-waktu-periode-rata-rata-bergulir-dan-tren)
  - [D.1 resample: harian, mingguan, bulanan](#d1-resample-harian-mingguan-bulanan)
  - [D.2 Rata-rata bergulir 7 hari](#d2-rata-rata-bergulir-7-hari)
  - [D.3 Tren linear dan batas ekstrapolasi](#d3-tren-linear-dan-batas-ekstrapolasi)
  - [D.4 Log keputusan](#d4-log-keputusan)
  - [Pembahasan D](#pembahasan-d)
- [Latihan 6.1 — Kohort pelanggan dan retensi](#latihan-61--kohort-pelanggan-dan-retensi)
- [Latihan 6.2 — Bolak-balik melt dan pivot](#latihan-62--bolak-balik-melt-dan-pivot)
- [Tugas Individu](#tugas-individu)

---

Workbench menyimpan notebook ini di laptop sebagai **`dw-module-06/06_agregasi.ipynb`**; seluruh
keluaran modul ditulis ke folder `dw-module-06/` itu. Modul ini membaca keluaran acuan Modul 4
yang disediakan di **`data/acuan/`**: `transaksi_m04.parquet`, `produk_m04.parquet`, dan
`pelanggan_m04.parquet` (bukan keluaran Modul 4 Anda sendiri, sehingga kesalahan di Modul 4 tidak
terbawa ke sini). Unduh `data-acuan-modul-06.zip` di halaman modul dan ekstrak di folder `data-wrangling/`; isinya masuk ke `data/acuan/`. Dataset mentah disiapkan lewat panel *Dataset di laptop* halaman modul
(Local Runner menyala). Buku ajar: Bab 7 (7.1–7.5).

| Bagian | Isi notebook ini | Dinilai? |
|---|---|---|
| A–D Prosedur terbimbing | **kode lengkap dan pembahasan** | dijalankan dan lulus checkpoint |
| Latihan 6.1–6.2 | kerangka `TODO` | **ya** — *Latihan Mandiri di Lab* (20% nilai modul) |
| Tugas Individu | kerangka `TODO` | **ya** — *Tugas Individu* (80% nilai modul) |

Bagian A–D bukan untuk disalin tanpa dibaca. Latihan dan tugas memakai **cara berpikir yang
sama** pada butir lain (pelanggan, kohort, kanal), dan pertanyaan analisis menanyakan alasan di
balik setiap langkah A–D.

**Aturan main**
1. `data/raw/` dan `data/acuan/` bersifat *read-only* — jangan menulis ke sana.
2. Setiap tabel ringkasan menyebut butirnya dan direkonsiliasi dengan tabel asal lewat `assert`.
3. Tidak ada baris yang hilang diam-diam: pesanan tanpa waktu, produk tanpa kategori, dan pembeli tamu tetap dihitung atau dikeluarkan dengan alasan tertulis.
4. Rasio dihitung dari jumlah pembilang dibagi jumlah penyebut, bukan dari rata-rata atas rata-rata.
5. Setiap keputusan dicatat pada `log-keputusan.csv` di akar workspace.
6. Sebelum mengumpulkan: *Kernel → Restart Kernel and Run All Cells*, lalu jalankan Checkpoint.

## Bagian A — Butir dan kunci: dari baris pesanan ke pesanan

### A.1 Menyiapkan notebook

```python
import shutil
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Kernel DSWorkbench menjalankan sel di luar thread utama, sehingga backend GUI
# (mis. "macosx") gagal membuat figure. Di luar Jupyter/ipykernel dipakai Agg;
# figure yang terbuka tetap ditampilkan kernel sebagai gambar di bawah sel.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=r"FigureCanvas\w* is non-interactive")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "data" / "raw").is_dir()), None)
if ROOT is None:   # dataset mentah belum disiapkan di laptop ini
    raise FileNotFoundError(
        "Folder data/raw/ (dataset mentah) belum ada di folder data-wrangling/. Di aplikasi "
        "DSWorkbench, nyalakan Local Runner lalu tekan Siapkan berkas modul pada modul ini; "
        "dataset disiapkan ke data/raw/. Setelah itu jalankan ulang sel ini.")
M04 = ROOT / "data" / "acuan"   # keluaran acuan Modul 4 (disediakan)
MODUL = ROOT / "dw-module-06"      # folder tempat Workbench menyimpan notebook ini
LOG = ROOT / "log-keputusan.csv"
OUT = MODUL / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
pd.set_option("display.width", 150)

MASUKAN = ["transaksi_m04.parquet", "produk_m04.parquet", "pelanggan_m04.parquet"]
kurang = [f for f in MASUKAN if not (M04 / f).exists()]
if kurang:
    raise FileNotFoundError(f"Belum ada di {M04}: {', '.join(kurang)}. "
                            "Unduh data-acuan-modul-06.zip di halaman modul dan ekstrak di folder data-wrangling/.")
t4 = pd.read_parquet(M04 / "transaksi_m04.parquet")
produk = pd.read_parquet(M04 / "produk_m04.parquet")
pelanggan = pd.read_parquet(M04 / "pelanggan_m04.parquet")

KUNCI = ["id_pesanan", "baris_ke"]                   # kunci tabel transaksi (kontrak Modul 4)
assert not t4.duplicated(KUNCI).any(), "kunci (id_pesanan, baris_ke) tidak unik; periksa ulang Modul 4"
assert produk.kode_produk.is_unique and pelanggan.id_pelanggan.is_unique
print("Akar repositori :", ROOT.name)
print("transaksi_m04   :", t4.shape, "| produk_m04:", produk.shape, "| pelanggan_m04:", pelanggan.shape)
```

```python
def rp(x: float) -> str:
    """Rupiah berformat Indonesia untuk teks bukti: 1234567 -> 'Rp1.234.567'."""
    return f"Rp{x:,.0f}".replace(",", ".")


def angka(x: float, d: int = 1) -> str:
    """Angka berformat Indonesia untuk teks bukti: 90.66 -> '90,7'."""
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def juta(x: float, d: int = 1) -> str:
    """Rupiah dalam juta untuk teks bukti: 8023194575 -> '8.023,2 juta'."""
    return angka(x / 1e6, d) + " juta"


B = {}          # angka-angka temuan; dipakai lagi pada kolom bukti log keputusan
```

### A.2 Satu baris mewakili apa?

```python
KOLOM_PERIKSA = ["kanal", "id_pelanggan", "id_entitas", "waktu_wib", "kota_tujuan", "provinsi_tujuan",
                 "kurir", "metode_bayar", "status", "kode_produk", "jumlah", "ongkir", "total_bayar",
                 "lama_kirim_hari", "rating_ulasan"]
per_pesanan = t4.groupby("id_pesanan", sort=False)
print("baris:", len(t4), "| pesanan:", per_pesanan.ngroups)
print(per_pesanan.size().value_counts().sort_index().rename_axis("baris per pesanan").rename("pesanan").to_frame().T)

# Banyak pesanan yang nilai kolomnya TIDAK sama di semua barisnya (nilai kosong dihitung sebagai nilai).
variasi = pd.Series({k: int(per_pesanan[k].nunique(dropna=False).gt(1).sum()) for k in KOLOM_PERIKSA},
                    name="pesanan_dengan_nilai_berbeda")
variasi.to_frame()
```

```python
B["n_baris"], B["n_pesanan"] = len(t4), per_pesanan.ngroups
B["baris_per_pesanan"] = per_pesanan.size().value_counts().sort_index().to_dict()
B["atribut_pesanan"] = [k for k in KOLOM_PERIKSA if variasi[k] == 0]
B["atribut_baris"] = {k: int(variasi[k]) for k in KOLOM_PERIKSA if variasi[k] > 0}

kosong = t4.waktu_wib.isna().groupby(t4.id_pesanan).agg(["sum", "size"])
B["waktu_nat_baris"] = int(t4.waktu_wib.isna().sum())
B["pesanan_nat_semua"] = int((kosong["sum"] == kosong["size"]).sum())
B["pesanan_nat_sebagian"] = int(((kosong["sum"] > 0) & (kosong["sum"] < kosong["size"])).sum())
B["waktu_beda_selain_nat"] = int(per_pesanan.waktu_wib.nunique().gt(1).sum())     # nunique() mengabaikan NaT
pintas = t4.drop_duplicates("id_pesanan").set_index("id_pesanan").waktu_wib
waktu_min = per_pesanan.waktu_wib.min()
B["pintas_waktu_kosong"] = int(pintas.isna().sum())
B["pintas_kehilangan_waktu"] = int((pintas.isna() & waktu_min.notna()).sum())

# id_entitas pada transaksi konsisten dengan tabel pelanggan (many-to-one, tanpa menambah baris)
cek = t4[["id_pelanggan", "id_entitas"]].merge(pelanggan[["id_pelanggan", "id_entitas"]], on="id_pelanggan",
                                               how="left", validate="many_to_one", suffixes=("", "_pel"))
assert len(cek) == len(t4) and cek.id_entitas.fillna("-").eq(cek.id_entitas_pel.fillna("-")).all()
B["baris_tamu"] = int(t4.id_entitas.isna().sum())
B["pesanan_tamu"] = int(t4[t4.id_entitas.isna()].id_pesanan.nunique())

print("atribut pesanan:", ", ".join(B["atribut_pesanan"]))
print("atribut baris  :", B["atribut_baris"])
print(f"waktu_wib kosong {B['waktu_nat_baris']} baris: {B['pesanan_nat_semua']} pesanan kosong di semua baris, "
      f"{B['pesanan_nat_sebagian']} pesanan kosong di sebagian baris; berbeda selain karena kosong: {B['waktu_beda_selain_nat']}")
print(f"drop_duplicates('id_pesanan'): {B['pintas_waktu_kosong']} pesanan tanpa waktu, "
      f"{B['pintas_kehilangan_waktu']} di antaranya sebenarnya punya waktu di baris lain")
print(f"pembeli tamu: {B['baris_tamu']} baris, {B['pesanan_tamu']} pesanan")
```

### A.3 Ongkir: butir siapa?

```python
# Kategori produk ditempelkan ke baris pesanan. validate= membuat pandas berhenti bila kunci
# di sisi kanan ternyata tidak unik (join yang menggandakan baris).
b = t4.merge(produk[["kode_produk", "kategori"]], on="kode_produk", how="left", validate="many_to_one")
assert len(b) == len(t4), "join mengubah jumlah baris"

# Identitas kamus data: total_bayar = jumlah x harga_satuan x (1 - diskon/100) + ongkir
b["nilai_kotor"] = b.jumlah.astype("float64") * b.harga_satuan               # sebelum diskon
selisih = b.total_bayar - (b.nilai_kotor * (1 - b.diskon_persen / 100) + b.ongkir)
print("identitas total_bayar cocok (toleransi Rp1):", int(selisih.abs().le(1).sum()), "dari", len(b), "baris")

multi = b.groupby("id_pesanan").baris_ke.transform("size").gt(1)
b.loc[multi, ["id_pesanan", "baris_ke", "kode_produk", "jumlah", "harga_satuan", "diskon_persen",
              "ongkir", "total_bayar"]].head(7)
```

```python
B["identitas_cocok"] = int(selisih.abs().le(1).sum())
B["identitas_tak_cocok"] = int(selisih.abs().gt(1).sum())
B["identitas_tak_dapat"] = int(selisih.isna().sum())
B["identitas_tak_cocok_metode"] = b.ongkir_metode[selisih.abs().gt(1)].value_counts().to_dict()
ongkir_sama = b[multi].groupby("id_pesanan").ongkir.nunique().eq(1)
B["multi"], B["multi_ongkir_sama"] = int(len(ongkir_sama)), int(ongkir_sama.sum())

g = b.groupby("id_pesanan", sort=False)
acuan_total = b.total_bayar.sum()
nilai_barang_semua = (b.total_bayar - b.ongkir).sum()
kandidat = pd.DataFrame({"total_juta": {
    "a. jumlah total_bayar": acuan_total,
    "b. jumlah total_bayar + jumlah ongkir": acuan_total + b.ongkir.sum(),
    "c. nilai barang + ongkir baris pertama": nilai_barang_semua + g.ongkir.first().sum(),
    "d. nilai barang + ongkir terbesar": nilai_barang_semua + g.ongkir.max().sum(),
    "e. total_bayar baris pertama saja": b.drop_duplicates("id_pesanan").total_bayar.sum()}}) / 1e6
kandidat["selisih_juta"] = kandidat.total_juta - acuan_total / 1e6
kandidat["selisih_persen"] = 100 * kandidat.selisih_juta / (acuan_total / 1e6)
B["total_semua"], B["ongkir_semua"] = float(acuan_total), float(b.ongkir.sum())
B["kandidat"] = kandidat.round(2)

# join yang menggandakan baris: id_toko -> provinsi_toko bukan many-to-one
toko = produk[["id_toko", "provinsi_toko"]].drop_duplicates()
gemuk = (b.merge(produk[["kode_produk", "id_toko"]], on="kode_produk", how="left")
          .merge(toko, on="id_toko", how="left"))
B["toko"], B["toko_multi_provinsi"] = int(produk.id_toko.nunique()), int(toko.id_toko.duplicated(keep=False).groupby(toko.id_toko).any().sum())
B["fanout_baris"], B["fanout_total"] = len(gemuk), float(gemuk.total_bayar.sum())
try:
    b.merge(produk[["kode_produk", "id_toko"]], on="kode_produk").merge(toko, on="id_toko", validate="many_to_one")
except pd.errors.MergeError as e:
    B["fanout_galat"] = str(e)

print(f"identitas cocok {B['identitas_cocok']}, tidak cocok {B['identitas_tak_cocok']} {B['identitas_tak_cocok_metode']}, "
      f"tidak dapat dihitung {B['identitas_tak_dapat']}")
print(f"pesanan multi-baris {B['multi']}; ongkir sama di semua baris hanya pada {B['multi_ongkir_sama']}")
print(kandidat.round(2).to_string())
print(f"join lewat id_toko: {B['fanout_baris']} baris (dari {len(b)}), total {juta(B['fanout_total'])}; "
      f"{B['toko_multi_provinsi']} dari {B['toko']} toko tercatat di lebih dari satu provinsi")
print("validate='many_to_one':", B.get("fanout_galat"))
```

### A.4 Tabel pesanan

```python
KOLOM_PESANAN = ["id_pesanan", "kanal", "id_pelanggan", "id_entitas", "pembeli_tamu", "waktu_wib", "bulan",
                 "kota_tujuan", "provinsi_tujuan", "kurir", "metode_bayar", "status",
                 "n_baris", "n_unit", "n_kategori", "nilai_barang", "ongkir", "total_bayar",
                 "ada_grosir", "ada_produk_tak_dikenal"]

b["nilai_barang"] = b.total_bayar - b.ongkir              # nilai barang setelah diskon, per baris
b["tak_dikenal"] = ~b.produk_dikenal

pesanan = (b.groupby("id_pesanan", sort=False)            # sort=False: urutan kemunculan pertama
             .agg(kanal=("kanal", "first"),
                  id_pelanggan=("id_pelanggan", "first"),
                  id_entitas=("id_entitas", "first"),
                  pembeli_tamu=("pembeli_tamu", "first"),
                  waktu_wib=("waktu_wib", "min"),              # A.2: paling awal yang sah; NaT bila semua baris NaT
                  kota_tujuan=("kota_tujuan", "first"),
                  provinsi_tujuan=("provinsi_tujuan", "first"),
                  kurir=("kurir", "first"),
                  metode_bayar=("metode_bayar", "first"),
                  status=("status", "first"),
                  n_baris=("baris_ke", "size"),
                  n_unit=("jumlah", "sum"),
                  n_kategori=("kategori", lambda s: s.nunique(dropna=False)),
                  nilai_barang=("nilai_barang", "sum"),
                  ongkir=("ongkir", "sum"),                    # A.3: ongkir berbutir baris, dijumlah
                  total_bayar=("total_bayar", "sum"),          # sudah memuat ongkir; tidak ditambah lagi
                  ada_grosir=("pembelian_grosir", "any"),
                  ada_produk_tak_dikenal=("tak_dikenal", "any"))
             .reset_index())
# n_unit jujur: NA bila ada baris pesanan yang jumlah-nya kosong (jumlah parsial bukan jumlah pesanan)
jumlah_kosong = b.jumlah.isna().groupby(b.id_pesanan).any()
pesanan["n_unit"] = pesanan.n_unit.astype("Int64").mask(pesanan.id_pesanan.map(jumlah_kosong).to_numpy())
pesanan["bulan"] = pesanan.waktu_wib.dt.strftime("%Y-%m")       # NaN bila pesanan tanpa waktu
pesanan = pesanan[KOLOM_PESANAN]

# Uji butir dan rekonsiliasi: syarat protokol dalam bentuk kode.
assert pesanan.id_pesanan.is_unique and len(pesanan) == t4.id_pesanan.nunique()
assert pesanan.n_baris.sum() == len(t4)
assert np.isclose(pesanan.total_bayar.sum(), t4.total_bayar.sum())
assert np.isclose(pesanan.ongkir.sum(), t4.ongkir.sum())
assert np.allclose(pesanan.nilai_barang + pesanan.ongkir, pesanan.total_bayar)
pesanan.to_parquet(OUT / "pesanan_m06.parquet", index=False)
print(pesanan.shape, "->", (OUT / "pesanan_m06.parquet").name)

# atribut pesanan disiarkan kembali ke baris (dipakai Bagian B-D)
b["waktu_pesanan"] = b.id_pesanan.map(pesanan.set_index("id_pesanan").waktu_wib)
b["bulan"] = b.waktu_pesanan.dt.strftime("%Y-%m")
B["pesanan_tanpa_waktu"] = int(pesanan.waktu_wib.isna().sum())
B["n_unit_na"] = int(pesanan.n_unit.isna().sum())
B["multi_kategori"] = int(pesanan.n_kategori.gt(1).sum())
B["pesanan_grosir"] = int(pesanan.ada_grosir.sum())
B["pesanan_tak_dikenal"] = int(pesanan.ada_produk_tak_dikenal.sum())
B["rata_baris"], B["rata_pesanan"] = float(b.total_bayar.mean()), float(pesanan.total_bayar.mean())
print(f"tanpa waktu {B['pesanan_tanpa_waktu']} | n_unit NA {B['n_unit_na']} | multi-kategori {B['multi_kategori']} | "
      f"memuat grosir {B['pesanan_grosir']} | memuat produk tak dikenal {B['pesanan_tak_dikenal']}")
pesanan.head(3)
```

```python
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
tepi = np.linspace(4, 8.2, 60)
ax[0].hist(np.log10(b.total_bayar), bins=tepi, alpha=.6, label=f"per baris (rata-rata {rp(B['rata_baris'])})")
ax[0].hist(np.log10(pesanan.total_bayar), bins=tepi, alpha=.6, label=f"per pesanan (rata-rata {rp(B['rata_pesanan'])})")
for x_, w_ in [(B["rata_baris"], "C0"), (B["rata_pesanan"], "C1")]:
    ax[0].axvline(np.log10(x_), color=w_, ls="--", lw=1)
ax[0].set_xlabel("log10 total_bayar (Rp)"); ax[0].set_ylabel("banyak"); ax[0].legend(fontsize=8)
ax[0].set_title("Butir menentukan rata-rata")
warna = ["C2"] + ["C3"] * (len(kandidat) - 1)
ax[1].barh(list(kandidat.index)[::-1], kandidat.selisih_persen[::-1], color=warna[::-1])
for i, v_ in enumerate(kandidat.selisih_persen[::-1]):
    ax[1].text(v_ + (.6 if v_ >= 0 else -.6), i, f"{angka(v_)}%", va="center", ha="left" if v_ >= 0 else "right", fontsize=8)
ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlim(-44, 12); ax[1].tick_params(axis="y", labelsize=8)
ax[1].set_xlabel("selisih terhadap jumlah total_bayar (%)"); ax[1].set_title("Kandidat total seluruh pesanan")
fig.tight_layout(); fig.savefig(OUT / "01_butir_pesanan.png", dpi=110); plt.show()
```

### Pembahasan A

| Pertanyaan | Jawaban dari data |
|---|---|
| Butir `transaksi_m04` | **baris pesanan**: 24.000 baris = 15.744 pesanan (9.411 satu baris, 4.410 dua baris, 1.923 tiga baris) |
| Atribut pesanan (sama di semua baris) | `kanal`, `id_pelanggan`, `id_entitas`, `kota_tujuan`, `provinsi_tujuan`, `kurir`, `metode_bayar`, `status` |
| Atribut baris | `kode_produk`, `jumlah`, **`ongkir`** (berbeda pada 3.357 pesanan), `total_bayar`, `rating_ulasan` (2.434), `lama_kirim_hari` (81), `waktu_wib` (10) |
| Pembeli tamu | 411 baris = 268 pesanan tanpa `id_entitas` |

- **Waktu pesanan.** `waktu_wib` berbeda antarbaris pada 10 pesanan, dan **semuanya** karena sebagian
  barisnya `NaT` (waktu di luar masa operasi, Modul 4); selain itu tidak ada pesanan yang barisnya
  berbeda waktu. Aturan `min()` memberi waktu sah paling awal: 10 pesanan itu tertolong dan hanya
  **8 pesanan** (seluruh barisnya `NaT`) yang tetap tanpa waktu. Jalan pintas
  `drop_duplicates("id_pesanan")` mengambil baris pertama apa adanya: 11 pesanan tanpa waktu, 3 di
  antaranya sebenarnya punya waktu di baris lain.
- **Ongkir berbutir baris, bukan pesanan.** Identitas `total_bayar = jumlah × harga × (1 − diskon) +
  ongkir` cocok pada 23.977 dari 24.000 baris (22 baris berongkir isian median Modul 2 dan 1 baris
  ber-`jumlah` kosong tidak dapat diperiksa). Jadi `total_bayar` setiap baris **sudah memuat** ongkir
  baris itu. Bila ongkir adalah atribut pesanan yang diulang, ongkir akan sama di semua baris; faktanya
  hanya 2.976 dari 6.333 pesanan multi-baris yang ongkirnya sama.

| Kandidat "total seluruh pesanan" | Juta rupiah | Selisih |
|---|---:|---:|
| a. jumlah `total_bayar` | **9.712,10** | 0 |
| b. jumlah `total_bayar` + jumlah `ongkir` | 10.218,96 | **+5,22%** (ongkir Rp506,9 juta terhitung dua kali) |
| c. nilai barang + ongkir baris pertama | 9.536,05 | −1,81% (ongkir baris ke-2 dan ke-3 hilang) |
| d. nilai barang + ongkir terbesar | 9.582,38 | −1,34% |
| e. `total_bayar` baris pertama saja (`drop_duplicates`) | 6.310,31 | **−35,03%** |

- Hanya (a) yang direkonsiliasi. Kesalahan (b) dan (c) sama-sama lahir dari **menebak** butir ongkir
  tanpa memeriksanya; arahnya berlawanan, dan keduanya tidak menimbulkan galat.
- **Join yang menggandakan baris.** `kode_produk → kategori` adalah many-to-one (850 kode unik), jadi
  jumlah baris tetap 24.000. `id_toko → provinsi_toko` **bukan**: 166 dari 177 toko tercatat di lebih
  dari satu provinsi (atribut baris produk, catatan Modul 4). Join lewat `id_toko` menghasilkan
  **105.331 baris** dan "total" Rp42.356,8 juta, empat kali lipat, tanpa galat. `validate="many_to_one"`
  menghentikannya dengan `MergeError`.
- **Tabel pesanan** (`pesanan_m06.parquet`, 15.744 × 20): setiap kolom memakai fungsi agregasi yang
  dipilih dari temuan di atas, bukan dari kebiasaan: `first` untuk atribut pesanan, `min` untuk waktu,
  `sum` untuk ongkir dan total, `any` untuk bendera. 5.609 pesanan memuat lebih dari satu kategori;
  83 memuat pembelian grosir; 76 memuat produk yang tidak dikenal; 1 pesanan ber-`n_unit` kosong
  karena satu barisnya tidak punya `jumlah`. Empat `assert` membuktikan tidak ada baris dan rupiah
  yang hilang.
- Rata-rata `total_bayar` per **baris** Rp404.671; per **pesanan** Rp616.877. Butir menentukan
  rata-rata (grafik 01).

## Bagian B — Mengelompokkan dan merangkum: pembilang, penyebut, dan bobot

### B.1 Omzet dan status pesanan

```python
ringkas_status = (pesanan.groupby("status")
                         .agg(pesanan=("id_pesanan", "size"), total_bayar=("total_bayar", "sum"))
                         .sort_values("pesanan", ascending=False))
ringkas_status["porsi_pesanan"] = ringkas_status.pesanan / ringkas_status.pesanan.sum()
ringkas_status["porsi_total"] = ringkas_status.total_bayar / ringkas_status.total_bayar.sum()

# Definisi omzet modul ini (naskah, studi kasus): total_bayar pesanan berstatus "selesai"
# yang waktu pesanannya sah. Definisi ditulis sekali, lalu dipakai di semua tabel.
selesai = pesanan[pesanan.status.eq("selesai") & pesanan.waktu_wib.notna()].copy()
OMZET, N_SELESAI = float(selesai.total_bayar.sum()), len(selesai)
print("pesanan selesai berwaktu sah:", N_SELESAI, "| omzet:", juta(OMZET))
ringkas_status.round(3)
```

```python
B["omzet"], B["n_selesai"] = OMZET, N_SELESAI
B["total_semua_status"] = float(pesanan.total_bayar.sum())
B["inflasi_status_persen"] = 100 * (B["total_semua_status"] / OMZET - 1)
B["status_pesanan"] = ringkas_status.pesanan.to_dict()
tanpa_waktu = pesanan[pesanan.status.eq("selesai") & pesanan.waktu_wib.isna()]
B["selesai_tanpa_waktu"], B["selesai_tanpa_waktu_rp"] = len(tanpa_waktu), float(tanpa_waktu.total_bayar.sum())
B["omzet_definisi_baris"] = float(t4.total_bayar[t4.status.eq("selesai") & t4.waktu_wib.notna()].sum())
B["baris_terselamatkan"] = int((b.status.eq("selesai") & b.waktu_wib.isna() & b.waktu_pesanan.notna()).sum())
print(f"semua status {juta(B['total_semua_status'])} = {angka(B['inflasi_status_persen'])}% di atas omzet {juta(OMZET)}")
print(f"selesai tanpa waktu: {B['selesai_tanpa_waktu']} pesanan, {juta(B['selesai_tanpa_waktu_rp'], 2)}")
print(f"definisi dari baris (waktu per baris): {juta(B['omzet_definisi_baris'])}; selisih {juta(OMZET - B['omzet_definisi_baris'], 2)} "
      f"= {B['baris_terselamatkan']} baris ber-NaT pada pesanan yang baris lainnya berwaktu")
```

### B.2 Rata-rata nilai pesanan: penyebut yang mana?

```python
print("rata-rata total_bayar per baris transaksi:", rp(b.total_bayar.mean()))

aov_prov = (selesai.groupby("provinsi_tujuan")
                   .agg(pesanan=("id_pesanan", "size"),          # agregasi bernama: kolom_baru=(kolom, fungsi)
                        omzet=("total_bayar", "sum"),
                        median_pesanan=("total_bayar", "median")))
aov_prov["aov"] = aov_prov.omzet / aov_prov.pesanan              # rasio = jumlah pembilang / jumlah penyebut
aov_prov.sort_values("aov", ascending=False).round(0)
```

```python
bs = b[b.status.eq("selesai") & b.waktu_pesanan.notna()]       # baris milik pesanan selesai berwaktu sah
assert np.isclose(bs.total_bayar.sum(), OMZET)
AOV = OMZET / N_SELESAI
B["aov"], B["rata_baris_selesai"], B["median_pesanan"] = AOV, float(bs.total_bayar.mean()), float(selesai.total_bayar.median())
B["n_entitas_selesai"] = int(selesai.id_entitas.nunique())
B["omzet_per_pelanggan"] = float(selesai.total_bayar[selesai.id_entitas.notna()].sum() / B["n_entitas_selesai"])
B["rata_dari_rata"] = float(aov_prov.aov.mean())
B["rata_tertimbang"] = float(np.average(aov_prov.aov, weights=aov_prov.pesanan))
assert np.isclose(B["rata_tertimbang"], AOV)
B["aov_min"] = (aov_prov.aov.idxmin(), float(aov_prov.aov.min()))
B["aov_maks"] = (aov_prov.aov.idxmax(), float(aov_prov.aov.max()))
tanpa_grosir = selesai[~selesai.ada_grosir]
B["aov_tanpa_grosir"] = float(tanpa_grosir.total_bayar.mean())
B["grosir_selesai"] = int(selesai.ada_grosir.sum())
B["grosir_omzet"] = float(selesai.total_bayar[selesai.ada_grosir].sum())

aov_prov["pangsa_omzet"] = aov_prov.omzet / OMZET
aov_provinsi = aov_prov.rename_axis("provinsi").reset_index()[["provinsi", "pesanan", "omzet", "aov", "median_pesanan", "pangsa_omzet"]]
assert aov_provinsi.pesanan.sum() == N_SELESAI and np.isclose(aov_provinsi.omzet.sum(), OMZET)
aov_provinsi.to_csv(OUT / "aov_provinsi_m06.csv", index=False)
print(f"per baris {rp(B['rata_baris_selesai'])} | per pesanan (AOV) {rp(AOV)} | per pelanggan {rp(B['omzet_per_pelanggan'])} "
      f"({B['n_entitas_selesai']} entitas) | median pesanan {rp(B['median_pesanan'])}")
print(f"rata-rata dari 10 AOV provinsi {rp(B['rata_dari_rata'])} vs AOV {rp(AOV)}; tertimbang pesanan {rp(B['rata_tertimbang'])}")
print(f"AOV terendah {B['aov_min'][0]} {rp(B['aov_min'][1])}, tertinggi {B['aov_maks'][0]} {rp(B['aov_maks'][1])}")
print(f"pesanan memuat grosir {B['grosir_selesai']} ({juta(B['grosir_omzet'])} = {angka(100 * B['grosir_omzet'] / OMZET)}% omzet); "
      f"AOV tanpa grosir {rp(B['aov_tanpa_grosir'])}")
```

### B.3 `agg` meringkas, `transform` menyiarkan

```python
# agg: satu baris per kelompok. transform: hasil kelompok disiarkan kembali ke setiap baris asal.
per_pelanggan = (selesai.groupby("id_entitas")
                        .agg(pesanan=("id_pesanan", "size"), omzet=("total_bayar", "sum"),
                             pertama=("waktu_wib", "min")))
selesai["omzet_pelanggan"] = selesai.groupby("id_entitas").total_bayar.transform("sum")
selesai["pesanan_pelanggan"] = selesai.groupby("id_entitas").id_pesanan.transform("size")
selesai["pangsa_dalam_bulan"] = selesai.total_bayar / selesai.groupby("bulan").total_bayar.transform("sum")
print("agg      :", per_pelanggan.shape, "(satu baris per pelanggan)")
print("transform:", selesai.shape, "(tetap satu baris per pesanan)")
selesai[["id_pesanan", "id_entitas", "total_bayar", "omzet_pelanggan", "pesanan_pelanggan", "pangsa_dalam_bulan"]].head(4)
```

```python
B["selesai_tamu"] = int(selesai.omzet_pelanggan.isna().sum())
B["selesai_tamu_rp"] = float(selesai.total_bayar[selesai.id_entitas.isna()].sum())
assert np.isclose(per_pelanggan.omzet.sum() + B["selesai_tamu_rp"], OMZET)
ulang = per_pelanggan.pesanan.gt(1)
B["pelanggan_ulang_persen"] = 100 * float(ulang.mean())
B["omzet_ulang_persen"] = 100 * float(per_pelanggan.omzet[ulang].sum() / per_pelanggan.omzet.sum())
per_id = selesai.groupby("id_pelanggan").agg(pesanan=("id_pesanan", "size"), omzet=("total_bayar", "sum"))
B["n_id_pelanggan"] = len(per_id)
B["sekali_id"], B["sekali_entitas"] = int(per_id.pesanan.eq(1).sum()), int(per_pelanggan.pesanan.eq(1).sum())
B["aov_rata_pelanggan"] = float((per_pelanggan.omzet / per_pelanggan.pesanan).mean())
B["aov_terdaftar"] = float(per_pelanggan.omzet.sum() / per_pelanggan.pesanan.sum())
B["pesanan_maks_pelanggan"] = int(per_pelanggan.pesanan.max())
print(f"pesanan selesai pembeli tamu: {B['selesai_tamu']} ({juta(B['selesai_tamu_rp'])}) -> kunci kosong dibuang groupby")
print(f"pelanggan berulang {angka(B['pelanggan_ulang_persen'])}% menyumbang {angka(B['omzet_ulang_persen'])}% omzet terdaftar; "
      f"maksimum {B['pesanan_maks_pelanggan']} pesanan")
print(f"kunci id_pelanggan: {B['n_id_pelanggan']} 'pelanggan' (entitas {B['n_entitas_selesai']}); "
      f"sekali beli {B['sekali_id']} vs {B['sekali_entitas']}")
print(f"rata-rata AOV per pelanggan {rp(B['aov_rata_pelanggan'])} vs AOV pesanan terdaftar {rp(B['aov_terdaftar'])}")
```

### B.4 Rata-rata tertimbang

```python
bs = b[b.status.eq("selesai") & b.waktu_pesanan.notna()]       # baris milik pesanan selesai berwaktu sah
dk = (bs.groupby("kategori")
        .agg(baris=("baris_ke", "size"), unit=("jumlah", "sum"), nilai_kotor=("nilai_kotor", "sum"),
             diskon_rata_baris=("diskon_persen", "mean"), harga_rata_baris=("harga_satuan", "mean")))
print("baris pada tabel:", int(dk.baris.sum()), "| baris pesanan selesai:", len(bs))
dk.round(2)
```

```python
TAK_DIKENAL = "Tidak dikenal"
B["kategori_kosong_baris"] = int(bs.kategori.isna().sum())
B["kategori_kosong_semua"] = int(b.kategori.isna().sum())
B["kategori_kosong_rp"] = float(bs.total_bayar[bs.kategori.isna()].sum())
B["dk_baris_awal"] = int(dk.baris.sum())
b["kategori"] = b.kategori.fillna(TAK_DIKENAL)                 # keputusan: label tersendiri, baris tidak dibuang
bs = b[b.status.eq("selesai") & b.waktu_pesanan.notna()]

bs = bs.assign(rp_diskon=bs.diskon_persen * bs.nilai_kotor)
dk = (bs.groupby("kategori")
        .agg(baris=("baris_ke", "size"), unit=("jumlah", "sum"), nilai_kotor=("nilai_kotor", "sum"),
             rp_diskon=("rp_diskon", "sum"), diskon_rata_baris=("diskon_persen", "mean"),
             harga_rata_baris=("harga_satuan", "mean")))
dk["diskon_efektif"] = dk.rp_diskon / dk.nilai_kotor            # rata-rata tertimbang nilai kotor
dk["harga_per_unit"] = dk.nilai_kotor / dk.unit.astype(float)   # rata-rata tertimbang unit
diskon_kategori = dk.reset_index()[["kategori", "baris", "unit", "nilai_kotor", "diskon_rata_baris",
                                    "diskon_efektif", "harga_rata_baris", "harga_per_unit"]]
assert diskon_kategori.baris.sum() == len(bs)
diskon_kategori.to_csv(OUT / "diskon_kategori_m06.csv", index=False)

beda = (dk.diskon_efektif - dk.diskon_rata_baris).drop(TAK_DIKENAL)
B["diskon_beda_kategori"] = beda.abs().idxmax()
B["diskon_beda"] = (float(dk.diskon_rata_baris[B["diskon_beda_kategori"]]), float(dk.diskon_efektif[B["diskon_beda_kategori"]]))
gr = bs[bs.pembelian_grosir]
B["grosir_baris"] = len(gr)
B["grosir_kategori"] = gr.kategori.value_counts().to_dict()
B["grosir_diskon"] = float(gr.diskon_persen.mean())
B["grosir_unit_persen"] = {k: 100 * float(gr.jumlah[gr.kategori.eq(k)].sum() / dk.unit[k]) for k in B["grosir_kategori"]}
tujuh = dk.drop(TAK_DIKENAL)
B["harga_rata_dari_rata"] = float(tujuh.harga_rata_baris.mean())
B["harga_rata_semua"] = float(bs.harga_satuan[bs.kategori.ne(TAK_DIKENAL)].mean())
B["harga_per_unit_semua"] = float(tujuh.nilai_kotor.sum() / tujuh.unit.astype(float).sum())
B["diskon_rata_semua"] = float(bs.diskon_persen.mean())
B["diskon_efektif_semua"] = float(dk.rp_diskon.sum() / dk.nilai_kotor.sum())
print(f"kategori kosong: {B['kategori_kosong_baris']} baris selesai ({juta(B['kategori_kosong_rp'], 2)}), "
      f"{B['kategori_kosong_semua']} baris di semua status; tabel awal hanya {B['dk_baris_awal']} dari {len(bs)} baris")
print(f"diskon: rata-rata per baris {angka(B['diskon_rata_semua'], 2)}% vs efektif {angka(B['diskon_efektif_semua'], 2)}%; "
      f"paling berbeda {B['diskon_beda_kategori']} {angka(B['diskon_beda'][0], 2)}% -> {angka(B['diskon_beda'][1], 2)}%")
porsi_unit = {k: round(v, 1) for k, v in B["grosir_unit_persen"].items()}
print(f"grosir {B['grosir_baris']} baris {B['grosir_kategori']}, diskon rata-rata {angka(B['grosir_diskon'], 2)}%, "
      f"porsi unit kategori (%) {porsi_unit}")
print(f"harga: rata-rata dari 7 rata-rata {rp(B['harga_rata_dari_rata'])} | rata-rata seluruh baris {rp(B['harga_rata_semua'])} | "
      f"per unit terjual {rp(B['harga_per_unit_semua'])}")
diskon_kategori.round(2)
```

### Pembahasan B

- **Definisi omzet.** Semua status dijumlah: Rp9.712,1 juta. Pesanan `selesai` berwaktu sah: 12.985
  pesanan, **Rp8.024,2 juta**. Memasukkan pesanan dibatalkan (1.047), dikembalikan (627), dan diproses
  (1.078) menggelembungkan "omzet" **21,0%**. Tujuh pesanan selesai (Rp4,81 juta) keluar karena tidak
  punya waktu: tetap ada di `pesanan_m06`, tetapi tidak dapat ditempatkan pada bulan mana pun.
- Definisi yang sama dihitung **dari baris** (waktu per baris tidak kosong) memberi Rp8.022,2 juta:
  9 baris ber-`NaT` pada pesanan yang baris lainnya berwaktu ikut terbuang (Rp2,02 juta). Pesanan
  adalah satu kejadian; waktunya ditetapkan pada butir pesanan (A.2), lalu disiarkan ke baris.

| "Rata-rata nilai belanja" pesanan selesai | Nilai | Pembilang / penyebut |
|---|---:|---|
| per baris (`mean()` pada tabel baris) | Rp404.734 | omzet / 19.826 baris |
| per pesanan (AOV) | **Rp617.963** | omzet / 12.985 pesanan |
| median pesanan | Rp250.375 | separuh pesanan di bawah nilai ini |
| per pelanggan | Rp1.753.952 | omzet pelanggan terdaftar / 4.491 entitas |

- `mean()` pada kolom `total_bayar` tabel baris **bukan** AOV: penyebutnya baris, hasilnya 34,5% lebih
  kecil. Ketiganya benar untuk pertanyaan yang berbeda; kesalahannya adalah memberi nama yang salah.
- **AOV dua setengah kali median.** 64 pesanan selesai memuat pembelian grosir (sah, Modul 3) dan
  menyumbang Rp628,4 juta = 7,8% omzet; tanpa mereka AOV Rp572.389. AOV dan median dilaporkan bersama.
- **Rata-rata dari rata-rata.** Rata-rata sederhana sepuluh AOV provinsi Rp620.085, bukan Rp617.963:
  ia memberi bobot sama pada Kepulauan Bangka Belitung dan Sumatera Utara. Ditimbang banyak pesanan,
  hasilnya tepat Rp617.963. Di sini selisihnya kecil (0,34%) karena AOV antarprovinsi mirip
  (Rp574.543 Riau sampai Rp715.324 Jambi); B.4 memperlihatkan kasus yang selisihnya besar.
- **`transform` dan kunci kosong.** 213 pesanan selesai pembeli tamu (Rp147,2 juta) mendapat
  `omzet_pelanggan` kosong: `groupby` membuang kunci `NaN`. `per_pelanggan.omzet.sum()` karena itu
  **bukan** omzet; selisihnya tepat omzet pembeli tamu. 76,7% pelanggan memesan lebih dari sekali
  dan menyumbang 92,1% omzet pelanggan terdaftar.
- **Kunci pelanggan.** Dengan `id_pelanggan`, "pelanggan" menjadi 5.099 (seharusnya 4.491 entitas)
  dan "sekali beli" 1.378 (seharusnya 1.045): orang yang memakai web dan aplikasi terhitung dua kali.
- **Baris tanpa kategori.** Tabel `groupby("kategori")` hanya memuat 19.767 dari 19.826 baris: 59
  baris selesai (76 di semua status, Rp18,18 juta pada pesanan selesai) berkode produk di luar katalog
  sehingga `kategori`-nya `NaN` dan **dibuang diam-diam**. Keputusan: label `"Tidak dikenal"`; barisnya
  nyata dan ikut omzet (K-06-006).
- **Rata-rata tertimbang.** Diskon rata-rata per baris 9,32%; diskon efektif (rupiah diskon / nilai
  kotor) 9,14%. Paling berbeda **Rempah: 9,42% → 8,50%**. Penyebabnya 64 baris grosir (Kopi 34,
  Rempah 30): hanya 0,3% baris, tetapi 34,3% unit Kopi dan 35,9% unit Rempah.
- **Kasus besar rata-rata dari rata-rata.** Rata-rata harga satuan tujuh kategori Rp224.163; rata-rata
  harga seluruh baris Rp165.267 (**35,6% lebih rendah**); harga per unit terjual Rp151.162. Kain Tenun
  (7,4% baris, harga sekitar Rp900 ribu) mendapat bobot sepertujuh pada rata-rata pertama.

## Bagian C — Mengubah bentuk: lebar, panjang, dan tabel yang lengkap

### C.1 `pivot_table`: provinsi × bulan

```python
pv_omzet = selesai.pivot_table(index="provinsi_tujuan", columns="bulan", values="total_bayar", aggfunc="sum")
pv_pesanan = selesai.pivot_table(index="provinsi_tujuan", columns="bulan", values="id_pesanan", aggfunc="count")
print(pv_omzet.shape, "| sel kosong:", int(pv_omzet.isna().sum().sum()))
(pv_omzet / 1e6).round(1).iloc[:, -6:]
```

```python
assert np.isclose(pv_omzet.to_numpy().sum(), OMZET) and pv_pesanan.to_numpy().sum() == N_SELESAI
dengan_margin = selesai.pivot_table(index="provinsi_tujuan", columns="bulan", values="total_bayar",
                                    aggfunc="sum", margins=True, margins_name="Semua")
assert np.isclose(dengan_margin.loc["Semua", "Semua"], OMZET)
pv_salah = bs.pivot_table(index="provinsi_tujuan", columns="bulan", values="id_pesanan", aggfunc="count")
pv_benar = bs.pivot_table(index="provinsi_tujuan", columns="bulan", values="id_pesanan", aggfunc="nunique")
assert pv_benar.equals(pv_pesanan)
B["pivot_bentuk"] = pv_omzet.shape
B["pivot_count_baris"] = int(pv_salah.to_numpy().sum())
pangsa = pv_omzet / pv_omzet.sum()
geser = (pangsa.iloc[:, -6:].mean(axis=1) - pangsa.iloc[:, :6].mean(axis=1)) * 100
B["pangsa_naik"], B["pangsa_turun"] = (geser.idxmax(), float(geser.max())), (geser.idxmin(), float(geser.min()))
B["pangsa_terbesar"] = (pv_omzet.sum(axis=1).idxmax(), 100 * float(pv_omzet.sum(axis=1).max() / OMZET))
B["bulan_terbesar"] = (pv_omzet.sum().idxmax(), float(pv_omzet.sum().max()))
B["bulan_terkecil"] = (pv_omzet.sum().idxmin(), float(pv_omzet.sum().min()))

pivot_omzet = pv_omzet.rename_axis(index="provinsi", columns=None).reset_index()
pivot_omzet.to_csv(OUT / "pivot_omzet_provinsi_m06.csv", index=False)
print(f"pivot {B['pivot_bentuk']} direkonsiliasi: {juta(OMZET)}, {N_SELESAI} pesanan")
print(f"aggfunc='count' pada baris: {B['pivot_count_baris']} 'pesanan' (seharusnya {N_SELESAI}); nunique benar")
print(f"pangsa terbesar {B['pangsa_terbesar'][0]} {angka(B['pangsa_terbesar'][1])}%; "
      f"naik {B['pangsa_naik'][0]} {angka(B['pangsa_naik'][1], 2)} poin, turun {B['pangsa_turun'][0]} {angka(B['pangsa_turun'][1], 2)} poin")
print(f"bulan omzet terbesar {B['bulan_terbesar'][0]} {juta(B['bulan_terbesar'][1])}, terkecil {B['bulan_terkecil'][0]} {juta(B['bulan_terkecil'][1])}")
```

### C.2 `melt`: kembali ke bentuk panjang

```python
panjang = pv_omzet.reset_index().melt(id_vars="provinsi_tujuan", var_name="bulan", value_name="omzet")
langsung = selesai.groupby(["provinsi_tujuan", "bulan"], as_index=False).total_bayar.sum()
print("melt dari pivot :", panjang.shape, list(panjang.columns))
print("groupby langsung:", langsung.shape, list(langsung.columns))
panjang.head(3)
```

```python
a_ = panjang.sort_values(["provinsi_tujuan", "bulan"]).reset_index(drop=True)
b_ = langsung.rename(columns={"total_bayar": "omzet"}).sort_values(["provinsi_tujuan", "bulan"]).reset_index(drop=True)
B["melt_equals_mentah"] = bool(panjang.equals(langsung))
B["melt_equals_rapi"] = bool(a_.equals(b_))
kembali = panjang.pivot(index="provinsi_tujuan", columns="bulan", values="omzet")
B["pivot_kembali_equals"] = bool(kembali.equals(pv_omzet))
try:
    bs.pivot(index="provinsi_tujuan", columns="bulan", values="total_bayar")
except ValueError as e:
    B["pivot_galat"] = str(e)
print("equals tanpa dirapikan:", B["melt_equals_mentah"], "| setelah nama kolom dan urutan disamakan:", B["melt_equals_rapi"])
print("pivot(melt(pivot)) equals pivot:", B["pivot_kembali_equals"])
print(".pivot() pada tabel baris:", B.get("pivot_galat"))
```

### C.3 Sel yang kosong dan tabel yang lengkap

```python
BULAN = sorted(selesai.bulan.unique())
PROVINSI = sorted(selesai.provinsi_tujuan.unique())
KATEGORI = sorted(bs.kategori.unique())

sel = (bs.rename(columns={"provinsi_tujuan": "provinsi"})
         .groupby(["bulan", "provinsi", "kategori"])
         .agg(omzet=("total_bayar", "sum"), pesanan=("id_pesanan", "nunique"),
              baris=("baris_ke", "size"), unit=("jumlah", "sum")))
print("sel terisi:", len(sel), "dari", len(BULAN) * len(PROVINSI) * len(KATEGORI), "kombinasi bulan x provinsi x kategori")
```

```python
kisi = pd.MultiIndex.from_product([BULAN, PROVINSI, KATEGORI], names=["bulan", "provinsi", "kategori"])
hilang = kisi.difference(sel.index).to_frame(index=False)
B["sel_terisi"], B["sel_semua"] = len(sel), len(kisi)
B["sel_hilang_tak_dikenal"] = int(hilang.kategori.eq(TAK_DIKENAL).sum())
B["sel_hilang_lain"] = hilang[hilang.kategori.ne(TAK_DIKENAL)].to_dict("records")

penuh = sel.reindex(kisi, fill_value=0)          # jumlah dan cacah: tidak ada transaksi = 0, bukan "tidak diketahui"
contoh = hilang[hilang.kategori.ne(TAK_DIKENAL)].iloc[0] if B["sel_hilang_lain"] else hilang.iloc[0]
pilih = lambda t_: t_.xs((contoh.provinsi, contoh.kategori), level=["provinsi", "kategori"]).omzet   # noqa: E731
B["contoh_sel"] = (contoh.provinsi, contoh.kategori, contoh.bulan)
B["contoh_rata_apa_adanya"], B["contoh_bulan_ada"] = float(pilih(sel).mean()), int(len(pilih(sel)))
B["contoh_rata_lengkap"] = float(pilih(penuh).mean())
tk = sel.xs(TAK_DIKENAL, level="kategori").omzet.groupby("provinsi").agg(["mean", "size", "sum"])
B["tak_dikenal_rata_apa_adanya"] = float(tk["mean"].mean())
B["tak_dikenal_rata_lengkap"] = float(penuh.xs(TAK_DIKENAL, level="kategori").omzet.groupby("provinsi").mean().mean())

ringkasan = (penuh.astype("float64").reset_index()
                  .melt(id_vars=["bulan", "provinsi", "kategori"], var_name="metrik", value_name="nilai"))
assert len(ringkasan) == len(kisi) * 4 and ringkasan.nilai.notna().all()
total_metrik = ringkasan.groupby("metrik").nilai.sum()
assert np.isclose(total_metrik["omzet"], OMZET) and total_metrik["baris"] == len(bs)
B["ringkasan_baris"] = len(ringkasan)
B["pesanan_dijumlah_kategori"] = int(total_metrik["pesanan"])
B["unit_selesai"] = int(total_metrik["unit"])
ringkasan.to_parquet(OUT / "ringkasan_bulanan_m06.parquet", index=False)
print(f"sel terisi {B['sel_terisi']} dari {B['sel_semua']}; hilang: {B['sel_hilang_tak_dikenal']} sel '{TAK_DIKENAL}' "
      f"dan {len(B['sel_hilang_lain'])} lainnya {B['sel_hilang_lain']}")
print(f"contoh {B['contoh_sel'][0]} x {B['contoh_sel'][1]}: rata-rata {B['contoh_bulan_ada']} bulan yang ada {rp(B['contoh_rata_apa_adanya'])} "
      f"vs 18 bulan {rp(B['contoh_rata_lengkap'])}")
print(f"'{TAK_DIKENAL}' rata-rata omzet bulanan per provinsi: apa adanya {rp(B['tak_dikenal_rata_apa_adanya'])} vs lengkap {rp(B['tak_dikenal_rata_lengkap'])}")
print(f"ringkasan {ringkasan.shape}: omzet {juta(total_metrik['omzet'])} cocok, baris {int(total_metrik['baris'])} cocok, "
      f"pesanan dijumlah lintas kategori {B['pesanan_dijumlah_kategori']} (pesanan selesai {N_SELESAI})")
ringkasan.head(4)
```

### C.4 `crosstab`, kolom bertingkat, dan grafik dari dua bentuk

```python
ct = pd.crosstab(bs.kategori, bs.kanal, values=bs.total_bayar, aggfunc="sum", margins=True, margins_name="Semua")
print((ct / 1e6).round(1))
pd.crosstab(bs.kategori, bs.kanal, normalize="columns").round(3)      # cacah BARIS, dinormalkan per kolom
```

```python
kk = (bs.groupby(["kategori", "kanal"])
        .agg(baris=("baris_ke", "size"), pesanan=("id_pesanan", "nunique"), omzet=("total_bayar", "sum"))
        .unstack("kanal"))
kk.columns = [f"{metrik}_{kanal}" for metrik, kanal in kk.columns]        # kolom bertingkat -> nama datar
for kanal in ["app", "web"]:
    kk[f"pangsa_omzet_{kanal}"] = kk[f"omzet_{kanal}"] / kk[f"omzet_{kanal}"].sum()
kategori_kanal = kk.reset_index()
assert np.isclose(kategori_kanal.omzet_app.sum() + kategori_kanal.omzet_web.sum(), OMZET)
kategori_kanal.to_csv(OUT / "kategori_kanal_m06.csv", index=False)
B["pesanan_per_kanal"] = selesai.kanal.value_counts().to_dict()
B["pesanan_kategori_kanal"] = {k: int(kk[f"pesanan_{k}"].sum()) for k in ["app", "web"]}
selisih_pangsa = (kk.pangsa_omzet_app - kk.pangsa_omzet_web).drop(TAK_DIKENAL) * 100
B["pangsa_kanal_beda"] = (selisih_pangsa.abs().idxmax(), float(selisih_pangsa[selisih_pangsa.abs().idxmax()]))
B["omzet_kanal"] = selesai.groupby("kanal").total_bayar.sum().to_dict()
B["kain_pangsa_baris"] = 100 * float(bs.kategori.eq("Kain Tenun").mean())
B["kain_pangsa_omzet"] = 100 * float(bs.total_bayar[bs.kategori.eq("Kain Tenun")].sum() / OMZET)
print(f"pesanan per kanal {B['pesanan_per_kanal']}; dijumlah lintas kategori {B['pesanan_kategori_kanal']}")
print(f"pangsa kategori paling berbeda antarkanal: {B['pangsa_kanal_beda'][0]} {angka(B['pangsa_kanal_beda'][1], 2)} poin (app - web)")
print(f"Kain Tenun: {angka(B['kain_pangsa_baris'])}% baris, {angka(B['kain_pangsa_omzet'])}% omzet")
kategori_kanal.round(3)
```

```python
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
im = ax[0].imshow((pangsa * 100).to_numpy(), aspect="auto", cmap="viridis")           # bentuk LEBAR
ax[0].set_yticks(range(len(pangsa)), pangsa.index, fontsize=8)
ax[0].set_xticks(range(0, len(pangsa.columns), 3), pangsa.columns[::3], fontsize=8)
ax[0].set_title("Pangsa omzet provinsi per bulan (%) — dari tabel lebar")
fig.colorbar(im, ax=ax[0])
per_kat = ringkasan[ringkasan.metrik.eq("omzet")].groupby(["bulan", "kategori"]).nilai.sum().reset_index()   # bentuk PANJANG
for nama, d in per_kat.groupby("kategori"):
    ax[1].plot(d.bulan, d.nilai / 1e6, marker="o", ms=3, lw=1, label=nama)
ax[1].set_xticks(range(0, len(BULAN), 3), BULAN[::3], fontsize=8)
ax[1].set_ylabel("omzet (juta rupiah)"); ax[1].legend(fontsize=7, ncol=2)
ax[1].set_title("Omzet bulanan per kategori — dari tabel panjang")
fig.tight_layout(); fig.savefig(OUT / "02_pivot_provinsi.png", dpi=110); plt.show()
```

### Pembahasan C

- **Pivot direkonsiliasi.** `pv_omzet` 10 provinsi × 18 bulan tanpa sel kosong; jumlah seluruh selnya
  Rp8.024,2 juta = `OMZET`, dan `pv_pesanan` 12.985 = `N_SELESAI`. `margins=True` menambah baris dan
  kolom "Semua". Sumatera Utara memegang 20,3% omzet; pangsa Riau naik 1,95 poin dan Kepulauan Riau
  turun 2,21 poin antara enam bulan pertama dan terakhir. Bulan terbesar Maret 2026 (Rp595,0 juta),
  terkecil Februari 2025 (Rp328,7 juta).
- **`count` pada butir yang salah.** Pivot "pesanan" dari tabel baris dengan `aggfunc="count"`
  menghitung **19.826 baris**, bukan 12.985 pesanan (+52,7%). Pada butir baris, cacah pesanan adalah
  `nunique`.
- **`melt`** mengembalikan 180 baris (10 × 18). Tabel hasil `melt` dan hasil `groupby` langsung memuat
  informasi yang sama tetapi `equals` bernilai `False` sampai nama kolom dan urutan baris disamakan.
  `pivot(melt(pivot))` identik dengan pivot awal. `.pivot()` pada tabel baris gagal (`Index contains
  duplicate entries`): `.pivot()` hanya memindahkan, `pivot_table()` mengagregasi.
- **Sel kosong.** Dari 1.440 kombinasi bulan × provinsi × kategori hanya **1.309** yang punya
  transaksi: 130 sel `"Tidak dikenal"` dan 1 sel biasa (Kain Tenun, Kepulauan Riau, Juli 2025).
  `groupby` tidak membuat baris untuk kombinasi tanpa data; di bentuk lebar sel itu menjadi `NaN`
  (buku ajar Gambar 7.3).
- **Nol atau tidak terdefinisi?** Rata-rata omzet bulanan Kain Tenun ke Kepulauan Riau: Rp12.202.304
  dari 17 bulan yang ada, Rp11.524.399 dari 18 bulan. Untuk `"Tidak dikenal"`, rata-rata omzet bulanan
  per provinsi Rp350.156 (apa adanya) dan **Rp101.017** (kisi lengkap): 3,5 kali lipat. Untuk jumlah
  dan cacah, "tidak ada transaksi" adalah **0**. Untuk rasio (AOV, harga per unit) sel itu **tidak
  terdefinisi** dan harus tetap `NaN`; karena itu ringkasan hanya menyimpan ukuran aditif.
- **Ringkasan kontrak** (`ringkasan_bulanan_m06.parquet`, 5.760 baris = 18 × 10 × 8 × 4 metrik, tanpa
  `NaN`): `omzet` Rp8.024,2 juta dan `baris` 19.826 cocok dengan tabel pesanan. Metrik **`pesanan`
  dijumlah lintas kategori = 18.583**, bukan 12.985: 5.598 kelebihan itu adalah pesanan multi-kategori
  yang terhitung di setiap kategorinya. `pesanan` aditif lintas bulan dan provinsi, **tidak** lintas
  kategori (K-06-007).
- **`crosstab`.** `normalize="columns"` menjawab "dari seluruh baris suatu kanal, berapa porsi tiap
  kategori"; `normalize="index"` menjawab "dari seluruh baris suatu kategori, berapa porsi tiap kanal".
  Komposisi kategori kedua kanal hampir sama (beda terbesar Kerajinan, 0,92 poin). Kain Tenun 7,4%
  baris tetapi 36,1% omzet: cacah baris dan omzet menjawab pertanyaan yang berbeda.
- Kolom bertingkat hasil `unstack` diratakan menjadi `baris_app`, `omzet_web`, dan seterusnya sebelum
  disimpan; CSV tidak menyimpan `MultiIndex`. Grafik 02 memakai bentuk lebar untuk peta panas dan
  bentuk panjang untuk garis per kategori.

## Bagian D — Deret waktu: periode, rata-rata bergulir, dan tren

### D.1 `resample`: harian, mingguan, bulanan

```python
deret = selesai.set_index("waktu_wib").sort_index().total_bayar          # indeks waktu WIB, butir pesanan
ukur = {"sum": "omzet", "count": "pesanan"}
harian = deret.resample("D").agg(["sum", "count"]).rename(columns=ukur)
# minggu Senin-Minggu, diberi label hari Senin-nya
mingguan = deret.resample("W-MON", label="left", closed="left").agg(["sum", "count"]).rename(columns=ukur)
bulanan = deret.resample("MS").agg(["sum", "count"]).rename(columns=ukur)
print(len(harian), "hari |", len(mingguan), "minggu |", len(bulanan), "bulan")
print("rentang:", deret.index.min(), "s.d.", deret.index.max())
mingguan.iloc[[0, 1, -2, -1]]
```

```python
mingguan["hari"] = harian.omzet.resample("W-MON", label="left", closed="left").size()
mingguan["lengkap"] = mingguan.hari.eq(7)
bulanan["hari"] = harian.omzet.resample("MS").size()
bulanan["lengkap"] = bulanan.hari.eq(bulanan.index.days_in_month)
bulanan["omzet_per_hari"] = bulanan.omzet / bulanan.hari
assert np.isclose(mingguan.omzet.sum(), OMZET) and np.isclose(bulanan.omzet.sum(), OMZET) and np.isclose(harian.omzet.sum(), OMZET)
assert np.allclose(bulanan.omzet.to_numpy(), pv_omzet.sum().to_numpy())                # sama dengan jumlah kolom pivot C.1

tak_lengkap = mingguan[~mingguan.lengkap]
B["minggu"], B["minggu_tak_lengkap"] = len(mingguan), {f"{i:%Y-%m-%d}": (int(r.hari), float(r.omzet)) for i, r in tak_lengkap.iterrows()}
B["minggu_median_omzet"] = float(mingguan.omzet[mingguan.lengkap].median())
B["bulan_tak_lengkap"] = int((~bulanan.lengkap).sum())
B["hari"], B["hari_nol"] = len(harian), int(harian.pesanan.eq(0).sum())
B["label_w_bawaan"] = f"{deret.resample('W').sum().index[-1]:%Y-%m-%d}"
per_bulan = bulanan.assign(bulan=bulanan.index.strftime("%Y-%m")).set_index("bulan")
peringkat = pd.DataFrame({"omzet": per_bulan.omzet.rank(ascending=False), "per_hari": per_bulan.omzet_per_hari.rank(ascending=False)})
B["peringkat_berubah"] = peringkat[peringkat.omzet.ne(peringkat.per_hari)].astype(int).to_dict("index")
B["feb26"] = (float(per_bulan.omzet["2026-02"]), float(per_bulan.omzet_per_hari["2026-02"]),
              float(per_bulan.omzet["2026-01"]), float(per_bulan.omzet_per_hari["2026-01"]))
B["mom_feb"] = (100 * (B["feb26"][0] / B["feb26"][2] - 1), 100 * (B["feb26"][1] / B["feb26"][3] - 1))

kecil = selesai.provinsi_tujuan.value_counts().idxmin()
dk_ = selesai[selesai.provinsi_tujuan.eq(kecil)]
B["prov_kecil"] = kecil
B["prov_kecil_groupby"] = int(dk_.groupby(dk_.waktu_wib.dt.date).ngroups)
harian_kecil = dk_.set_index("waktu_wib").total_bayar.resample("D").sum().reindex(harian.index, fill_value=0)
B["prov_kecil_resample"] = len(harian_kecil)

omzet_mingguan = (mingguan.rename_axis("minggu").reset_index()
                  .assign(minggu=lambda d: d.minggu.dt.strftime("%Y-%m-%d"))[["minggu", "omzet", "pesanan", "hari", "lengkap"]])
omzet_mingguan.to_csv(OUT / "omzet_mingguan_m06.csv", index=False)
print(f"{B['minggu']} minggu; tidak lengkap {B['minggu_tak_lengkap']} (median minggu lengkap {juta(B['minggu_median_omzet'])})")
print(f"bulan tidak lengkap: {B['bulan_tak_lengkap']} dari {len(bulanan)}; hari tanpa pesanan: {B['hari_nol']} dari {B['hari']}")
print(f"Feb 2026 vs Jan 2026: omzet {angka(B['mom_feb'][0])}%, omzet per hari {angka(B['mom_feb'][1])}%")
print("peringkat bulan berubah (omzet -> per hari):", B["peringkat_berubah"])
print("label minggu terakhir resample('W') bawaan:", B["label_w_bawaan"])
print(f"{kecil}: groupby(tanggal) {B['prov_kecil_groupby']} baris vs resample('D') {B['prov_kecil_resample']} hari")
```

### D.2 Rata-rata bergulir 7 hari

```python
harian["rata_7"] = harian.omzet.rolling(7).mean()                        # 7 hari ke belakang
harian["rata_7_terpusat"] = harian.omzet.rolling(7, center=True).mean()  # 3 hari sebelum, 3 hari sesudah
harian["hari_ke"] = harian.index.dayofweek                               # 0 = Senin
print(harian[["omzet", "rata_7", "rata_7_terpusat"]].isna().sum().to_dict())
harian.groupby("hari_ke").omzet.mean().div(1e6).round(2).to_frame("omzet rata-rata per hari (juta)").T
```

```python
B["rolling_na"] = harian[["rata_7", "rata_7_terpusat"]].isna().sum().to_dict()
per_hari_ke = harian.groupby("hari_ke").omzet.mean()
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
B["hari_tertinggi"] = (NAMA_HARI[int(per_hari_ke.idxmax())], float(per_hari_ke.max()))
B["hari_terendah"] = (NAMA_HARI[int(per_hari_ke.idxmin())], float(per_hari_ke.min()))
B["sd_harian"], B["sd_rata7"] = float(harian.omzet.std()), float(harian.rata_7.std())
bolong = dk_.groupby(dk_.waktu_wib.dt.normalize()).total_bayar.sum()
rentang7 = pd.Series((bolong.index[6:] - bolong.index[:-6]).days + 1)            # hari kalender yang dicakup 7 baris
B["rentang7_median"], B["rentang7_maks"] = float(rentang7.median()), int(rentang7.max())
r_bolong = bolong.rolling(7).mean()
r_benar = harian_kecil.rolling(7).mean()
B["rolling_bolong_rata"], B["rolling_benar_rata"] = float(r_bolong.mean()), float(r_benar.mean())
print(f"kosong: {B['rolling_na']} | sd harian {juta(B['sd_harian'], 2)} -> sd rata-rata 7 hari {juta(B['sd_rata7'], 2)}")
print(f"hari tertinggi {B['hari_tertinggi'][0]} {juta(B['hari_tertinggi'][1], 2)}, terendah {B['hari_terendah'][0]} {juta(B['hari_terendah'][1], 2)}")
print(f"{kecil}: '7 baris' mencakup median {B['rentang7_median']:.0f} hari kalender, maksimum {B['rentang7_maks']}; "
      f"rata-rata bergulir {rp(B['rolling_bolong_rata'])} (bolong) vs {rp(B['rolling_benar_rata'])} (per hari kalender)")

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(harian.index, harian.omzet / 1e6, lw=.5, color="0.7", label="harian")
ax.plot(harian.index, harian.rata_7 / 1e6, lw=1.4, color="C0", label="rata-rata 7 hari")
ax.step(mingguan.index, mingguan.omzet / 7e6, where="post", lw=1, color="C1", label="mingguan / 7")
for i in tak_lengkap.index:
    ax.axvspan(i, i + pd.Timedelta(days=7), color="C3", alpha=.15)
ax.set_ylabel("omzet per hari (juta rupiah)"); ax.legend(fontsize=8, ncol=3)
ax.set_title("Omzet pesanan selesai per hari (WIB); arsir merah = minggu tidak lengkap")
fig.tight_layout(); fig.savefig(OUT / "03_deret_harian.png", dpi=110); plt.show()
```

### D.3 Tren linear dan batas ekstrapolasi

```python
def tren(y: pd.Series) -> dict:
    """Regresi linear y terhadap indeks waktu 0..n-1 (buku ajar Bab 7.5.4)."""
    x = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(x, y.to_numpy())
    return {"n": len(y), "kemiringan": float(model.coef_[0]), "intersep": float(model.intercept_),
            "r2": float(model.score(x, y.to_numpy()))}


y_semua = mingguan.omzet / 1e6            # juta rupiah per minggu
tren(y_semua)
```

```python
y_lengkap = y_semua[mingguan.lengkap]
t_semua, t_lengkap = tren(y_semua), tren(y_lengkap)
tren_tabel = pd.DataFrame([
    {"lingkup": "semua_minggu", "n_minggu": t_semua["n"], "kemiringan_juta_per_minggu": t_semua["kemiringan"],
     "intersep_juta": t_semua["intersep"], "r2": t_semua["r2"]},
    {"lingkup": "minggu_lengkap", "n_minggu": t_lengkap["n"], "kemiringan_juta_per_minggu": t_lengkap["kemiringan"],
     "intersep_juta": t_lengkap["intersep"], "r2": t_lengkap["r2"]}])
tren_tabel.to_csv(OUT / "tren_m06.csv", index=False)
B["tren_semua"], B["tren_lengkap"] = t_semua, t_lengkap
B["tren_beda_persen"] = 100 * (t_semua["kemiringan"] / t_lengkap["kemiringan"] - 1)

# uji mundur: latih 2025, ramalkan 2026
latih, uji = y_lengkap[y_lengkap.index.year == 2025], y_lengkap[y_lengkap.index.year == 2026]
t_latih = tren(latih)
x_uji = np.arange(len(latih), len(latih) + len(uji))
ramal = pd.Series(t_latih["intersep"] + t_latih["kemiringan"] * x_uji, index=uji.index)
naif = float(latih.iloc[-8:].mean())
B["uji"] = {"n_latih": len(latih), "n_uji": len(uji), "kemiringan_latih": t_latih["kemiringan"],
            "mae": float((uji - ramal).abs().mean()), "mape": 100 * float(((uji - ramal).abs() / uji).mean()),
            "bias": float((ramal - uji).mean()),
            "mae_naif": float((uji - naif).abs().mean()), "mape_naif": 100 * float(((uji - naif).abs() / uji).mean()),
            "bias_naif": float((naif - uji).mean())}

# ekstrapolasi 52 minggu ke depan dari tren minggu lengkap
x_l = np.arange(len(y_lengkap))
garis_l = t_lengkap["intersep"] + t_lengkap["kemiringan"] * x_l
sisa = y_lengkap.to_numpy() - garis_l
B["sd_sisa"] = float(sisa.std(ddof=2))
B["akhir_garis"] = float(garis_l[-1])
B["ramal_52"] = float(t_lengkap["intersep"] + t_lengkap["kemiringan"] * (len(y_lengkap) - 1 + 52))
B["tumbuh_tahunan_persen"] = 100 * (52 * t_lengkap["kemiringan"]) / float(garis_l[-1])
B["rata_minggu"] = float(y_lengkap.mean())
print(tren_tabel.round(4).to_string(index=False))
print(f"minggu tidak lengkap mengubah kemiringan {angka(B['tren_beda_persen'])}%")
print(f"uji mundur ({B['uji']['n_latih']} minggu 2025 -> {B['uji']['n_uji']} minggu 2026): tren MAE {angka(B['uji']['mae'], 2)} juta "
      f"({angka(B['uji']['mape'])}%), bias {angka(B['uji']['bias'], 2)}; naif MAE {angka(B['uji']['mae_naif'], 2)} juta "
      f"({angka(B['uji']['mape_naif'])}%), bias {angka(B['uji']['bias_naif'], 2)}; kemiringan 2025 {angka(B['uji']['kemiringan_latih'], 3)}")
print(f"ekstrapolasi +52 minggu: {angka(B['ramal_52'])} juta/minggu (garis kini {angka(B['akhir_garis'])}; sd sisaan {angka(B['sd_sisa'])}); "
      f"setara tumbuh {angka(B['tumbuh_tahunan_persen'])}% setahun")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(y_semua.index, y_semua, lw=.9, color="0.5", label="omzet mingguan")
ax[0].scatter(tak_lengkap.index, tak_lengkap.omzet / 1e6, color="C3", zorder=3, label="minggu tidak lengkap")
ax[0].plot(y_semua.index, t_semua["intersep"] + t_semua["kemiringan"] * np.arange(len(y_semua)), "C3--",
           label=f"tren semua minggu ({angka(t_semua['kemiringan'], 2)} juta/minggu)")
ax[0].plot(y_lengkap.index, garis_l, "C0", label=f"tren minggu lengkap ({angka(t_lengkap['kemiringan'], 2)} juta/minggu)")
ax[0].set_ylabel("juta rupiah per minggu"); ax[0].legend(fontsize=7); ax[0].set_title("Tren linear omzet mingguan")
ax[1].plot(latih.index, latih, lw=.9, color="0.5", label="latih (2025)")
ax[1].plot(uji.index, uji, lw=.9, color="k", label="aktual 2026")
ax[1].plot(uji.index, ramal, "C0--", label=f"ramalan tren (MAE {angka(B['uji']['mae'], 1)})")
ax[1].axhline(naif, color="C1", ls=":", label=f"naif 8 minggu terakhir (MAE {angka(B['uji']['mae_naif'], 1)})")
ax[1].legend(fontsize=7); ax[1].set_title("Uji mundur: latih 2025, ramalkan 2026")
for a_ in ax:
    a_.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig(OUT / "04_tren_mingguan.png", dpi=110); plt.show()
```

### D.4 Log keputusan

```python
KOLOM_LOG = ["id", "modul", "sumber_kolom", "temuan", "bukti", "tindakan", "alasan",
             "baris_terdampak", "id_anomali"]


def catat_keputusan(baris: list[dict], path: Path = LOG) -> pd.DataFrame:
    """Tulis ulang baris log dengan id yang sama agar notebook aman dijalankan berulang."""
    lama_log = (pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists()
                else pd.DataFrame(columns=KOLOM_LOG))
    baru = pd.DataFrame(baris, columns=KOLOM_LOG).astype(str)
    log = pd.concat([lama_log[~lama_log.id.isin(baru.id)], baru]).sort_values("id")
    log.to_csv(path, index=False)
    if path.parent != MODUL:
        shutil.copyfile(path, MODUL / path.name)   # salinan untuk ZIP tugas
    return log
```

```python
log = catat_keputusan([
    {"id": "K-06-001", "modul": 6, "sumber_kolom": "transaksi_m04.id_pesanan;transaksi_m04.baris_ke;transaksi_m04.waktu_wib",
     "temuan": "butir transaksi adalah baris pesanan; waktu_wib tidak sama di semua baris pada sebagian pesanan",
     "bukti": (f"{B['n_baris']} baris = {B['n_pesanan']} pesanan (1-{max(B['baris_per_pesanan'])} baris); waktu kosong {B['waktu_nat_baris']} baris: "
               f"{B['pesanan_nat_semua']} pesanan kosong seluruhnya, {B['pesanan_nat_sebagian']} sebagian; "
               f"drop_duplicates kehilangan waktu {B['pintas_kehilangan_waktu']} pesanan"),
     "tindakan": "pesanan_m06 = groupby id_pesanan dengan agregasi bernama; waktu_wib pesanan = min() baris; pesanan tanpa waktu dipertahankan dengan bulan kosong",
     "alasan": "drop_duplicates mengambil baris pertama apa adanya dan membuang ongkir serta total baris lain; menghapus pesanan tanpa waktu menghilangkan baris tanpa catatan",
     "baris_terdampak": B["pesanan_nat_sebagian"], "id_anomali": "A-11"},
    {"id": "K-06-002", "modul": 6, "sumber_kolom": "transaksi_m04.ongkir;transaksi_m04.total_bayar",
     "temuan": "ongkir berbutir baris pesanan dan sudah termuat dalam total_bayar",
     "bukti": (f"identitas cocok pada {B['identitas_cocok']} baris; ongkir sama di semua baris hanya pada {B['multi_ongkir_sama']} dari {B['multi']} pesanan multi-baris; "
               f"total + ongkir {angka(B['kandidat'].selisih_persen.iloc[1], 2)}%, ongkir pertama {angka(B['kandidat'].selisih_persen.iloc[2], 2)}%, "
               f"baris pertama saja {angka(B['kandidat'].selisih_persen.iloc[4], 2)}%"),
     "tindakan": "ongkir pesanan = sum(ongkir); total_bayar pesanan = sum(total_bayar); nilai_barang = total_bayar - ongkir; direkonsiliasi dengan assert",
     "alasan": "menambahkan ongkir ke total_bayar menghitungnya dua kali; first() atau max() memperlakukan ongkir sebagai atribut pesanan padahal bukan",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-003", "modul": 6, "sumber_kolom": "pesanan_m06.status;pesanan_m06.waktu_wib",
     "temuan": "pesanan dibatalkan, dikembalikan, dan diproses masih membawa total_bayar",
     "bukti": (f"semua status {juta(B['total_semua_status'])} vs selesai berwaktu sah {juta(B['omzet'])} ({angka(B['inflasi_status_persen'])}% lebih besar); "
               f"{B['selesai_tanpa_waktu']} pesanan selesai tanpa waktu ({juta(B['selesai_tanpa_waktu_rp'], 2)})"),
     "tindakan": "omzet = total_bayar pesanan berstatus selesai dengan waktu pesanan sah; definisi ditulis sekali (selesai, OMZET) dan dipakai semua tabel",
     "alasan": "pesanan dibatalkan dan dikembalikan bukan pendapatan; diproses belum pasti; pesanan tanpa waktu tidak dapat ditempatkan pada bulan mana pun",
     "baris_terdampak": B["n_pesanan"] - B["n_selesai"], "id_anomali": "A-11"},
    {"id": "K-06-004", "modul": 6, "sumber_kolom": "pesanan_m06.total_bayar",
     "temuan": "rata-rata per baris bukan rata-rata nilai pesanan; rata-rata atas rata-rata bukan rata-rata keseluruhan",
     "bukti": (f"per baris {rp(B['rata_baris_selesai'])}, per pesanan {rp(B['aov'])}, median {rp(B['median_pesanan'])}; rata-rata 10 AOV provinsi "
               f"{rp(B['rata_dari_rata'])}; rata-rata 7 harga kategori {rp(B['harga_rata_dari_rata'])} vs seluruh baris {rp(B['harga_rata_semua'])}"),
     "tindakan": "AOV = jumlah omzet / banyak pesanan pada butir pesanan; rasio antarkelompok dihitung dari jumlah pembilang dan penyebut, atau ditimbang",
     "alasan": "mean() kolom total_bayar pada tabel baris memakai baris sebagai penyebut; rata-rata tak tertimbang memberi bobot sama pada kelompok kecil dan besar",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-005", "modul": 6, "sumber_kolom": "transaksi_m04.diskon_persen;transaksi_m04.pembelian_grosir",
     "temuan": "rata-rata diskon per baris berbeda dari diskon efektif karena pembelian grosir bernilai besar",
     "bukti": (f"{B['diskon_beda_kategori']}: rata-rata baris {angka(B['diskon_beda'][0], 2)}% vs efektif {angka(B['diskon_beda'][1], 2)}%; "
               f"grosir {B['grosir_baris']} baris berdiskon rata-rata {angka(B['grosir_diskon'], 2)}%; "
               f"pesanan memuat grosir {angka(100 * B['grosir_omzet'] / B['omzet'])}% omzet"),
     "tindakan": "diskon_efektif = jumlah(diskon x nilai kotor) / jumlah(nilai kotor); harga_per_unit = nilai kotor / unit; pesanan grosir tetap dihitung dan diberi bendera ada_grosir",
     "alasan": "pembelian grosir sah (Modul 3) sehingga tidak dibuang; rata-rata per baris tidak menjawab berapa persen nilai yang didiskon",
     "baris_terdampak": 0, "id_anomali": "A-17"},
    {"id": "K-06-006", "modul": 6, "sumber_kolom": "produk_m04.kategori;transaksi_m04.produk_dikenal",
     "temuan": "baris berkode produk di luar katalog tidak punya kategori dan dibuang diam-diam oleh groupby",
     "bukti": (f"{B['kategori_kosong_semua']} baris tanpa kategori ({B['kategori_kosong_baris']} pada pesanan selesai, {juta(B['kategori_kosong_rp'], 2)}); "
               f"tabel per kategori hanya memuat {B['dk_baris_awal']} baris"),
     "tindakan": f"kategori kosong diberi label '{TAK_DIKENAL}'; setiap tabel per kategori direkonsiliasi dengan jumlah baris dan omzet",
     "alasan": "groupby dan pivot_table membuang kunci kosong secara bawaan sehingga total tidak cocok; barisnya nyata dan ikut omzet",
     "baris_terdampak": B["kategori_kosong_semua"], "id_anomali": "A-16"},
    {"id": "K-06-007", "modul": 6, "sumber_kolom": "ringkasan_bulanan_m06.nilai",
     "temuan": "kombinasi bulan x provinsi x kategori tanpa transaksi tidak muncul sebagai baris",
     "bukti": (f"{B['sel_terisi']} dari {B['sel_semua']} kombinasi terisi; rata-rata omzet bulanan '{TAK_DIKENAL}' per provinsi "
               f"{rp(B['tak_dikenal_rata_apa_adanya'])} (apa adanya) vs {rp(B['tak_dikenal_rata_lengkap'])} (lengkap); "
               f"pesanan dijumlah lintas kategori {B['pesanan_dijumlah_kategori']} vs {B['n_selesai']}"),
     "tindakan": "tabel dilengkapi dengan MultiIndex.from_product dan reindex(fill_value=0) untuk omzet, pesanan, baris, unit; metrik pesanan dicatat tidak aditif lintas kategori",
     "alasan": "tidak ada transaksi berarti nol untuk jumlah dan cacah; rasio seperti AOV pada sel kosong tidak terdefinisi dan tidak disimpan",
     "baris_terdampak": (B["sel_semua"] - B["sel_terisi"]) * 4, "id_anomali": "-"},
    {"id": "K-06-008", "modul": 6, "sumber_kolom": "pesanan_m06.waktu_wib",
     "temuan": "minggu pertama dan terakhir tidak lengkap dan menarik garis tren",
     "bukti": ("minggu tidak lengkap " + ", ".join(f"{k_} ({v_[0]} hari, {juta(v_[1])})" for k_, v_ in B["minggu_tak_lengkap"].items())
               + f"; kemiringan {angka(B['tren_semua']['kemiringan'], 3)} (semua) vs "
               f"{angka(B['tren_lengkap']['kemiringan'], 3)} juta/minggu (lengkap), beda {angka(B['tren_beda_persen'])}%; "
               f"uji mundur MAPE tren {angka(B['uji']['mape'])}% vs naif {angka(B['uji']['mape_naif'])}%"),
     "tindakan": "tren dihitung pada minggu lengkap (Senin-Minggu, label hari Senin, WIB); minggu tidak lengkap tetap ada di omzet_mingguan_m06.csv dengan lengkap=False",
     "alasan": "periode yang terpotong bukan penurunan penjualan; membuangnya dari tabel menghilangkan omzet, sehingga hanya dikeluarkan dari regresi",
     "baris_terdampak": len(B["minggu_tak_lengkap"]), "id_anomali": "-"},
])
log[log.id.str.startswith("K-06")][["id", "sumber_kolom", "baris_terdampak", "id_anomali"]]
```

### Pembahasan D

- **Periode.** 546 hari (1 Januari 2025 – 30 Juni 2026), tidak ada hari tanpa pesanan; 18 bulan,
  semuanya lengkap; **79 minggu, 2 tidak lengkap**: minggu 30 Desember 2024 (5 hari, Rp78,5 juta) dan
  minggu 29 Juni 2026 (**2 hari, Rp24,7 juta**; median minggu lengkap Rp98,3 juta). Jumlah harian,
  mingguan, dan bulanan sama-sama Rp8.024,2 juta, dan omzet bulanan sama dengan jumlah kolom pivot C.1.
- `resample("W")` bawaan memberi label **2026-07-05** pada minggu terakhir: tanggal yang belum terjadi.
  Label hari Senin (`label="left", closed="left"`) menunjuk awal periode yang benar-benar teramati.
- **Bulan tidak sama panjang.** Februari 2026 terhadap Januari 2026: omzet −9,2%, omzet per hari
  **+0,5%**. Empat belas dari 18 bulan berubah peringkat bila diukur per hari (Februari 2025 dari
  peringkat 18 ke 15, Februari 2026 dari 9 ke 6).
- **Hari yang hilang.** Untuk Kepulauan Bangka Belitung, `groupby(tanggal)` hanya memberi 331 baris;
  `resample("D")` memberi 546 hari. `rolling(7)` pada tabel 331 baris itu mencakup median 11 hari
  kalender (maksimum 21), dan rata-rata bergulirnya Rp947.337 padahal per hari kalender Rp572.660
  (65% terlalu tinggi), karena hari tanpa pesanan tidak pernah dihitung sebagai nol.
- **Rata-rata 7 hari.** Enam nilai pertama kosong (jendela belum penuh; versi terpusat kosong 3 di awal
  dan 3 di akhir). `min_periods=1` mengisinya dengan rata-rata 1–6 hari yang tidak sebanding. Jendela
  7 dipilih karena pola mingguan: Minggu Rp16,20 juta, Jumat Rp13,00 juta. Simpangan baku harian
  Rp6,98 juta turun menjadi Rp3,32 juta.
- **Tren.** Semua minggu: 0,656 juta/minggu (R² 0,371). Minggu lengkap: **0,764 juta/minggu** (R² 0,540).
  Dua titik di ujung deret menurunkan kemiringan **14,1%**; titik di ujung paling berpengaruh pada
  regresi. Minggu itu tetap ada di `omzet_mingguan_m06.csv` (`lengkap=False`); yang dikeluarkan hanya
  dari regresi.
- **Uji mundur.** Tren 52 minggu 2025 (0,773 juta/minggu) meramal 25 minggu 2026 dengan galat absolut
  rata-rata Rp13,97 juta (12,0%) dan bias +0,71; ramalan naif "rata-rata 8 minggu terakhir" Rp19,16
  juta (15,0%), bias −13,74. Di sini tren menang, tetapi galatnya masih seperdelapan omzet mingguan.
- **Ekstrapolasi.** Garis kini Rp131,9 juta/minggu; 52 minggu ke depan Rp171,6 juta/minggu (+30,1%).
  Simpangan baku sisaan Rp15,9 juta; R² 0,54 berarti hampir separuh variasi tidak dijelaskan garis.
  Data hanya 18 bulan sehingga musim tahunan tidak dapat dipisahkan dari tren, dan garis lurus tidak
  tahu apa pun tentang kapasitas, promosi, atau pesaing. Angka itu skenario "bila semuanya terus sama",
  bukan ramalan.

## Latihan 6.1 — Kohort pelanggan dan retensi

**Dinilai.** Kerjakan di laboratorium; jawabannya ditulis pada **`dw-module-06/latihan-kohort.md`** dan
diunggah ke tugas *Latihan Mandiri di Lab — Modul 06*.

Kohort = pelanggan yang **pesanan selesai pertamanya** jatuh pada bulan yang sama. Retensi bulan
ke-*n* = porsi anggota kohort yang memesan lagi (pesanan selesai) pada bulan ke-*n* sesudahnya.

1. Dari `selesai`, bentuk tabel kohort memakai `id_entitas`: `kohort` (bulan pesanan pertama),
   `bulan_ke` (0, 1, 2, …), `pelanggan` (banyak entitas berbeda yang memesan), `ukuran_kohort`, dan
   `retensi = pelanggan / ukuran_kohort`. Gunakan `transform` untuk bulan pertama. Pembeli tamu
   diapakan, dan berapa pesanannya?
2. Ubah ke bentuk lebar (kohort × bulan ke-*n*). Sel di kanan bawah segitiga kosong: apakah itu 0?
   Simpan bentuk **panjang** ke `keluaran/kohort_m06.csv` tanpa baris untuk sel yang belum teramati,
   dan peta panasnya ke `keluaran/05_kohort.png`.
3. Hitung retensi bulan ke-1 dengan dua cara: rata-rata sederhana antarkohort dan jumlah pelanggan
   kembali dibagi jumlah ukuran kohort. Mengapa berbeda, dan mana yang Anda laporkan? Hitung juga
   rata-rata retensi bulan ke-6 antarkohort dengan sel kosong dibiarkan dan dengan sel kosong diisi 0.
4. Ulangi butir 1 dengan `id_pelanggan`. Berapa ukuran kohort total dan retensi bulan ke-1 sekarang,
   dan mengapa?

```python
# TODO 1: tabel kohort panjang dari `selesai` (id_entitas; pembeli tamu?)
def nomor_bulan(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s + "-01")
    return t.dt.year * 12 + t.dt.month


def bentuk_kohort(tabel: pd.DataFrame, kunci: str, bulan_akhir: str) -> pd.DataFrame:

    ada = tabel[tabel[kunci].notna()].copy()
    ada["kohort"] = ada.groupby(kunci).bulan.transform("min")
    ada["bulan_ke"] = nomor_bulan(ada.bulan) - nomor_bulan(ada.kohort)

    ukuran = ada.groupby("kohort")[kunci].nunique().rename("ukuran_kohort").reset_index()
    akhir = nomor_bulan(pd.Series([bulan_akhir])).iloc[0]
    ukuran["maks_bulan_ke"] = akhir - nomor_bulan(ukuran.kohort)
    kisi = (ukuran.assign(bulan_ke=ukuran.maks_bulan_ke.map(lambda n: list(range(n + 1))))
                  .explode("bulan_ke"))
    kisi["bulan_ke"] = kisi.bulan_ke.astype(int)

    hitung = ada.groupby(["kohort", "bulan_ke"])[kunci].nunique().rename("pelanggan").reset_index()
    kohort = kisi.merge(hitung, on=["kohort", "bulan_ke"], how="left", validate="one_to_one")
    kohort["pelanggan"] = kohort.pelanggan.fillna(0).astype(int)     # teramati tapi tidak ada yang kembali = 0
    kohort["retensi"] = kohort.pelanggan / kohort.ukuran_kohort

    nol = kohort.bulan_ke.eq(0)
    assert kohort.loc[nol, "pelanggan"].eq(kohort.loc[nol, "ukuran_kohort"]).all()
    assert kohort.pelanggan.sum() == ada.groupby([kunci, "bulan"]).ngroups   # tiap (pelanggan, bulan) dihitung sekali
    return (kohort[["kohort", "bulan_ke", "pelanggan", "ukuran_kohort", "retensi"]]
            .sort_values(["kohort", "bulan_ke"]).reset_index(drop=True))


kohort = bentuk_kohort(selesai, "id_entitas", pesanan.bulan.max())

tamu = selesai[selesai.id_entitas.isna()]
B["kohort_tamu"], B["kohort_tamu_rp"] = len(tamu), float(tamu.total_bayar.sum())
B["kohort_n"] = int(kohort.kohort.nunique())
B["ukuran_total_entitas"] = int(kohort.loc[kohort.bulan_ke.eq(0), "ukuran_kohort"].sum())
assert B["ukuran_total_entitas"] == B["n_entitas_selesai"]

print(f"pembeli tamu dikeluarkan: {B['kohort_tamu']} pesanan selesai ({juta(B['kohort_tamu_rp'])}); "
      f"tanpa id_entitas tidak ada cara mengenali kunjungan ulang")
print(f"{B['kohort_n']} kohort bulanan; ukuran total {B['ukuran_total_entitas']} entitas "
      f"(sama dengan entitas di selesai: {B['n_entitas_selesai']})")
kohort.head(4)
```

```python
# TODO 2: bentuk lebar, sel belum teramati (NaN, bukan 0), simpan OUT / "kohort_m06.csv" dan "05_kohort.png"
lebar = kohort.pivot(index="kohort", columns="bulan_ke", values="retensi")   # sel tanpa baris tetap NaN
B["lebar_bentuk"] = lebar.shape
B["sel_belum_teramati"] = int(lebar.isna().sum().sum())
B["sel_kanan_bawah_nan"] = bool(pd.isna(lebar.iloc[-1, -1]))

n = len(lebar)
assert B["sel_belum_teramati"] == sum(range(n))     
assert lebar.notna().sum().sum() == len(kohort)           

kohort.to_csv(OUT / "kohort_m06.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 5.2))
peta = matplotlib.colormaps["viridis"].copy()
peta.set_bad("white")                                     # belum teramati: putih, bukan 0
im = ax.imshow(np.ma.masked_invalid(lebar.to_numpy() * 100), aspect="auto", cmap=peta)
ax.set_yticks(range(len(lebar)), lebar.index, fontsize=8)
ax.set_xticks(range(lebar.shape[1]), lebar.columns, fontsize=8)
ax.set_xlabel("bulan ke-n sesudah bulan pertama"); ax.set_ylabel("kohort (bulan pesanan selesai pertama)")
fig.colorbar(im, ax=ax, label="retensi (%)")
ax.set_title("Retensi kohort pelanggan (id_entitas); putih = belum teramati")
fig.tight_layout(); fig.savefig(OUT / "05_kohort.png", dpi=110); plt.show()

print("bentuk lebar:", B["lebar_bentuk"], "| sel belum teramati:", B["sel_belum_teramati"],
      "| sel kanan bawah NaN:", B["sel_kanan_bawah_nan"])
lebar.round(3).iloc[:, :7]
```

```python
# TODO 3: retensi bulan ke-1: rata-rata antarkohort vs tertimbang; bulan ke-6: sel kosong dibiarkan vs diisi 0
ke1 = kohort[kohort.bulan_ke.eq(1)]                                      
r1_sederhana = float(ke1.retensi.mean())                                
r1_tertimbang = float(ke1.pelanggan.sum() / ke1.ukuran_kohort.sum())    

ke6 = lebar[6]
r6_kosong = float(ke6.mean())                                        
r6_nol = float(ke6.fillna(0).mean())                                    

B["n_kohort_ke1"], B["r1_sederhana"], B["r1_tertimbang"] = len(ke1), r1_sederhana, r1_tertimbang
B["n_kohort_ke6"], B["r6_kosong"], B["r6_nol"] = int(ke6.notna().sum()), r6_kosong, r6_nol

print(f"bulan ke-1 ({B['n_kohort_ke1']} kohort): rata-rata antarkohort {angka(100 * r1_sederhana, 2)}% | "
      f"tertimbang {angka(100 * r1_tertimbang, 2)}%")
print(f"bulan ke-6 ({B['n_kohort_ke6']} dari {len(lebar)} kohort teramati): sel kosong dibiarkan "
      f"{angka(100 * r6_kosong, 2)}% | sel kosong diisi 0 {angka(100 * r6_nol, 2)}%")
ke1[["kohort", "pelanggan", "ukuran_kohort", "retensi"]].round(4)
```

```python
# TODO 4: ulangi dengan id_pelanggan; bandingkan
kohort_pl = bentuk_kohort(selesai, "id_pelanggan", pesanan.bulan.max())

B["pl_tanpa_kunci"] = int(selesai.id_pelanggan.isna().sum())
B["pl_ukuran_total"] = int(kohort_pl.loc[kohort_pl.bulan_ke.eq(0), "ukuran_kohort"].sum())
assert B["pl_ukuran_total"] == B["n_id_pelanggan"]        # sama dengan jumlah id_pelanggan di B.3

ke1_pl = kohort_pl[kohort_pl.bulan_ke.eq(1)]
B["pl_r1_sederhana"] = float(ke1_pl.retensi.mean())
B["pl_r1_tertimbang"] = float(ke1_pl.pelanggan.sum() / ke1_pl.ukuran_kohort.sum())

# satu entitas bisa punya lebih dari satu id_pelanggan (mis. akun web dan aplikasi)
per_entitas = selesai[selesai.id_entitas.notna()].groupby("id_entitas").id_pelanggan.nunique(dropna=True)
B["entitas_banyak_id"] = int(per_entitas.gt(1).sum())

banding = pd.DataFrame({
    "kunci": ["id_entitas", "id_pelanggan"],
    "ukuran_total": [B["ukuran_total_entitas"], B["pl_ukuran_total"]],
    "retensi_ke1_sederhana": [r1_sederhana, B["pl_r1_sederhana"]],
    "retensi_ke1_tertimbang": [r1_tertimbang, B["pl_r1_tertimbang"]],
})
print(f"id_pelanggan: {B['pl_ukuran_total']} 'pelanggan' vs {B['ukuran_total_entitas']} entitas; "
      f"{B['entitas_banyak_id']} entitas punya lebih dari satu id_pelanggan; "
      f"pembeli tanpa id_pelanggan {B['pl_tanpa_kunci']} pesanan")
banding.round(4)
```

**Jawaban Latihan 6.1** — tulis di `latihan-kohort.md`: perlakuan pembeli tamu, tabel retensi
(beberapa kohort dan beberapa bulan), arti sel kosong, dua angka retensi bulan ke-1 beserta alasannya,
dan perbandingan `id_entitas` dengan `id_pelanggan`.

## Latihan 6.2 — Bolak-balik `melt` dan `pivot`

**Dinilai.** Jawabannya ditulis pada **`dw-module-06/latihan-bolak-balik.md`**.

Transformasi struktural "mengubah bentuk tanpa mengubah makna" (buku ajar Bab 7.2). Buktikan dengan
`DataFrame.equals`, yang menuntut nilai, tipe, indeks, dan urutan yang sama.

1. **Lebar → panjang → lebar.** Dari `pv_omzet` (C.1): `melt`, lalu `pivot`. Apakah `equals` langsung
   `True`? Catat setiap hal yang harus disamakan. Apa yang terjadi bila `melt` dipanggil tanpa
   `reset_index()`?
2. **Panjang → lebar → panjang, tabel berlubang.** Ambil omzet per (provinsi, kategori) **satu bulan**
   dari `sel` (C.3) — bulan yang punya kombinasi kosong. `unstack`, lalu `stack`/`melt` kembali.
   Berapa baris sebelum dan sesudah? Apa yang harus dilakukan agar `equals` kembali `True`, dan
   informasi apa yang berubah bila sel kosong diisi 0?
3. **Tipe.** Lakukan bolak-balik pada metrik `pesanan` (bilangan bulat) dari tabel berlubang yang
   sama. Tipe apa yang kembali, dan mengapa?
4. Simpan `keluaran/bolak_balik_m06.csv`: satu baris per percobaan (`percobaan`, `baris_awal`,
   `baris_akhir`, `equals_langsung`, `equals_setelah_dirapikan`, `yang_disamakan`).

```python
# TODO 1: pv_omzet -> melt -> pivot -> equals?
bolak = []                                               # satu dict per percobaan; dikumpulkan ke CSV di TODO 4
KOLOM_BOLAK = ["percobaan", "baris_awal", "baris_akhir", "equals_langsung", "equals_setelah_dirapikan",
               "yang_disamakan"]


def hal_berbeda(asal, kembali) -> list[str]:
    """Hal-hal yang membuat dua tabel atau Series tidak equals(): bentuk, nama, tipe, urutan, isi."""
    beda = []
    if asal.shape != kembali.shape:
        beda.append(f"bentuk {asal.shape} vs {kembali.shape}")
    if list(asal.index.names) != list(kembali.index.names):
        beda.append(f"nama indeks {list(asal.index.names)} vs {list(kembali.index.names)}")
    if isinstance(asal, pd.DataFrame):
        if asal.columns.name != kembali.columns.name:
            beda.append(f"nama kolom '{asal.columns.name}' vs '{kembali.columns.name}'")
        if not asal.columns.equals(kembali.columns):
            beda.append("isi/urutan kolom")
        tipe_a, tipe_b = asal.dtypes.to_dict(), kembali.dtypes.to_dict()
    else:
        if asal.name != kembali.name:
            beda.append(f"nama Series '{asal.name}' vs '{kembali.name}'")
        tipe_a, tipe_b = str(asal.dtype), str(kembali.dtype)
    if str(tipe_a) != str(tipe_b):
        beda.append(f"tipe {tipe_a} vs {tipe_b}")
    if not asal.index.equals(kembali.index):
        urut = len(asal.index) == len(kembali.index) and set(asal.index) == set(kembali.index)
        beda.append("urutan indeks" if urut else "isi indeks")
    if not beda and not asal.equals(kembali):
        beda.append("nilai")
    return beda


def catat_bolak(nama: str, asal, mentah, rapi) -> dict:
    """Satu baris percobaan: equals langsung, equals setelah dirapikan, dan hal yang harus disamakan."""
    bolak.append({"percobaan": nama, "baris_awal": len(asal), "baris_akhir": len(mentah),
                  "equals_langsung": bool(mentah.equals(asal)),
                  "equals_setelah_dirapikan": bool(rapi.equals(asal)),
                  "yang_disamakan": "; ".join(hal_berbeda(asal, mentah)) or "tidak ada"})
    return bolak[-1]


panjang = pv_omzet.reset_index().melt(id_vars="provinsi_tujuan", var_name="bulan", value_name="omzet")
kembali = panjang.pivot(index="provinsi_tujuan", columns="bulan", values="omzet")

# dirapikan: nama sumbu disamakan dengan asal, lalu urutan baris dan kolom diikuti asal
rapi = (kembali.rename_axis(index=pv_omzet.index.name, columns=pv_omzet.columns.name)
               .reindex(index=pv_omzet.index, columns=pv_omzet.columns))

r1 = catat_bolak("1_lebar_panjang_lebar", pv_omzet, kembali, rapi)
print("equals langsung:", r1["equals_langsung"], "| harus disamakan:", r1["yang_disamakan"])
print("equals setelah dirapikan:", r1["equals_setelah_dirapikan"])

# tanpa reset_index(): indeks provinsi tidak ikut diubah menjadi kolom
tanpa_reset = pv_omzet.melt(var_name="bulan", value_name="omzet")
B["melt_tanpa_reset_kolom"] = list(tanpa_reset.columns)
B["melt_tanpa_reset_baris"] = len(tanpa_reset)
B["melt_tanpa_reset_ada_provinsi"] = "provinsi_tujuan" in tanpa_reset.columns
print("melt tanpa reset_index:", tanpa_reset.shape, list(tanpa_reset.columns),
      "| kolom provinsi ada:", B["melt_tanpa_reset_ada_provinsi"])
tanpa_reset.head(3)
```

```python
# TODO 2: tabel berlubang (satu bulan, provinsi x kategori): unstack -> stack/melt -> equals?
bulan_uji = B["contoh_sel"][2]                              # bulan yang punya kombinasi kosong (C.3)
omzet_bulan = sel.xs(bulan_uji, level="bulan")["omzet"]     # Series dengan indeks (provinsi, kategori)
lebar_b = omzet_bulan.unstack("kategori")                   # sel tanpa transaksi menjadi NaN
print(f"bulan {bulan_uji}: {len(omzet_bulan)} baris sebelum; setelah unstack {lebar_b.shape} = {lebar_b.size} sel; "
      f"sel kosong {int(lebar_b.isna().sum().sum())}")


def ke_panjang(lebar: pd.DataFrame, nilai: str) -> pd.Series:
    """Melt tabel lebar ke panjang, buang sel kosong (NaN), indeks kembali (provinsi, kategori)."""
    return (lebar.reset_index()
                 .melt(id_vars="provinsi", var_name="kategori", value_name=nilai)
                 .dropna(subset=nilai)
                 .set_index(["provinsi", "kategori"])[nilai])


# jalur 1: stack() membuang NaN secara bawaan
kembali_stack = lebar_b.stack()
# jalur 2: melt() tetap menyertakan NaN, harus dibuang sendiri
kembali_melt = (lebar_b.reset_index()
                       .melt(id_vars="provinsi", var_name="kategori", value_name="omzet")
                       .set_index(["provinsi", "kategori"]).omzet)
# dirapikan: NaN dibuang, lalu urutan diikuti asal
kembali_rapi = ke_panjang(lebar_b, "omzet").reindex(omzet_bulan.index)

ra = catat_bolak("2a_berlubang_stack", omzet_bulan, kembali_stack,
                 kembali_stack.reindex(omzet_bulan.index))
rb = catat_bolak("2b_berlubang_melt", omzet_bulan, kembali_melt, kembali_rapi)
print("stack  -> baris", len(kembali_stack), "| equals:", ra["equals_langsung"], "| harus disamakan:", ra["yang_disamakan"])
print("melt   -> baris", len(kembali_melt), "| equals:", rb["equals_langsung"], "| harus disamakan:", rb["yang_disamakan"])
print("melt setelah NaN dibuang dan urutan diikuti -> baris", len(kembali_rapi), "| equals:", rb["equals_setelah_dirapikan"])

# sel kosong diisi 0: NaN tidak lagi dapat dibedakan dari nol
isi_nol = lebar_b.fillna(0).stack()
# omzet tidak pernah 0, jadi nol di sini hanya berarti 'tidak ada transaksi' dan boleh dibuang kembali
isi_nol_rapi = isi_nol[isi_nol.ne(0)].reindex(omzet_bulan.index)
rc = catat_bolak("2c_berlubang_isi_nol", omzet_bulan, isi_nol, isi_nol_rapi)
B["isi_nol_baris"], B["isi_nol_nol"] = len(isi_nol), int(isi_nol.eq(0).sum())
print("isi 0 -> baris", len(isi_nol), "| nol", B["isi_nol_nol"], "| equals:", rc["equals_langsung"])
print("dibuang kembali karena nol: equals setelah dirapikan:", rc["equals_setelah_dirapikan"],
      "(hanya benar karena omzet tidak pernah 0)")
```

```python
# TODO 3: metrik pesanan (int) lewat tabel berlubang: tipe apa yang kembali?
pes_bulan = sel.xs(bulan_uji, level="bulan")["pesanan"]
B["tipe_pesanan_awal"] = str(pes_bulan.dtype)

# jalur float: unstack menambah NaN, numpy int64 tidak dapat menampung NaN sehingga kolom naik ke float64
pes_lebar = pes_bulan.unstack("kategori")
B["tipe_setelah_unstack"] = str(pes_lebar.dtypes.unique()[0])
pes_kembali = ke_panjang(pes_lebar, "pesanan").reindex(pes_bulan.index)
B["tipe_kembali_float"] = str(pes_kembali.dtype)
rf = catat_bolak("3a_pesanan_float", pes_bulan, pes_kembali, pes_kembali.astype("int64"))

# jalur Int64 (nullable): pd.NA menggantikan NaN dan tipe bilangan bulat dipertahankan
pes_lebar_n = pes_bulan.astype("Int64").unstack("kategori")
B["tipe_setelah_unstack_nullable"] = str(pes_lebar_n.dtypes.unique()[0])
pes_kembali_n = ke_panjang(pes_lebar_n, "pesanan").reindex(pes_bulan.index)
B["tipe_kembali_nullable"] = str(pes_kembali_n.dtype)
rn = catat_bolak("3b_pesanan_Int64", pes_bulan, pes_kembali_n, pes_kembali_n.astype("int64"))

print("awal:", B["tipe_pesanan_awal"], "| setelah unstack:", B["tipe_setelah_unstack"],
      "| kembali float:", B["tipe_kembali_float"], "| equals langsung:", rf["equals_langsung"])
print("Int64: setelah unstack:", B["tipe_setelah_unstack_nullable"], "| kembali:", B["tipe_kembali_nullable"],
      "| equals langsung:", rn["equals_langsung"], "| setelah astype int64:", rn["equals_setelah_dirapikan"])
```

```python
# TODO 4: simpan OUT / "bolak_balik_m06.csv"
tabel_bolak = pd.DataFrame(bolak, columns=KOLOM_BOLAK)
assert tabel_bolak.percobaan.is_unique and len(tabel_bolak) == 6
tabel_bolak.to_csv(OUT / "bolak_balik_m06.csv", index=False)
B["bolak_balik"] = tabel_bolak.set_index("percobaan")[["equals_langsung", "equals_setelah_dirapikan"]].to_dict("index")

print(f"tersimpan: {(OUT / 'bolak_balik_m06.csv').name}")
tabel_bolak
```

**Jawaban Latihan 6.2** — tulis di `latihan-bolak-balik.md`: tabel percobaan, daftar hal yang harus
disamakan pada setiap percobaan, dan satu kalimat tentang kapan bolak-balik **tidak** dapat
mengembalikan tabel asal.

## Tugas Individu

**Dinilai (80% nilai modul).** Unggah folder `dw-module-06/` sebagai `dw-module-06.zip` ke tugas
*Tugas Individu — Modul 06*; Pertanyaan Analisis dijawab di formulir tugas.

1. **Dasbor tabel.** Lima tabel ringkas di `keluaran/`, masing-masing dengan butir yang jelas:
   `dasbor_bulanan_m06.csv` (per bulan), `dasbor_provinsi_m06.csv`, `dasbor_kategori_m06.csv`,
   `dasbor_kanal_m06.csv`, dan `dasbor_status_m06.csv` (semua pesanan). Setiap tabel memuat kolom
   kuncinya, `pesanan`, dan `omzet` (tabel status: `total_bayar`), ditambah sekurang-kurangnya dua
   ukuran lain (AOV, pangsa, omzet per hari, banyak pelanggan, porsi ongkir). Susun
   `rekonsiliasi_m06.csv` (`tabel`, `ukuran`, `jumlah_tabel`, `acuan`, `selisih`, `aditif`, `catatan`):
   ukuran yang jumlahnya tidak cocok diberi `aditif = False` dan dijelaskan, tidak disembunyikan.
2. **Tren per kanal.** Omzet mingguan (minggu lengkap) per kanal, tren linear masing-masing, dan
   pertumbuhan relatifnya; simpan `tren_kanal_m06.csv` (`kanal`, `n_minggu`,
   `kemiringan_juta_per_minggu`, `intersep_juta`, `r2`, …) dan `06_tren_kanal.png`.
3. **Periode tidak lengkap.** Simulasikan penarikan data pada 21 Juni 2026 pukul 00.00 WIB: bandingkan
   Juni terhadap Mei dengan omzet bulanan dan dengan omzet per hari, untuk data lengkap dan data
   terpotong, serta tren bulanan dengan dan tanpa bulan tidak lengkap; simpan
   `periode_tidak_lengkap_m06.csv` (`skenario`, `hari_juni`, `omzet_mei`, `omzet_juni`,
   `perubahan_bulanan_persen`, `perubahan_per_hari_persen`, `tren_bulanan_juta`, `tren_bulan_lengkap_juta`).
4. **Log keputusan** sekurang-kurangnya sepuluh baris `K-06-*`: delapan dari Bagian A–D ditambah
   keputusan Anda untuk Latihan 6.1 dan untuk ukuran yang tidak aditif.
5. **`laporan.md`** mengikuti `template-laporan.md` (lihat naskah modul, Tugas Individu).

```python
# TODO 1: lima tabel dasbor dan rekonsiliasi_m06.csv (setiap ukuran dicocokkan dengan pesanan_m06)
def ringkas(sumber: pd.DataFrame, kunci: list[str]) -> pd.DataFrame:
    """Pesanan, omzet, ongkir, pelanggan, pangsa, dan porsi ongkir per kunci."""
    d = (sumber.groupby(kunci)
               .agg(pesanan=("id_pesanan", "nunique"), omzet=("total_bayar", "sum"),
                    ongkir=("ongkir", "sum"), pelanggan=("id_entitas", "nunique"))
               .reset_index())
    d["pangsa_omzet"] = d.omzet / d.omzet.sum()
    d["porsi_ongkir"] = d.ongkir / d.omzet
    return d


def ringkas_pesanan(kunci: list[str]) -> pd.DataFrame:
    """Ringkasan butir pesanan (tabel `selesai`): ditambah median dan AOV."""
    d = ringkas(selesai, kunci)
    med = selesai.groupby(kunci).total_bayar.median().rename("median_pesanan").reset_index()
    d = d.merge(med, on=kunci, how="left", validate="one_to_one")
    d["aov"] = d.omzet / d.pesanan            # rasio: jumlah pembilang / jumlah penyebut
    return d


# 1. per bulan
dasbor_bulanan = ringkas_pesanan(["bulan"])
dasbor_bulanan["hari"] = dasbor_bulanan.bulan.map(lambda x: pd.Period(x).days_in_month)
dasbor_bulanan["omzet_per_hari"] = dasbor_bulanan.omzet / dasbor_bulanan.hari

# 2. per provinsi
dasbor_provinsi = ringkas_pesanan(["provinsi_tujuan"]).rename(columns={"provinsi_tujuan": "provinsi"})

# 3. per kategori: butirnya BARIS pesanan (bs), sebab kategori adalah atribut baris, bukan pesanan
dasbor_kategori = ringkas(bs, ["kategori"])
tambahan = bs.groupby("kategori").agg(baris=("baris_ke", "size"), unit=("jumlah", "sum")).reset_index()
dasbor_kategori = dasbor_kategori.merge(tambahan, on="kategori", how="left", validate="one_to_one")
dasbor_kategori["aov_baris"] = dasbor_kategori.omzet / dasbor_kategori.baris   # AOV per pesanan tidak terdefinisi

# 4. per kanal
dasbor_kanal = ringkas_pesanan(["kanal"])

# 5. per status: SEMUA pesanan (bukan hanya selesai), kolom nilai bernama total_bayar
dasbor_status = (pesanan.groupby("status")
                        .agg(pesanan=("id_pesanan", "size"), total_bayar=("total_bayar", "sum"),
                             ongkir=("ongkir", "sum"))
                        .reset_index())
dasbor_status["aov"] = dasbor_status.total_bayar / dasbor_status.pesanan
dasbor_status["pangsa_total_bayar"] = dasbor_status.total_bayar / dasbor_status.total_bayar.sum()
dasbor_status["pangsa_pesanan"] = dasbor_status.pesanan / dasbor_status.pesanan.sum()
dasbor_status["porsi_ongkir"] = dasbor_status.ongkir / dasbor_status.total_bayar

for nama_, d_ in {"bulanan": dasbor_bulanan, "provinsi": dasbor_provinsi, "kategori": dasbor_kategori,
                  "kanal": dasbor_kanal, "status": dasbor_status}.items():
    d_.to_csv(OUT / f"dasbor_{nama_}_m06.csv", index=False)

# ---- rekonsiliasi: setiap cacah dan jumlah dicocokkan dengan tabel pesanan ----
NAN = float("nan")
ACUAN = {"omzet": float(selesai.total_bayar.sum()), "pesanan": int(len(selesai)),
         "ongkir": float(selesai.ongkir.sum()), "pelanggan": int(selesai.id_entitas.nunique())}
ACUAN["aov"] = ACUAN["omzet"] / ACUAN["pesanan"]
ACUAN_STATUS = {"total_bayar": float(pesanan.total_bayar.sum()), "pesanan": int(len(pesanan)),
                "ongkir": float(pesanan.ongkir.sum())}
ACUAN_STATUS["aov"] = ACUAN_STATUS["total_bayar"] / ACUAN_STATUS["pesanan"]

baris_rekon = []


def tambah(tabel, ukuran, jumlah, acuan, aditif, catatan):
    selisih = NAN if pd.isna(jumlah) else jumlah - acuan
    baris_rekon.append({"tabel": tabel, "ukuran": ukuran, "jumlah_tabel": jumlah, "acuan": acuan,
                        "selisih": selisih, "aditif": aditif, "catatan": catatan})


for nama_, d_ in {"bulanan": dasbor_bulanan, "provinsi": dasbor_provinsi,
                  "kategori": dasbor_kategori, "kanal": dasbor_kanal}.items():
    tambah(nama_, "omzet", float(d_.omzet.sum()), ACUAN["omzet"], True,
           "jumlah omzet cocok dengan pesanan selesai")
    if nama_ == "kategori":
        tambah(nama_, "pesanan", int(d_.pesanan.sum()), ACUAN["pesanan"], False,
               f"tak aditif lintas kategori: pesanan multi-kategori dihitung di tiap kategorinya "
               f"({int(d_.pesanan.sum())} vs {ACUAN['pesanan']})")
        tambah(nama_, "baris", int(d_.baris.sum()), int(len(bs)), True,
               "baris pesanan selesai; kategori kosong diberi label 'Tidak dikenal'")
    else:
        tambah(nama_, "pesanan", int(d_.pesanan.sum()), ACUAN["pesanan"], True,
               "aditif per bulan, provinsi, dan kanal")
    tambah(nama_, "ongkir", float(d_.ongkir.sum()), ACUAN["ongkir"], True,
           "ongkir berbutir baris dan dijumlah; sudah termuat dalam omzet")
    tambah(nama_, "pelanggan", int(d_.pelanggan.sum()), ACUAN["pelanggan"], False,
           f"unique count tidak aditif: entitas yang sama muncul di beberapa kelompok "
           f"(jumlah {int(d_.pelanggan.sum())} vs {ACUAN['pelanggan']} entitas; pembeli tamu tidak terhitung)")
    tambah(nama_, "aov", NAN, ACUAN["aov"], False,
           "rasio: dihitung ulang dari jumlah pembilang/penyebut, tidak dijumlah")

tambah("status", "total_bayar", float(dasbor_status.total_bayar.sum()), ACUAN_STATUS["total_bayar"], True,
       "semua status pesanan, dicocokkan dengan total_bayar seluruh pesanan")
tambah("status", "pesanan", int(dasbor_status.pesanan.sum()), ACUAN_STATUS["pesanan"], True,
       "semua status pesanan, dicocokkan dengan jumlah seluruh pesanan")
tambah("status", "ongkir", float(dasbor_status.ongkir.sum()), ACUAN_STATUS["ongkir"], True,
       "semua status pesanan")
tambah("status", "aov", NAN, ACUAN_STATUS["aov"], False,
       "rasio: dihitung ulang dari jumlah pembilang/penyebut")

rekonsiliasi = pd.DataFrame(baris_rekon)
rekonsiliasi.to_csv(OUT / "rekonsiliasi_m06.csv", index=False)

# uji: yang berstatus aditif harus cocok; yang tidak cocok wajib punya sebab tertulis
assert rekonsiliasi.loc[rekonsiliasi.aditif, "selisih"].abs().max() < 1
assert rekonsiliasi.loc[~rekonsiliasi.aditif, "catatan"].str.len().gt(0).all()
assert dasbor_kategori.pesanan.sum() > ACUAN["pesanan"]                     # 18583 > 12985
assert dasbor_status.pesanan.sum() == len(pesanan) and len(rekonsiliasi) == 25
rekonsiliasi.round(2)
```

```python
# TODO 2: tren per kanal pada minggu lengkap -> tren_kanal_m06.csv, 06_tren_kanal.png
# rentang hari seragam untuk semua kanal, agar minggu lengkap dihitung dari kalender yang sama
hari_kalender = pd.date_range(selesai.waktu_wib.min().normalize(),
                              selesai.waktu_wib.max().normalize(), freq="D")
hari_kalender_df = pd.DataFrame(index=hari_kalender)
minggu_kalender = hari_kalender_df.resample("W-MON", label="left", closed="left").size()   # banyak hari per minggu

mingguan_kanal = {}
hasil_tren = []
for kanal_nama, d in selesai.groupby("kanal"):
    deret_k = (d.set_index("waktu_wib").sort_index().total_bayar
                .resample("W-MON", label="left", closed="left").agg(["sum", "count"]))
    deret_k = deret_k.reindex(minggu_kalender.index, fill_value=0)       # minggu tanpa pesanan dihitung nol
    deret_k["hari"] = minggu_kalender
    lengkap = deret_k[deret_k.hari.eq(7)]
    if len(lengkap) < 3:
        print(f"{kanal_nama}: hanya {len(lengkap)} minggu lengkap, tren dilewati")
        continue
    mingguan_kanal[kanal_nama] = lengkap
    y_k = lengkap["sum"] / 1e6
    t_k = tren(y_k)
    hasil_tren.append({"kanal": kanal_nama, "n_minggu": t_k["n"],
                       "kemiringan_juta_per_minggu": t_k["kemiringan"],
                       "intersep_juta": t_k["intersep"], "r2": t_k["r2"],
                       "pertumbuhan_relatif_persen_per_minggu":
                           100 * t_k["kemiringan"] / float(y_k.mean())})

tren_kanal = pd.DataFrame(hasil_tren)
tren_kanal.to_csv(OUT / "tren_kanal_m06.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 3.8))
for kanal_nama, d in mingguan_kanal.items():
    ax.plot(d.index, d["sum"] / 1e6, marker="o", ms=2, lw=1, label=kanal_nama)
ax.set_ylabel("omzet mingguan (juta rupiah)"); ax.legend()
ax.set_title("Omzet mingguan per kanal (minggu lengkap)")
fig.tight_layout(); fig.savefig(OUT / "06_tren_kanal.png", dpi=110); plt.show()
tren_kanal
```

```python
# ln(omzet) = ln(pesanan) + ln(AOV); kemiringan OLS linear, sehingga kedua sumbangan menjumlah persis.
baris_dek = []
for kanal_nama, d in mingguan_kanal.items():
    pes_m = d["count"].astype(float)
    om_m = d["sum"].astype(float)
    aov_m = om_m / pes_m
    t_pes, t_aov = tren(pes_m), tren(aov_m / 1e3)
    g_om, g_pes, g_aov = (100 * tren(np.log(v))["kemiringan"] for v in (om_m, pes_m, aov_m))
    assert np.isclose(g_om, g_pes + g_aov)
    baris_dek.append({"kanal": kanal_nama,
                      "kemiringan_pesanan_per_minggu": t_pes["kemiringan"], "r2_pesanan": t_pes["r2"],
                      "kemiringan_aov_ribu_per_minggu": t_aov["kemiringan"], "r2_aov": t_aov["r2"],
                      "tumbuh_log_omzet_persen": g_om, "tumbuh_log_pesanan_persen": g_pes,
                      "tumbuh_log_aov_persen": g_aov, "porsi_dari_pesanan_persen": 100 * g_pes / g_om})
dekomposisi = pd.DataFrame(baris_dek)
dekomposisi.to_csv(OUT / "tren_kanal_dekomposisi_m06.csv", index=False)

# hubungan dengan Bagian D: regresi linear, sehingga kemiringan dan intersep kanal menjumlah ke total
assert np.isclose(tren_kanal.kemiringan_juta_per_minggu.sum(), B["tren_lengkap"]["kemiringan"])
assert np.isclose(tren_kanal.intersep_juta.sum(), B["tren_lengkap"]["intersep"])
print(f"jumlah kemiringan kanal {tren_kanal.kemiringan_juta_per_minggu.sum():.4f} "
      f"= kemiringan Bagian D {B['tren_lengkap']['kemiringan']:.4f}")
dekomposisi.round(3)
```

```python
# TODO 3: simulasi penarikan data 21 Juni 2026 -> periode_tidak_lengkap_m06.csv
TANGGAL_TARIK = pd.Timestamp("2026-06-21 00:00:00")        # WIB, sama dengan waktu_wib (naif)


def ukur_periode(d: pd.DataFrame, skenario: str) -> dict:
    """Omzet Mei dan Juni, perubahan bulanan dan per hari, serta tren bulanan dengan dan tanpa bulan tidak lengkap."""
    per_bulan = d.groupby("bulan").total_bayar.sum()
    hari_per_bulan = d.groupby("bulan").waktu_wib.apply(lambda s: s.dt.normalize().nunique())
    lengkap = pd.Series({b_: hari_per_bulan[b_] == pd.Period(b_).days_in_month for b_ in per_bulan.index})

    hari_juni, hari_mei = int(hari_per_bulan["2026-06"]), int(hari_per_bulan["2026-05"])
    omzet_mei, omzet_juni = float(per_bulan["2026-05"]), float(per_bulan["2026-06"])
    per_hari_mei, per_hari_juni = omzet_mei / hari_mei, omzet_juni / hari_juni

    t_dengan = tren(per_bulan / 1e6)                 # semua bulan yang ada, termasuk bulan tidak lengkap
    t_tanpa = tren(per_bulan[lengkap] / 1e6)         # hanya bulan yang seluruh harinya teramati
    return {"skenario": skenario, "hari_juni": hari_juni, "omzet_mei": omzet_mei, "omzet_juni": omzet_juni,
            "perubahan_bulanan_persen": 100 * (omzet_juni / omzet_mei - 1),
            "perubahan_per_hari_persen": 100 * (per_hari_juni / per_hari_mei - 1),
            "tren_bulanan_juta": t_dengan["kemiringan"],
            "tren_bulan_lengkap_juta": t_tanpa["kemiringan"]}


data_lengkap = selesai.copy()
data_terpotong = selesai[selesai.waktu_wib < TANGGAL_TARIK].copy()
hasil_periode = pd.DataFrame([ukur_periode(data_lengkap, "lengkap"),
                              ukur_periode(data_terpotong, "terpotong_21_juni")])
assert hasil_periode.loc[0, "tren_bulanan_juta"] == hasil_periode.loc[0, "tren_bulan_lengkap_juta"]   # Juni utuh
assert hasil_periode.loc[1, "tren_bulanan_juta"] != hasil_periode.loc[1, "tren_bulan_lengkap_juta"]   # Juni terpotong
assert hasil_periode.loc[1, "hari_juni"] == 20
hasil_periode.to_csv(OUT / "periode_tidak_lengkap_m06.csv", index=False)
hasil_periode.round(3)
```

```python
from scipy import stats

y_ = y_lengkap.to_numpy(); n_ = len(y_); x_ = np.arange(n_)
s_ = B["sd_sisa"]                                          # simpangan baku sisaan, ddof=2
sxx = float(((x_ - x_.mean()) ** 2).sum())
tkrit = float(stats.t.ppf(0.975, n_ - 2))
x0 = n_ - 1 + 52
ramal52 = t_lengkap["intersep"] + t_lengkap["kemiringan"] * x0
assert np.isclose(ramal52, B["ramal_52"])

se_miring = s_ / np.sqrt(sxx)
se_garis = s_ * np.sqrt(1 / n_ + (x0 - x_.mean()) ** 2 / sxx)
se_prediksi = s_ * np.sqrt(1 + 1 / n_ + (x0 - x_.mean()) ** 2 / sxx)
B["ci_miring"] = (t_lengkap["kemiringan"] - tkrit * se_miring, t_lengkap["kemiringan"] + tkrit * se_miring)
B["ci_garis52"] = (ramal52 - tkrit * se_garis, ramal52 + tkrit * se_garis)
B["pi_52"] = (ramal52 - tkrit * se_prediksi, ramal52 + tkrit * se_prediksi)

print(f"ramalan minggu ke-52: {angka(ramal52)} juta | sd sisaan {angka(s_)} | R2 {angka(t_lengkap['r2'], 3)}")
print(f"CI 95% kemiringan: {angka(B['ci_miring'][0], 3)} s.d. {angka(B['ci_miring'][1], 3)} juta/minggu")
print(f"CI 95% garis di minggu ke-52: {angka(B['ci_garis52'][0])} s.d. {angka(B['ci_garis52'][1])} juta")
print(f"selang prediksi 95% satu minggu: {angka(B['pi_52'][0])} s.d. {angka(B['pi_52'][1])} juta")
print(f"uji mundur: MAE {angka(B['uji']['mae'], 2)} juta ({angka(B['uji']['mape'])}%) "
      f"vs naif {angka(B['uji']['mae_naif'], 2)} ({angka(B['uji']['mape_naif'])}%)")
```

```python
# TODO 4: catat_keputusan([...]) untuk keputusan Latihan dan Tugas (K-06-009 dan seterusnya)
lp, tp = hasil_periode.iloc[0], hasil_periode.iloc[1]
omz_dibuang = float(data_lengkap.total_bayar.sum() - data_terpotong.total_bayar.sum())
n_false = int((~tabel_bolak.equals_langsung).sum())
dek = "; ".join(f"{r.kanal}: omzet {angka(r.tumbuh_log_omzet_persen, 2)}%/minggu = pesanan {angka(r.tumbuh_log_pesanan_persen, 2)}% "
                f"+ AOV {angka(r.tumbuh_log_aov_persen, 2)}% ({angka(r.porsi_dari_pesanan_persen)}% dari pesanan)"
                for r in dekomposisi.itertuples())

log = catat_keputusan([
    {"id": "K-06-009", "modul": 6, "sumber_kolom": "pesanan_m06.waktu_wib; selesai",
     "temuan": "pelanggan dihitung dengan id_entitas; pembeli tamu tidak punya kunci kunjungan ulang",
     "bukti": f"{B['kohort_tamu']} pesanan selesai tamu ({juta(B['kohort_tamu_rp'])}) dikeluarkan dari kohort",
     "tindakan": "pembeli tamu dikeluarkan dari analisis kohort dan retensi; tetap dihitung pada omzet",
     "alasan": "tanpa id_entitas tidak ada cara mengenali kunjungan ulang",
     "baris_terdampak": B["kohort_tamu"], "id_anomali": "-"},
    {"id": "K-06-010", "modul": 6, "sumber_kolom": "kohort (Latihan 6.1)",
     "temuan": "retensi bulan ke-1 sederhana dan tertimbang berbeda",
     "bukti": f"sederhana {angka(100 * B['r1_sederhana'], 2)}% vs tertimbang {angka(100 * B['r1_tertimbang'], 2)}%",
     "tindakan": "laporkan retensi tertimbang; sederhana hanya sebagai pembanding",
     "alasan": "kohort besar harus berbobot lebih besar; rata-rata sederhana memberi bobot sama",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-011", "modul": 6, "sumber_kolom": "kohort (Latihan 6.1)",
     "temuan": "sel retensi bulan ke-6 kosong untuk kohort yang belum cukup tua",
     "bukti": f"dibiarkan {angka(100 * B['r6_kosong'], 2)}% vs diisi 0 {angka(100 * B['r6_nol'], 2)}%",
     "tindakan": "sel kosong dibiarkan NaN, tidak diisi 0",
     "alasan": "belum teramati bukan berarti nol kunjungan",
     "baris_terdampak": B["sel_belum_teramati"], "id_anomali": "-"},
    {"id": "K-06-012", "modul": 6, "sumber_kolom": "id_pelanggan vs id_entitas (Latihan 6.1)",
     "temuan": "id_pelanggan melebihkan jumlah pelanggan karena satu entitas punya beberapa akun",
     "bukti": (f"{B['pl_ukuran_total']} id_pelanggan vs {B['ukuran_total_entitas']} entitas; "
               f"{B['entitas_banyak_id']} entitas punya lebih dari satu id; retensi bulan ke-1 tertimbang "
               f"{angka(100 * B['pl_r1_tertimbang'], 2)}% vs {angka(100 * B['r1_tertimbang'], 2)}%"),
     "tindakan": "analisis pelanggan memakai id_entitas",
     "alasan": "satu orang yang memesan lewat web dan aplikasi dihitung dua kali",
     "baris_terdampak": B["entitas_banyak_id"], "id_anomali": "-"},
    {"id": "K-06-013", "modul": 6, "sumber_kolom": "tabel bolak-balik (Latihan 6.2)",
     "temuan": "bolak-balik tidak selalu mengembalikan tabel asal",
     "bukti": (f"{n_false} dari {len(tabel_bolak)} percobaan equals langsung False; "
               f"{int(tabel_bolak.equals_setelah_dirapikan.sum())} dari {len(tabel_bolak)} True setelah dirapikan; "
               f"penyebab: baris NaN hilang ({B['isi_nol_baris']} vs 70 baris), nama Series, urutan indeks, "
               f"tipe int64 menjadi {B['tipe_setelah_unstack']}"),
     "tindakan": "perbandingan memakai tabel yang dirapikan (nama, urutan, tipe) sebelum equals; bilangan bulat memakai Int64",
     "alasan": "equals menuntut bentuk, tipe, dan urutan yang sama persis; sel kosong yang dibuang tidak kembali sendiri",
     "baris_terdampak": n_false, "id_anomali": "-"},
    {"id": "K-06-014", "modul": 6, "sumber_kolom": "dasbor_*_m06.csv: aov dan median_pesanan",
     "temuan": "AOV dan median tidak aditif lintas kelompok",
     "bukti": (f"AOV provinsi {rp(dasbor_provinsi.aov.min())} sampai {rp(dasbor_provinsi.aov.max())}; rata-rata sederhana "
               f"{rp(B['rata_dari_rata'])} vs AOV {rp(B['aov'])}; median pesanan {rp(B['median_pesanan'])}"),
     "tindakan": "aditif = False pada rekonsiliasi; AOV dihitung ulang dari jumlah omzet / jumlah pesanan per kelompok",
     "alasan": "rata-rata dari rata-rata memberi bobot sama pada kelompok kecil dan besar; median tidak dapat dijumlah",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-015", "modul": 6, "sumber_kolom": "dasbor_kategori_m06.csv: pesanan",
     "temuan": "jumlah pesanan lintas kategori melebihi jumlah pesanan sebenarnya",
     "bukti": (f"dijumlah lintas kategori {int(dasbor_kategori.pesanan.sum())} vs {ACUAN['pesanan']} pesanan selesai; "
               f"omzet tetap cocok {juta(dasbor_kategori.omzet.sum())}"),
     "tindakan": "tabel kategori dihitung pada butir baris; pesanan diberi aditif = False; AOV per pesanan diganti aov_baris",
     "alasan": "pesanan multi-kategori dihitung di setiap kategorinya",
     "baris_terdampak": int(dasbor_kategori.pesanan.sum()) - ACUAN["pesanan"], "id_anomali": "-"},
    {"id": "K-06-016", "modul": 6, "sumber_kolom": "pesanan_m06.waktu_wib (Tugas 3)",
     "temuan": "data hanya sampai 30 Juni 2026; penarikan 21 Juni memotong pesanan Juni",
     "bukti": (f"terpotong {len(data_terpotong)} dari {len(data_lengkap)} pesanan; omzet yang tidak terambil "
               f"{juta(omz_dibuang)}; Juni {int(tp.hari_juni)} dari 30 hari"),
     "tindakan": "data terpotong = waktu_wib < 2026-06-21 00:00 WIB; Mei-Juni dibandingkan per bulan dan per hari",
     "alasan": "simulasi meniru data yang ditarik sebelum bulan selesai",
     "baris_terdampak": int(len(data_lengkap) - len(data_terpotong)), "id_anomali": "-"},
    {"id": "K-06-017", "modul": 6, "sumber_kolom": "tren_kanal_m06.csv",
     "temuan": "kanal hanya app dan web; kemiringan kanal menjumlah ke kemiringan total",
     "bukti": (f"pesanan selesai {B['pesanan_per_kanal']}; kemiringan app {angka(tren_kanal.kemiringan_juta_per_minggu[0], 4)} + "
               f"web {angka(tren_kanal.kemiringan_juta_per_minggu[1], 4)} = {angka(tren_kanal.kemiringan_juta_per_minggu.sum(), 4)} "
               f"= Bagian D {angka(t_lengkap['kemiringan'], 4)} juta/minggu"),
     "tindakan": "tren per kanal pada minggu lengkap dari kalender yang sama; minggu tanpa pesanan dihitung nol",
     "alasan": "regresi linear dengan sumbu waktu yang sama bersifat aditif; kalender berbeda membuat jumlahnya tidak cocok",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-018", "modul": 6, "sumber_kolom": "periode_tidak_lengkap_m06.csv: tren_bulanan_juta",
     "temuan": "bulan Juni tidak lengkap mengubah tren bulanan",
     "bukti": (f"Juni vs Mei: lengkap {angka(lp.perubahan_bulanan_persen)}% (per hari {angka(lp.perubahan_per_hari_persen)}%), "
               f"terpotong {angka(tp.perubahan_bulanan_persen)}% (per hari {angka(tp.perubahan_per_hari_persen)}%); "
               f"tren bulanan terpotong {angka(tp.tren_bulanan_juta, 2)} dengan Juni vs {angka(tp.tren_bulan_lengkap_juta, 2)} "
               f"tanpa Juni (lengkap {angka(lp.tren_bulanan_juta, 2)}) juta/bulan"),
     "tindakan": "tren bulanan dilaporkan dua kali, dengan dan tanpa bulan tidak lengkap; pembanding memakai omzet per hari",
     "alasan": "bulan tidak lengkap menarik garis tren ke bawah dan tampak seperti penurunan penjualan",
     "baris_terdampak": int(tp.hari_juni), "id_anomali": "-"},
    {"id": "K-06-019", "modul": 6, "sumber_kolom": "dasbor_bulanan_m06.csv: omzet_per_hari",
     "temuan": "omzet bulanan tidak sebanding karena jumlah hari berbeda",
     "bukti": (f"Feb 2026 vs Jan 2026: omzet {angka(B['mom_feb'][0])}%, omzet per hari {angka(B['mom_feb'][1])}%; "
               f"{len(B['peringkat_berubah'])} dari 18 bulan berubah peringkat bila diukur per hari"),
     "tindakan": "perbandingan bulanan memakai omzet per hari di samping omzet total",
     "alasan": "bulan dengan hari lebih sedikit terlihat turun secara semu",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-020", "modul": 6, "sumber_kolom": "dasbor_*_m06.csv: pelanggan",
     "temuan": "jumlah pelanggan per kelompok tidak aditif",
     "bukti": (f"dijumlah lintas provinsi {int(dasbor_provinsi.pelanggan.sum())}, lintas kanal {int(dasbor_kanal.pelanggan.sum())}, "
               f"lintas bulan {int(dasbor_bulanan.pelanggan.sum())} vs {ACUAN['pelanggan']} entitas"),
     "tindakan": "kolom pelanggan tidak dijumlah lintas kelompok; aditif = False pada rekonsiliasi",
     "alasan": "unique count: pelanggan yang sama muncul di beberapa provinsi, kanal, dan bulan",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-021", "modul": 6, "sumber_kolom": "dasbor_status_m06.csv: total_bayar",
     "temuan": "tabel status memuat semua pesanan, sehingga total_bayar bukan omzet",
     "bukti": (f"{len(pesanan)} pesanan, total_bayar {juta(dasbor_status.total_bayar.sum())} vs omzet selesai "
               f"{juta(OMZET)} ({angka(B['inflasi_status_persen'])}% lebih besar)"),
     "tindakan": "kolom diberi nama total_bayar, bukan omzet; direkonsiliasi terhadap seluruh pesanan, bukan pesanan selesai",
     "alasan": "pesanan dibatalkan, dikembalikan, dan diproses ikut tampil agar porsinya terlihat, tanpa disebut pendapatan",
     "baris_terdampak": len(pesanan) - N_SELESAI, "id_anomali": "-"},
    {"id": "K-06-022", "modul": 6, "sumber_kolom": "tren_kanal_dekomposisi_m06.csv",
     "temuan": "pertumbuhan omzet kanal dapat diurai menjadi banyak pesanan dan nilai per pesanan",
     "bukti": dek,
     "tindakan": "dekomposisi pada skala log: tumbuh omzet = tumbuh pesanan + tumbuh AOV, diperiksa dengan assert",
     "alasan": "kemiringan omzet saja tidak menunjukkan apakah pertumbuhan berasal dari volume atau nilai",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-06-023", "modul": 6, "sumber_kolom": "tren_m06.csv: ekstrapolasi 52 minggu",
     "temuan": "ekstrapolasi garis tren harus disajikan dengan selang, bukan satu angka",
     "bukti": (f"minggu ke-52 {angka(ramal52)} juta (garis kini {angka(B['akhir_garis'])}); selang prediksi 95% "
               f"{angka(B['pi_52'][0])} s.d. {angka(B['pi_52'][1])}; sd sisaan {angka(B['sd_sisa'])}; R2 {angka(t_lengkap['r2'], 3)}; "
               f"uji mundur MAPE {angka(B['uji']['mape'])}% vs naif {angka(B['uji']['mape_naif'])}%"),
     "tindakan": "angka target dilaporkan sebagai skenario dengan rentang dan asumsi, bukan ramalan pasti",
     "alasan": "18 bulan data tidak memisahkan musim tahunan dari tren; garis lurus tidak tahu kapasitas, promosi, atau pesaing",
     "baris_terdampak": 0, "id_anomali": "-"},
])
assert log.id.str.startswith("K-06").sum() >= 10
log[log.id.str.startswith("K-06")][["id", "sumber_kolom", "baris_terdampak", "id_anomali"]]
```

```python
import pandas as pd
print(pd.__version__)
import sys
print(sys.version)
```

```python
log = pd.read_csv(ROOT / "log-keputusan.csv", dtype=str, keep_default_na=False)
print(log.loc[log.id == "K-06-009", ["tindakan"]].to_string())
```
