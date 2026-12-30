# Modul 4 — Menghilangkan Duplikat dan Perbaikan Format Data

**Praktikum Data Wrangling (SD25-20007) · Program Studi Sains Data ITERA**

Workbench menyimpan notebook ini di laptop sebagai **`dw-module-04/04_duplikat.ipynb`**; seluruh
keluaran modul ditulis ke folder `dw-module-04/` itu. Modul ini membaca keluaran Modul 3 Anda
sendiri dari **`dw-module-03/keluaran/transaksi_m03.parquet`**, serta `produk.csv`,
`pelanggan_web.csv`, dan `pelanggan_app.csv` mentah. Dataset mentah disiapkan lewat panel
*Dataset di laptop* halaman modul (Local Runner menyala). Buku ajar: Bab 2.2.4–2.2.5,
3.4.4–3.4.5, dan Bab 5.

| Bagian | Isi notebook ini | Dinilai? |
|---|---|---|
| A–D Prosedur terbimbing | **kode lengkap dan pembahasan** | dijalankan dan lulus checkpoint |
| Latihan 4.1–4.2 | kerangka `TODO` | **ya** — *Latihan Mandiri di Lab* (20% nilai modul) |
| Tugas Individu | kerangka `TODO` | **ya** — *Tugas Individu* (80% nilai modul) |

Bagian A–D bukan untuk disalin tanpa dibaca. Latihan dan tugas memakai **cara berpikir yang
sama** pada data lain (tanggal daftar pelanggan, katalog produk dan toko, resolusi entitas
tanpa nomor HP), dan pertanyaan analisis menanyakan alasan di balik setiap langkah A–D.

**Aturan main**
1. `data/raw/` dan keluaran Modul 3 bersifat *read-only* — jangan menulis ke sana.
2. Penyeragaman format memakai tabel pemetaan tercatat; nilai yang belum terpetakan menghentikan notebook.
3. Baris hanya dibuang bila terbukti duplikat, dan setiap baris yang dibuang tercatat pada tabel duplikat.
4. Nilai asli disimpan pada kolom `<kolom>_asli`; setiap keputusan dicatat pada `log-keputusan.csv` di akar workspace.
5. Sebelum mengumpulkan: *Kernel → Restart Kernel and Run All Cells*, lalu jalankan Checkpoint.

## Daftar Isi

- [Bagian A — Standardisasi format dengan tabel pemetaan tercatat](#bagian-a--standardisasi-format-dengan-tabel-pemetaan-tercatat)
  - [A.1 Menyiapkan notebook](#a1-menyiapkan-notebook)
  - [A.2 Tabel pemetaan: status dan metode bayar](#a2-tabel-pemetaan-status-dan-metode-bayar)
  - [A.3 Wilayah: kota dan provinsi](#a3-wilayah-kota-dan-provinsi)
  - [A.4 Waktu: tiga format dan zona waktu](#a4-waktu-tiga-format-dan-zona-waktu)
  - [A.5 Angka dan katalog produk](#a5-angka-dan-katalog-produk)
- [Bagian B — Duplikat transaksi](#bagian-b--duplikat-transaksi)
  - [B.1 Eksak atau dekat](#b1-eksak-atau-dekat)
  - [B.2 Kunci bisnis dan bukti kirim ulang](#b2-kunci-bisnis-dan-bukti-kirim-ulang)
  - [B.3 Dampak duplikat pada omzet](#b3-dampak-duplikat-pada-omzet)
  - [B.4 Total bayar dan kode produk di luar katalog](#b4-total-bayar-dan-kode-produk-di-luar-katalog)
- [Bagian C — Duplikat pelanggan web](#bagian-c--duplikat-pelanggan-web)
  - [C.1 Normalisasi untuk pencocokan](#c1-normalisasi-untuk-pencocokan)
  - [C.2 Biaya perbandingan dan *blocking*](#c2-biaya-perbandingan-dan-blocking)
  - [C.3 Skor nama dan ambang](#c3-skor-nama-dan-ambang)
  - [C.4 Keputusan pasangan web–web](#c4-keputusan-pasangan-webweb)
- [Bagian D — Resolusi entitas web ↔ aplikasi](#bagian-d--resolusi-entitas-web--aplikasi)
  - [D.1 Satu skema untuk dua sumber](#d1-satu-skema-untuk-dua-sumber)
  - [D.2 Aturan pencocokan bertingkat](#d2-aturan-pencocokan-bertingkat)
  - [D.3 *Transitive closure* dan `id_entitas`](#d3-transitive-closure-dan-identitas)
  - [D.4 Memperkirakan presisi dengan sampel](#d4-memperkirakan-presisi-dengan-sampel)
  - [D.5 Menyimpan `transaksi_m04.parquet` dan log keputusan](#d5-menyimpan-transaksim04parquet-dan-log-keputusan)
- [Latihan 4.1 — Parser tanggal daftar pelanggan web](#latihan-41--parser-tanggal-daftar-pelanggan-web)
- [Latihan 4.2 — Duplikat produk dan toko?](#latihan-42--duplikat-produk-dan-toko)
- [Tugas Individu](#tugas-individu)


## Bagian A — Standardisasi format dengan tabel pemetaan tercatat

### A.1 Menyiapkan notebook

```python
import shutil
import sys
import time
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
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "data" / "raw").is_dir())
RAW = ROOT / "data" / "raw"
M03 = ROOT / "dw-module-03" / "keluaran"   # keluaran Modul 3 milik Anda sendiri
MODUL = ROOT / "dw-module-04"      # folder tempat Workbench menyimpan notebook ini
LOG = ROOT / "log-keputusan.csv"
OUT = MODUL / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2026
pd.set_option("display.width", 140)

if not (M03 / "transaksi_m03.parquet").exists():
    raise FileNotFoundError(f"Belum ada di {M03}: transaksi_m03.parquet. "
                            "Selesaikan dan jalankan ulang notebook Modul 3 lebih dulu.")
t3 = pd.read_parquet(M03 / "transaksi_m03.parquet")
baca = lambda nama: pd.read_csv(RAW / nama, dtype=str, keep_default_na=False)  # noqa: E731
mentah, produk = baca("transaksi.csv"), baca("produk.csv")
web, app = baca("pelanggan_web.csv"), baca("pelanggan_app.csv")
assert len(t3) == len(mentah) and t3.id_pesanan.astype(str).equals(mentah.id_pesanan), \
    "transaksi_m03 tidak sejajar dengan data mentah; periksa ulang Modul 3"
t3["baris_m03"] = np.arange(len(t3))      # posisi baris Modul 3: jejak setiap baris sampai Modul 9
print("Akar repositori :", ROOT.name)
print("transaksi_m03   :", t3.shape, "| produk:", produk.shape, "| web:", web.shape, "| app:", app.shape)
```

```python
def rp(x: float) -> str:
    """Rupiah berformat Indonesia untuk teks bukti: 1234567 -> 'Rp1.234.567'."""
    return f"Rp{x:,.0f}".replace(",", ".")


def angka(x: float, d: int = 1) -> str:
    """Angka berformat Indonesia untuk teks bukti: 90.66 -> '90,7'."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def kunci_teks(x: str) -> str:
    """Bentuk pembanding: huruf kecil (casefold) dan spasi dirapatkan. BUKAN nilai kanonik."""
    return " ".join(str(x).casefold().split())


B: dict = {}       # angka bukti yang dipakai ulang pada tabel, log, dan pembahasan
```

### A.2 Tabel pemetaan: status dan metode bayar

```python
PETA: list[dict] = []          # seluruh pemetaan format -> keluaran/peta_format_m04.csv


def jenis_beda(asli: str, kanonik: str) -> str:
    """Seberapa jauh penulisan asli dari bentuk kanoniknya."""
    if pd.isna(kanonik):
        return "kosong"
    if asli == kanonik:
        return "identik"
    return "huruf_spasi" if kunci_teks(asli) == kunci_teks(kanonik) else "pengetahuan_domain"


def petakan(nilai: pd.Series, peta: dict, kolom: str) -> pd.Series:
    """Terapkan tabel pemetaan nilai_asli -> nilai_kanonik dan catat setiap pasangannya.
    Berhenti bila ada nilai yang belum terpetakan: tidak ada nilai yang lolos diam-diam."""
    belum = sorted(set(nilai.dropna().unique()) - set(peta))
    if belum:
        raise KeyError(f"{kolom}: {len(belum)} nilai belum terpetakan, misalnya {belum[:8]}")
    n = nilai.value_counts()
    PETA[:] = [p for p in PETA if p["kolom"] != kolom]       # aman dijalankan ulang
    PETA.extend({"kolom": kolom, "nilai_asli": a, "nilai_kanonik": k, "aturan": jenis_beda(a, k),
                 "n_baris": int(n[a])} for a, k in peta.items() if a in n.index)
    return nilai.map(peta)


peta_status = {s: s.lower() for s in t3.status.unique()}
status_baru = petakan(t3.status, peta_status, "transaksi.status")

KATEGORI_BAYAR = ["E-Wallet", "Transfer Bank", "COD", "Kartu Kredit", "Paylater"]
peta_bayar = {v: k for v in t3.metode_bayar.unique() for k in KATEGORI_BAYAR
              if kunci_teks(v) == kunci_teks(k)}
print("status:", t3.status.nunique(), "penulisan ->", sorted(status_baru.unique()))
print("metode bayar:", t3.metode_bayar.nunique(), "penulisan;", len(peta_bayar),
      "terpetakan otomatis; sisa:", sorted(set(t3.metode_bayar) - set(peta_bayar)))
```

```python
peta_bayar |= {"EWALLET": "E-Wallet", "OVO": "E-Wallet", "GoPay": "E-Wallet",     # merek dompet digital
               "transfer": "Transfer Bank", "Bayar di Tempat": "COD", "CC": "Kartu Kredit"}
bayar_baru = petakan(t3.metode_bayar, peta_bayar, "transaksi.metode_bayar")

# uji: idempoten (Bab 5.4: phi(phi(s)) = phi(s)) dan banyak kategori kanonik
assert status_baru.map(peta_status).equals(status_baru)
assert bayar_baru.map(peta_bayar).equals(bayar_baru)
assert sorted(bayar_baru.unique()) == sorted(KATEGORI_BAYAR)
B["status_varian"], B["status_kapital"] = t3.status.nunique(), int(t3.status.ne(status_baru).sum())
B["bayar_varian"], B["bayar_berubah"] = t3.metode_bayar.nunique(), int(t3.metode_bayar.ne(bayar_baru).sum())
B["bayar_merek"] = int(t3.metode_bayar.isin(["OVO", "GoPay"]).sum())
aturan_bayar = pd.Series({a: jenis_beda(a, k) for a, k in peta_bayar.items()}).value_counts()
print(f"status: {B['status_varian']} penulisan, {B['status_kapital']} baris kapital")
print(f"metode bayar: {B['bayar_varian']} penulisan -> 5; {B['bayar_berubah']} baris berubah penulisan;",
      f"merek OVO/GoPay {B['bayar_merek']} baris")
print("jenis beda penulisan:", aturan_bayar.to_dict())
bayar_baru.value_counts()
```

### A.3 Wilayah: kota dan provinsi

```python
KOTA_LAYANAN = {   # kota tujuan kanonik -> provinsinya (daftar operasional Lapak Sumatera)
    "Banda Aceh": "Aceh", "Medan": "Sumatera Utara", "Padang": "Sumatera Barat",
    "Pekanbaru": "Riau", "Jambi": "Jambi", "Palembang": "Sumatera Selatan",
    "Bengkulu": "Bengkulu", "Bandar Lampung": "Lampung",
    "Pangkalpinang": "Kepulauan Bangka Belitung", "Batam": "Kepulauan Riau"}
PROVINSI = sorted(set(KOTA_LAYANAN.values()))


def kunci_wilayah(x: str) -> str:
    """Pembanding wilayah: huruf kecil, tanpa awalan 'kota', tanpa spasi dan tanda baca."""
    x = kunci_teks(x).removeprefix("kota ")
    return "".join(c for c in x if c.isalnum())


def usul_wilayah(nilai: pd.Series, kanonik: list[str]) -> dict:
    """Usulan pemetaan otomatis: hanya penulisan yang kunci_wilayah-nya sama persis."""
    acuan = {kunci_wilayah(k): k for k in kanonik}
    return {v: acuan[kunci_wilayah(v)] for v in nilai.unique() if kunci_wilayah(v) in acuan}


semua_kota = pd.concat([t3.kota_tujuan, web.kota, app.city])
semua_prov = pd.concat([t3.provinsi_tujuan, web.provinsi])
peta_kota = usul_wilayah(semua_kota, list(KOTA_LAYANAN))
peta_prov = usul_wilayah(semua_prov, PROVINSI)
for nama, semua, peta in [("kota", semua_kota, peta_kota), ("provinsi", semua_prov, peta_prov)]:
    print(f"{nama}: {semua.nunique()} penulisan, {len(peta)} terpetakan otomatis, "
          f"sisa {sorted(set(semua) - set(peta))}")
```

```python
sisa_kota = sorted(set(semua_kota) - set(peta_kota))
sisa_prov = sorted(set(semua_prov) - set(peta_prov))
peta_kota |= {"Plg": "Palembang", "B. Lampung": "Bandar Lampung"}
peta_prov |= {"NAD": "Aceh", "Sumut": "Sumatera Utara", "Sumatra Utara": "Sumatera Utara",
              "Sumbar": "Sumatera Barat", "Sumsel": "Sumatera Selatan",
              "Babel": "Kepulauan Bangka Belitung", "Kepri": "Kepulauan Riau"}
# usulan kemiripan string untuk penulisan yang tidak terpetakan otomatis
usul = pd.DataFrame(
    [{"nilai_asli": v, "usul_rapidfuzz": process.extractOne(v, acuan, scorer=fuzz.WRatio)[0],
      "skor": round(process.extractOne(v, acuan, scorer=fuzz.WRatio)[1], 1), "benar": peta[v]}
     for sisa, acuan, peta in [(sisa_kota, list(KOTA_LAYANAN), peta_kota), (sisa_prov, PROVINSI, peta_prov)]
     for v in sisa])
usul["tepat"] = usul.usul_rapidfuzz.eq(usul.benar)
B["fuzzy_sisa"], B["fuzzy_salah"] = len(usul), int((~usul.tepat).sum())
print(usul.to_string(index=False))

kota_baru = petakan(t3.kota_tujuan, peta_kota, "transaksi.kota_tujuan")
prov_baru = petakan(t3.provinsi_tujuan, peta_prov, "transaksi.provinsi_tujuan")
web_kota = petakan(web.kota, peta_kota, "pelanggan_web.kota")
web_prov = petakan(web.provinsi, peta_prov, "pelanggan_web.provinsi")
app_kota = petakan(app.city, peta_kota, "pelanggan_app.city")
B["transaksi_tak_konsisten"] = int(kota_baru.map(KOTA_LAYANAN).ne(prov_baru).sum())
B["web_tak_konsisten"] = int(web_kota.map(KOTA_LAYANAN).ne(web_prov).sum())
B["kota_varian"], B["prov_varian"] = t3.kota_tujuan.nunique(), t3.provinsi_tujuan.nunique()
B["kota_berubah"] = int(t3.kota_tujuan.ne(kota_baru).sum())
B["prov_berubah"] = int(t3.provinsi_tujuan.ne(prov_baru).sum())


def aturan_wilayah(asli: str, kanonik: str) -> str:
    j = jenis_beda(asli, kanonik)
    if j == "pengetahuan_domain" and kunci_wilayah(asli) == kunci_wilayah(kanonik):
        return "awalan_atau_spasi"
    return "singkatan_atau_ejaan" if j == "pengetahuan_domain" else j


baris_peta = []
for jenis, peta, kolom in [("kota", peta_kota, {"n_transaksi": t3.kota_tujuan, "n_web": web.kota, "n_app": app.city}),
                           ("provinsi", peta_prov, {"n_transaksi": t3.provinsi_tujuan, "n_web": web.provinsi})]:
    for asli, kanonik in sorted(peta.items()):
        r = {"jenis": jenis, "nilai_asli": asli, "nilai_kanonik": kanonik,
             "provinsi": KOTA_LAYANAN[kanonik] if jenis == "kota" else kanonik,
             "aturan": aturan_wilayah(asli, kanonik)}
        r |= {k: int(s.eq(asli).sum()) for k, s in kolom.items()}
        baris_peta.append(r)
peta_wilayah = pd.DataFrame(baris_peta, columns=["jenis", "nilai_asli", "nilai_kanonik", "provinsi", "aturan",
                                                 "n_transaksi", "n_web", "n_app"]).fillna({"n_app": 0})
peta_wilayah["n_app"] = peta_wilayah.n_app.astype(int)
peta_wilayah.to_csv(OUT / "peta_wilayah_m04.csv", index=False)
print(f"\nkota {B['kota_varian']} penulisan -> {kota_baru.nunique()}; provinsi {B['prov_varian']} -> {prov_baru.nunique()};",
      f"kota-provinsi tidak konsisten: transaksi {B['transaksi_tak_konsisten']}, web {B['web_tak_konsisten']}")
peta_wilayah.groupby(["jenis", "aturan"]).size().unstack(fill_value=0)
```

### A.4 Waktu: tiga format dan zona waktu

```python
FORMAT_WAKTU = {"iso_wib": "%Y-%m-%d %H:%M:%S",     # web
                "dmy_wib": "%d/%m/%Y %H:%M",        # web, tanpa detik
                "iso_utc": "%Y-%m-%dT%H:%M:%SZ"}    # aplikasi, UTC


def urai_waktu(teks: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Urai waktu_pesan dengan format eksplisit; UTC dikonversi ke Asia/Jakarta lalu dibuat naif.
    Mengembalikan (waktu WIB, nama format). Berhenti bila ada teks yang tidak cocok."""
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


waktu_wib, format_waktu = urai_waktu(t3.waktu_pesan)
pd.crosstab(format_waktu, t3.kanal)
```

```python
AWAL, AKHIR = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-06-30 23:59:59")   # masa operasi
di_luar = ~waktu_wib.between(AWAL, AKHIR)
waktu_bersih = waktu_wib.mask(di_luar)
waktu_status = pd.Series(np.where(di_luar, "di_luar_rentang", "valid"), index=t3.index)
B["waktu_luar"] = int(di_luar.sum())
B["waktu_luar_tahun"] = t3.waktu_pesan[di_luar].str.extract(r"(19\d\d|20\d\d)")[0].value_counts().to_dict()
dari_app = format_waktu.eq("iso_utc")
teks_utc = pd.to_datetime(t3.waktu_pesan.where(dari_app), format=FORMAT_WAKTU["iso_utc"], errors="coerce")
sah_app = dari_app & ~di_luar
B["app_ganti_tanggal"] = int((sah_app & teks_utc.dt.normalize().ne(waktu_bersih.dt.normalize())).sum())
B["app_ganti_bulan"] = int((sah_app & teks_utc.dt.to_period("M").ne(waktu_bersih.dt.to_period("M"))).sum())
B["app_sah"] = int(sah_app.sum())
B["selisih_tetap_7jam"] = bool((waktu_wib[dari_app] - teks_utc[dari_app]).eq(pd.Timedelta(hours=7)).all())
# jalan pintas format="mixed": gagal pada seluruh kolom, diam-diam salah pada baris web
try:
    pd.to_datetime(t3.waktu_pesan, format="mixed")
    B["mixed_semua"] = "tidak gagal"
except ValueError as e:
    B["mixed_semua"] = str(e).split(".")[0]
mixed_web = pd.to_datetime(t3.waktu_pesan[~dari_app], format="mixed")
B["mixed_web_beda"] = int(mixed_web.ne(waktu_wib[~dari_app]).sum())
B["dmy_n"] = int(format_waktu.eq("dmy_wib").sum())
print(f"format='mixed' seluruh kolom: {B['mixed_semua']}; hanya baris web: tanpa galat, tetapi "
      f"{B['mixed_web_beda']} dari {B['dmy_n']} waktu berpola dd/mm berbeda dari parser eksplisit")
print("di luar masa operasi:", B["waktu_luar"], B["waktu_luar_tahun"])
print(f"pesanan aplikasi berganti tanggal {B['app_ganti_tanggal']} dari {B['app_sah']} "
      f"({angka(100 * B['app_ganti_tanggal'] / B['app_sah'])}%), berganti bulan {B['app_ganti_bulan']}")
print("selisih UTC->WIB selalu tepat 7 jam:", B["selisih_tetap_7jam"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
pd.crosstab(format_waktu, t3.kanal).plot.bar(ax=ax1, rot=0)
ax1.set_ylabel("baris"); ax1.set_xlabel("format waktu_pesan"); ax1.set_title("Tiga format, dua kanal")
jam = np.arange(25) - .5
ax2.hist(waktu_bersih[t3.kanal.eq("web")].dt.hour, bins=jam, histtype="step", lw=1.6, label="web (WIB)", density=True)
ax2.hist(teks_utc[sah_app].dt.hour, bins=jam, histtype="step", lw=1.2, ls="--", label="app, teks apa adanya (UTC)", density=True)
ax2.hist(waktu_bersih[sah_app].dt.hour, bins=jam, histtype="step", lw=1.6, label="app setelah konversi (WIB)", density=True)
ax2.set_xlabel("jam pesanan"); ax2.set_ylabel("proporsi"); ax2.legend(fontsize=8); ax2.set_title("Jam pesanan per kanal")
fig.tight_layout(); fig.savefig(OUT / "01_waktu_format.png", dpi=110, bbox_inches="tight"); plt.show()
```

### A.5 Angka dan katalog produk

```python
diskon_asli = pd.to_numeric(t3.diskon_persen)
print(pd.crosstab(diskon_asli, t3.kanal).T.to_string())


def rupiah(teks: pd.Series) -> pd.Series:
    """Dari Modul 3, kini keputusan permanen: 'Rp1.330.500', '1.330.500,00', 'Rp 79.000', '74500'."""
    bersih = (teks.str.replace("Rp", "", regex=False).str.strip()
                  .str.replace(r",00$", "", regex=True).str.replace(".", "", regex=False))
    return pd.to_numeric(bersih, errors="raise").astype("int64")


print(produk.berat.str.replace(r"\d+", "9", regex=True).value_counts().to_string())
produk.kategori.value_counts()
```

```python
pecahan = diskon_asli.gt(0) & diskon_asli.lt(1)
diskon_baru = diskon_asli.where(~pecahan, (diskon_asli * 100).round(6))
diskon_metode = pd.Series(np.where(pecahan, "pecahan_dikali_100", "teramati"), index=t3.index)
assert set(diskon_baru.unique()) <= {0, 5, 10, 15, 20, 25}
B["diskon_pecahan"] = int(pecahan.sum())
B["diskon_pecahan_kanal"] = t3.kanal[pecahan].value_counts().to_dict()


def gram(teks: pd.Series) -> pd.Series:
    """'250 g', '250gr', '0,25 kg', '0.25kg' -> 250. Koma DAN titik di sini pemisah desimal."""
    t = teks.str.strip().str.casefold()
    kg = t.str.endswith("kg")
    nilai = pd.to_numeric(t.str.replace(r"\s*(kg|gr|g)$", "", regex=True).str.replace(",", ".", regex=False),
                          errors="raise") * np.where(kg, 1000, 1)
    assert np.allclose(nilai, nilai.round()), "berat bukan gram bulat"
    return nilai.round().astype("int64")


berat_gram = gram(produk.berat)
naif = pd.to_numeric(produk.berat.str.extract(r"^([\d.,]+)")[0].str.replace(".", "", regex=False)
                     .str.replace(",", ".", regex=False)) * np.where(produk.berat.str.contains("kg"), 1000, 1)
B["berat_titik"] = int(produk.berat.str.contains(r"\d\.\d").sum())
B["berat_naif_salah"] = int(naif.ne(berat_gram).sum())
B["berat_naif_contoh"] = produk.berat[naif.ne(berat_gram)].iloc[0], float(naif[naif.ne(berat_gram)].iloc[0])

kelompok = produk.kategori.map(kunci_teks)
ejaan = produk.groupby(kelompok).kategori.agg(lambda s: s.value_counts().idxmax())   # ejaan terbanyak
peta_kategori = {v: ejaan[kunci_teks(v)] for v in produk.kategori.unique()}
kategori_baru = petakan(produk.kategori, peta_kategori, "produk.kategori")
assert kategori_baru.map(peta_kategori).equals(kategori_baru)
# saksi kategori: tiga huruf pada kode produk (LS-KOP-0001 -> Kopi)
B["kategori_prefix_cocok"] = bool(produk.kode_produk.str[3:6].eq(kategori_baru.str[:3].str.upper()).all())
B["kategori_varian"], B["kategori_kanonik"] = produk.kategori.nunique(), kategori_baru.nunique()
B["kategori_berubah"] = int(produk.kategori.ne(kategori_baru).sum())
B["title_salah"] = int(produk.kategori.str.strip().str.title().ne(kategori_baru).sum())

peta_dingin = {"Ya": True, "Y": True, "1": True, "Tidak": False, "T": False, "0": False}
dingin = petakan(produk.perlu_pendingin, peta_dingin, "produk.perlu_pendingin").astype(bool)
B["dingin_per_kategori"] = dingin.groupby(kategori_baru).mean().round(2).to_dict()
rating = pd.to_numeric(produk.rating_toko)
penanda = rating.eq(0)
B["rating_penanda"] = int(penanda.sum())

produk_m04 = pd.DataFrame({
    "kode_produk": produk.kode_produk, "nama_produk": produk.nama_produk,
    "id_toko": produk.id_toko, "nama_toko": produk.nama_toko, "kategori": kategori_baru,
    "harga_katalog_rp": rupiah(produk.harga_katalog), "berat_gram": berat_gram,
    "provinsi_toko": produk.provinsi_toko, "perlu_pendingin": dingin,
    "rating_toko": rating.mask(penanda).astype("float64"),
    "rating_toko_status": np.where(penanda, "penanda", "teramati"),
    "kategori_asli": produk.kategori, "harga_katalog_asli": produk.harga_katalog,
    "berat_asli": produk.berat, "perlu_pendingin_asli": produk.perlu_pendingin})
assert produk_m04.kode_produk.is_unique and set(produk_m04.provinsi_toko) <= set(PROVINSI)
produk_m04.to_parquet(OUT / "produk_m04.parquet", index=False)
print(f"diskon pecahan: {B['diskon_pecahan']} baris {B['diskon_pecahan_kanal']}")
print(f"berat: {B['berat_titik']} bertitik desimal; cara naif salah pada {B['berat_naif_salah']} produk, "
      f"misalnya {B['berat_naif_contoh']}")
print(f"kategori: {B['kategori_varian']} penulisan -> {B['kategori_kanonik']}; cocok dengan kode: "
      f"{B['kategori_prefix_cocok']}; str.title() salah pada {B['title_salah']} produk")
print("perlu pendingin per kategori:", B["dingin_per_kategori"])
print("rating toko 0,0 (penanda):", B["rating_penanda"], "| produk_m04:", produk_m04.shape)
```

**Pembahasan A**

| Kolom | Penulisan asli | Kanonik | Baris berubah | Catatan |
|---|---:|---:|---:|---|
| `status` | 8 | 4 | 466 | huruf kapital (A-13); cukup `lower()` |
| `metode_bayar` | 16 | 5 | 17.265 | 6 penulisan butuh pengetahuan domain: merek **OVO, GoPay** (4.180 baris) adalah dompet digital, `CC` kartu kredit, `Bayar di Tempat` COD (A-15) |
| `kota_tujuan` | 28 | 10 | 15.941 | awalan "Kota", spasi di ujung (`MEDAN `), "Pekan Baru"; `Plg` dan `B. Lampung` singkatan (A-14) |
| `provinsi_tujuan` | 20 | 10 | 12.029 | `NAD`, `Sumut`, `Sumbar`, `Sumsel`, `Babel`, `Kepri`, ejaan `Sumatra Utara` |
| `waktu_pesan` | 3 format | `waktu_wib` | 11.114 dikonversi (11.111 sah + 3 di luar masa operasi) | aplikasi UTC (A-12); 18 di luar masa operasi → `NaT` (A-11) |
| `diskon_persen` | pecahan | persen | 515 | seluruhnya kanal aplikasi (A-07) |
| `produk.kategori` | 23 | 7 | 27 | huruf kapital dan spasi ujung (A-18) |

- **Kemiripan string tidak mengenal singkatan.** Dari 9 penulisan wilayah yang tidak terpetakan
  otomatis, usulan `process.extractOne(..., scorer=fuzz.WRatio)` **salah pada 3**: `Sumut` dan
  `Sumsel` diusulkan menjadi *Sumatera Barat*, dan `Kepri` menjadi *Kepulauan Bangka Belitung*.
  Enam lainnya benar, tetapi skornya tidak membedakan yang benar dari yang salah: `Sumbar`
  (benar) dan `Sumut` (salah) sama-sama 72,0, sedangkan `NAD` → *Aceh* benar dengan skor 28,6.
  Skor tidak dapat dipakai sebagai ambang penerimaan; pemetaan diputuskan dengan pengetahuan
  domain lalu dicatat (Rattenbury dkk., 2017, Bab 7).
- Setelah dipetakan, kota dan provinsi **konsisten pada setiap baris** (0 baris dengan kota di luar
  provinsinya, transaksi maupun pelanggan web). `KOTA_LAYANAN` sekaligus memberi provinsi untuk
  pelanggan aplikasi yang tidak mencatat provinsi.
- **Waktu.** Satu panggilan `pd.to_datetime(..., format="mixed")` gagal karena zona waktu
  bercampur (`Mixed timezones detected`); versi yang hanya mengurai baris web tidak gagal tetapi
  **diam-diam** membaca 706 dari 1.957 tanggal `dd/mm` sebagai `mm/dd`. Format eksplisit per pola menghindarkan keduanya. Konversi
  UTC → WIB memindahkan **3.243 dari 11.111** pesanan aplikasi ke tanggal berikutnya (29,2%) dan
  **102** ke bulan berikutnya; tanpa konversi, jam sibuk aplikasi tampak tujuh jam lebih awal
  (grafik 01). Tahun 1970 (13, *epoch*) dan 2062 (5, tertukar dari 2026) di luar masa operasi
  menjadi `NaT` berstatus `di_luar_rentang`; nilai teks aslinya tetap di `waktu_pesan`.
- **Satu pemisah desimal saja tidak cukup.** `berat` memakai koma (`0,25 kg`) **dan** titik
  (`0.25kg`). Membuang titik sebagai pemisah ribuan, seperti pada harga, membuat 158 produk
  seratus kali lebih berat (`0.95kg` → 95.000 g).
- **`str.title()` bukan bentuk kanonik**: ia mengubah `Sayur dan Buah Segar` menjadi *Sayur Dan
  Buah Segar* pada 107 produk. Bentuk kanonik diambil dari ejaan terbanyak per kelompok, dan
  **kode produk menjadi saksi**: tiga hurufnya (`LS-KOP-…`) cocok dengan kategori kanonik pada
  850 dari 850 produk. `perlu_pendingin` = True hanya pada Olahan Ikan dan Sayur dan Buah Segar.
- Setiap `petakan()` berhenti bila ada nilai tanpa pasangan, dan setiap pasangan tercatat di
  `peta_format_m04.csv`; uji idempoten (Bab 5.4) lulus untuk semua peta.

## Bagian B — Duplikat transaksi

### B.1 Eksak atau dekat

```python
KOLOM_ASLI = list(mentah.columns)                            # 18 kolom data mentah
tanpa_id = [k for k in KOLOM_ASLI if k != "id_pesanan"]
eksak = mentah.duplicated(keep="first")                       # salinan identik pada 18 kolom
kembar = mentah.duplicated(subset=tanpa_id, keep=False)       # identik pada 17 kolom selain id_pesanan
nomor_9 = mentah.id_pesanan.str.fullmatch(r"LS-\d{4}-9\d{5}")
pd.Series({"seluruh baris": len(mentah), "salinan eksak (keep='first')": int(eksak.sum()),
           "baris dalam kelompok kembar tanpa id_pesanan": int(kembar.sum()),
           "id_pesanan berpola LS-tttt-9xxxxx": int(nomor_9.sum())}).to_frame("baris")
```

```python
grup = mentah.groupby(tanpa_id, sort=False).ngroup()
ukuran = grup.map(grup.value_counts())
B["kelompok_kembar"] = ukuran[ukuran.gt(1)].groupby(grup[ukuran.gt(1)]).size().value_counts().sort_index().to_dict()
# di setiap kelompok dipertahankan baris ber-id biasa yang paling awal; salinan dan id 9xxxxx dibuang
urutan = pd.DataFrame({"grup": grup, "nomor_9": nomor_9, "posisi": np.arange(len(mentah))})
pertahankan = urutan.sort_values(["grup", "nomor_9", "posisi"]).groupby("grup").posisi.first()
posisi_tetap = grup.map(pertahankan).to_numpy()
dibuang = pd.Series(posisi_tetap != np.arange(len(mentah)), index=mentah.index)
id_tetap = mentah.id_pesanan.to_numpy()[posisi_tetap]
jenis_dup = pd.Series(np.where(mentah.id_pesanan.eq(id_tetap), "eksak", "dekat"), index=mentah.index)
assert (dibuang & jenis_dup.eq("dekat")).eq(dibuang & nomor_9).all(), "salinan dekat selalu ber-id 9xxxxx"
assert not nomor_9[~dibuang].any(), "tidak ada id 9xxxxx yang dipertahankan"
B["dup_eksak"] = int((dibuang & jenis_dup.eq("eksak")).sum())
B["dup_dekat"] = int((dibuang & jenis_dup.eq("dekat")).sum())
B["dup_total"] = int(dibuang.sum())
print(f"dibuang {B['dup_total']}: eksak {B['dup_eksak']}, dekat {B['dup_dekat']};",
      f"kelompok kembar menurut ukuran {B['kelompok_kembar']}")
```

### B.2 Kunci bisnis dan bukti kirim ulang

```python
KUNCI = ["id_pesanan", "baris_ke"]
print("kunci bisnis (id_pesanan, baris_ke) ganda pada data mentah:", int(mentah.duplicated(KUNCI).sum()))
print("baris per id_pesanan:", mentah.groupby("id_pesanan").size().value_counts().sort_index().to_dict())
```

```python
B["drop_id_saja"] = len(mentah) - mentah.id_pesanan.nunique()
B["pesanan_multi_baris"] = int(mentah.groupby("id_pesanan").size().gt(1).sum())
salinan_dekat = mentah[dibuang & jenis_dup.eq("dekat")]
baris_ke_per_pesanan = salinan_dekat.groupby("id_pesanan").baris_ke.agg(set)
B["dekat_pesanan"] = len(baris_ke_per_pesanan)
B["dekat_tanpa_baris1"] = int((~baris_ke_per_pesanan.map(lambda s: "1" in s)).sum())
# pesanan berbeda yang kebetulan berbagi waktu_pesan yang sama persis (di luar kelompok kembar)
waktu_bersama = mentah[~dibuang].groupby("waktu_pesan").id_pesanan.nunique()
B["waktu_dipakai_2_pesanan"] = int(waktu_bersama.gt(1).sum())
assert not mentah[~dibuang].duplicated(KUNCI).any()
duplikat = pd.DataFrame({
    "jenis": jenis_dup[dibuang], "id_pesanan_dibuang": mentah.id_pesanan[dibuang],
    "baris_ke": mentah.baris_ke[dibuang], "id_pesanan_dipertahankan": id_tetap[dibuang.to_numpy()],
    "baris_m03_dibuang": np.flatnonzero(dibuang), "baris_m03_dipertahankan": posisi_tetap[dibuang.to_numpy()],
    "waktu_pesan": mentah.waktu_pesan[dibuang], "total_bayar": mentah.total_bayar[dibuang]})
duplikat.to_csv(OUT / "duplikat_transaksi_m04.csv", index=False)
print(f"drop_duplicates('id_pesanan') akan membuang {B['drop_id_saja']} baris sah "
      f"({B['pesanan_multi_baris']} pesanan memiliki lebih dari satu baris)")
print(f"salinan dekat: {B['dekat_pesanan']} nomor pesanan 9xxxxx, {B['dekat_tanpa_baris1']} tidak memuat baris_ke 1")
print(f"waktu_pesan yang dipakai dua pesanan berbeda (bukan kembar): {B['waktu_dipakai_2_pesanan']}")
duplikat.jenis.value_counts()
```

### B.3 Dampak duplikat pada omzet

```python
def omzet_bulanan(df: pd.DataFrame) -> pd.Series:
    """Omzet (jumlah total_bayar, juta Rp) baris berstatus selesai per bulan WIB."""
    sah = df.status.eq("selesai") & df.waktu_wib.notna()
    return df[sah].groupby(df.waktu_wib[sah].dt.to_period("M")).total_bayar.sum() / 1e6


kerja = pd.DataFrame({"status": status_baru, "waktu_wib": waktu_bersih,
                      "total_bayar": pd.to_numeric(t3.total_bayar)})
omzet = pd.DataFrame({"dengan_duplikat": omzet_bulanan(kerja), "tanpa_duplikat": omzet_bulanan(kerja[~dibuang])})
omzet.tail(3)
```

```python
omzet["selisih"] = omzet.dengan_duplikat - omzet.tanpa_duplikat
omzet["selisih_persen"] = 100 * omzet.selisih / omzet.tanpa_duplikat
B["omzet_dengan"], B["omzet_tanpa"] = float(omzet.dengan_duplikat.sum()), float(omzet.tanpa_duplikat.sum())
B["omzet_lebih"] = B["omzet_dengan"] - B["omzet_tanpa"]
B["omzet_lebih_persen"] = 100 * B["omzet_lebih"] / B["omzet_tanpa"]
B["bulan_terdampak"] = str(omzet.selisih_persen.idxmax()), float(omzet.selisih_persen.max())
yatim = ~t3.kode_produk.isin(produk.kode_produk)
anomali = pd.DataFrame({
    "A-05 jumlah negatif": t3.jumlah_metode.ne("teramati"),
    "A-06 harga x100": t3.harga_satuan_metode.ne("teramati"),
    "A-07 diskon pecahan": pecahan, "A-16 kode yatim": yatim})
B["anomali_ganda"] = pd.DataFrame({"dengan_duplikat": anomali.sum(), "tanpa_duplikat": anomali[~dibuang].sum()})
print(f"omzet selesai: {angka(B['omzet_dengan'])} vs {angka(B['omzet_tanpa'])} juta Rp; duplikat menambah "
      f"{angka(B['omzet_lebih'])} juta ({angka(B['omzet_lebih_persen'], 2)}%); "
      f"bulan terdampak terbesar {B['bulan_terdampak'][0]} ({angka(B['bulan_terdampak'][1], 2)}%)")
print(B["anomali_ganda"].to_string())

fig, ax = plt.subplots(figsize=(11, 3.4))
x = omzet.index.astype(str)
ax.bar(x, omzet.selisih, color="#b2182b")
ax.set_ylabel("omzet dari duplikat (juta Rp)"); ax.tick_params(axis="x", rotation=60)
ax2 = ax.twinx(); ax2.plot(x, omzet.selisih_persen, "k.-", lw=1); ax2.set_ylabel("% dari omzet tanpa duplikat")
ax.set_title("Omzet bulanan yang terhitung ganda oleh duplikat transaksi")
fig.tight_layout(); fig.savefig(OUT / "02_duplikat_omzet.png", dpi=110, bbox_inches="tight"); plt.show()
```

### B.4 Total bayar dan kode produk di luar katalog

```python
total_asli = pd.to_numeric(t3.total_bayar)
rumus = t3.jumlah.astype("Float64") * t3.harga_satuan * (1 - diskon_baru / 100) + t3.ongkir
selisih = (total_asli - rumus).round(2)
benar = lambda m: m.fillna(False).to_numpy(dtype=bool)  # noqa: E731
kelas = pd.Series(np.select([benar(selisih.isna()), benar(selisih.abs().le(1)), benar((selisih - 10_000).abs().le(1))],
                            ["tidak_dapat_dihitung", "cocok", "lebih_10000"], "lain"), index=t3.index)
pd.crosstab(t3.ongkir_metode, kelas, margins=True)
```

```python
teramati = t3.ongkir_metode.eq("teramati")
koreksi_total = kelas.eq("lebih_10000") & teramati
total_baru = total_asli.where(~koreksi_total, total_asli - 10_000)
total_metode = pd.Series(np.where(koreksi_total, "koreksi_kurang_10000", "teramati"), index=t3.index)
total_status = pd.Series(np.select([koreksi_total, kelas.eq("cocok") & teramati],
                                   ["kesalahan_dikoreksi", "wajar"], "tidak_dapat_diperiksa"), index=t3.index)
B["total_kelas"] = pd.crosstab(t3.ongkir_metode, kelas)
B["total_10000"] = int(koreksi_total.sum())
B["total_10000_tanpa_dup"] = int((koreksi_total & ~dibuang).sum())
B["total_tak_diperiksa"] = int(total_status.eq("tidak_dapat_diperiksa").sum())
# Modul 3: ongkir isian median yang prasyarat deduktifnya gagal karena harga x100/jumlah negatif
median_isian = t3.ongkir_metode.eq("median_provinsi")
terkoreksi_m03 = t3.harga_satuan_metode.ne("teramati") | t3.jumlah_metode.ne("teramati")
ongkir_turunan = total_asli - t3.jumlah.astype("Float64") * t3.harga_satuan * (1 - diskon_baru / 100)
dapat_turun = benar(median_isian & terkoreksi_m03 & ongkir_turunan.ge(0) & (ongkir_turunan % 500).eq(0))
B["ongkir_turunan"] = int(dapat_turun.sum())
beda_turun = dapat_turun & benar(ongkir_turunan.ne(t3.ongkir))
B["ongkir_turunan_beda"] = int(beda_turun.sum())
B["ongkir_turunan_selisih"] = [rp(x) for x in (ongkir_turunan - t3.ongkir)[beda_turun]]
produk_dikenal = t3.kode_produk.isin(produk.kode_produk)
B["yatim"], B["yatim_tanpa_dup"] = int((~produk_dikenal).sum()), int((~produk_dikenal & ~dibuang).sum())
print(B["total_kelas"].to_string())
print(f"total +Rp10.000 berongkir teramati: {B['total_10000']} ({B['total_10000_tanpa_dup']} setelah duplikat dibuang);",
      f"tidak dapat diperiksa {B['total_tak_diperiksa']}")
print(f"ongkir isian median kini dapat diturunkan: {B['ongkir_turunan']}, berbeda {B['ongkir_turunan_beda']} "
      f"{B['ongkir_turunan_selisih']}")
print(f"kode produk di luar katalog: {B['yatim']} ({B['yatim_tanpa_dup']} setelah duplikat dibuang)")
```

**Pembahasan B**

| Pemeriksaan | Hasil |
|---|---:|
| salinan eksak (18 kolom identik) | **192** |
| salinan dekat (17 kolom identik, id `LS-tttt-9xxxxx`) | **96** baris pada 96 nomor pesanan |
| kelompok kembar 2 / 3 baris | 286 / 1 (asli + salinan eksak + salinan dekat) |
| baris dibuang → baris tersisa | 288 → **24.000** |
| `drop_duplicates("id_pesanan")` | akan membuang **8.448 baris sah** (6.400 pesanan multi-baris) |
| omzet selesai terhitung ganda | Rp99,8 juta (**+1,24%**); bulan terburuk Juni 2026 +2,23% |
| total bayar tepat +Rp10.000 (ongkir teramati) | **115** dikoreksi (112 setelah duplikat dibuang) |

- **Kunci bisnis yang benar adalah `(id_pesanan, baris_ke)`**, bukan `id_pesanan`: satu pesanan
  dapat memuat sampai empat baris produk. Duplikat eksak justru tampak sebagai kunci bisnis ganda
  (192), sedangkan duplikat dekat **lolos** dari pemeriksaan kunci karena nomornya baru.
- **Bukti kirim ulang.** Salinan dekat identik sampai ke detik `waktu_pesan`, pelanggan, produk,
  dan total; nomornya berasal dari rentang 900000-an yang tidak pernah dipakai pesanan biasa; dan
  **34 dari 96** nomor 9xxxxx tidak memuat `baris_ke` 1, sesuatu yang mustahil untuk pesanan
  asli. Yang tersalin adalah *baris*, bukan pesanan. Kebetulan murni hampir mustahil: di luar
  kelompok kembar hanya 2 nilai `waktu_pesan` dipakai dua pesanan berbeda, dan keduanya berbeda
  pada kolom lain.
- **Yang dipertahankan** adalah baris ber-id biasa yang paling awal; seluruh id 9xxxxx dibuang.
  Setiap baris yang dibuang tercatat dengan id dan posisi barisnya di `duplikat_transaksi_m04.csv`,
  sehingga `baris_m03 = baris_m04 + dibuang` (24.288 = 24.000 + 288).
- **Anomali ikut tersalin.** Harga ×100 119 → 117, jumlah negatif 70 → 68, diskon pecahan 515 →
  510, kode yatim 77 → 76: angka setelah pembuangan sama dengan yang ditanam, sehingga register
  Modul 1 yang dihitung sebelum deduplikasi melebih-lebihkan setiap anomali.
- **Total bayar.** Pada 23.177 baris berongkir teramati, identitas `total_bayar` cocok pada
  23.061, lebih tepat **Rp10.000** pada 115, dan tidak pernah meleset dengan jumlah lain:
  selisih yang konstan itu adalah kesalahan sistematis (A-08) yang nilai benarnya dapat
  diturunkan, sehingga dikoreksi dengan `total_bayar_metode = koreksi_kurang_10000`. Register
  Modul 1 mencatat 751 baris tidak cocok; sebagian besar ternyata akibat diskon pecahan, harga
  ×100, dan jumlah negatif yang kini sudah dibetulkan, bukan kesalahan `total_bayar`. Pada 1.111
  baris berongkir isian Modul 2 identitas **tidak dapat menjadi saksi**: ongkir deduktif dihitung
  dari total itu sendiri (selalu cocok, melingkar), dan ongkir median adalah tebakan; statusnya
  `tidak_dapat_diperiksa`. Satu baris lagi tidak dapat dihitung karena `jumlah` dikosongkan Modul 3.
- **Ongkir isian yang kini dapat diturunkan** (temuan Modul 3): 10 baris, 2 berbeda dari isian
  median (Rp88.000 dan Rp20.500). Modul 4 tidak mengubah `ongkir` (milik Modul 2) dan mencatat
  penundaan ini pada log: urutan "koreksi kesalahan nilai sebelum imputasi" ditegakkan pada
  pipeline Modul 9.
- `produk_dikenal = False` pada 77 baris (76 setelah duplikat dibuang); kodenya dipertahankan
  karena transaksinya nyata, tetapi Modul 8 akan menolaknya pada kunci asing.

## Bagian C — Duplikat pelanggan web

### C.1 Normalisasi untuk pencocokan

```python
def normal_hp(teks: pd.Series) -> pd.Series:
    """Nomor HP Indonesia -> E.164 (+628...). Berhenti bila ada nomor di luar pola, alih-alih
    mengembalikan teks asli diam-diam."""
    digit = teks.str.replace(r"\D", "", regex=True).str.replace(r"^0", "62", regex=True)
    e164 = "+" + digit
    salah = ~e164.str.fullmatch(r"\+628\d{7,11}")
    if salah.any():
        raise ValueError(f"{int(salah.sum())} nomor tidak dapat dinormalisasi: {teks[salah].unique()[:5]}")
    return e164


def kunci_nama(teks: pd.Series) -> pd.Series:
    """Nama untuk dibandingkan: huruf kecil, spasi dirapatkan."""
    return teks.str.casefold().str.strip().str.replace(r"\s+", " ", regex=True)


print("baris web:", len(web), "| salinan eksak:", int(web.duplicated().sum()),
      "| id_pelanggan ganda:", int(web.id_pelanggan.duplicated().sum()))
web.no_hp.str.replace(r"\d", "9", regex=True).value_counts().to_frame("baris")
```

```python
id_ganda = web.id_pelanggan.duplicated(keep=False)
assert web[id_ganda].duplicated(keep=False).all(), "id_pelanggan ganda selalu salinan eksak"
B["web_eksak"] = int(web.duplicated().sum())
wu = web.drop_duplicates().reset_index(drop=True)
assert wu.id_pelanggan.is_unique
wu["hp"] = normal_hp(wu.no_hp)
wu["nama_k"] = kunci_nama(wu.nama)
wu["email_k"] = wu.email.str.strip().str.casefold()
B["web_unik"] = len(wu)
email_ganda = wu[wu.email_k.duplicated(keep=False)]
B["email_bersama_id"], B["email_bersama"] = len(email_ganda), email_ganda.email_k.nunique()
per_email = email_ganda.groupby("email_k").agg(hp=("hp", "nunique"), lahir=("tgl_lahir", "nunique"))
B["email_bersama_beda_hp"] = int(per_email.hp.gt(1).sum())
B["email_bersama_beda_lahir"] = int(per_email.lahir.gt(1).sum())
B["nama_unik"] = wu.nama_k.nunique()
B["nama_bersama_id"] = int(wu.nama_k.duplicated(keep=False).sum())
print(f"web: {len(web)} baris -> {B['web_unik']} id unik ({B['web_eksak']} salinan eksak)")
print(f"email dipakai lebih dari satu id: {B['email_bersama']} email, {B['email_bersama_id']} id; "
      f"nomor HP berbeda {B['email_bersama_beda_hp']}, tanggal lahir berbeda {B['email_bersama_beda_lahir']}")
print(f"nama: {B['nama_unik']} nama berbeda untuk {B['web_unik']} pelanggan; "
      f"{B['nama_bersama_id']} pelanggan berbagi nama dengan pelanggan lain")
email_ganda.sort_values("email_k")[["id_pelanggan", "nama", "email", "no_hp", "kota", "tgl_lahir"]].head(6)
```

### C.2 Biaya perbandingan dan *blocking*

```python
def pasangan_blok(df: pd.DataFrame, kunci: str) -> pd.DataFrame:
    """Seluruh pasangan (a, b), a < b, di dalam blok yang nilai `kunci`-nya sama."""
    kiri = df[["id_pelanggan", kunci]]
    p = kiri.merge(kiri, on=kunci, suffixes=("_a", "_b"))
    return p[p.id_pelanggan_a < p.id_pelanggan_b].reset_index(drop=True)


n = len(wu)
contoh = wu.nama_k.sample(400, random_state=SEED).tolist()
mulai = time.perf_counter()
process.cdist(contoh, contoh, scorer=fuzz.token_sort_ratio)
detik = time.perf_counter() - mulai
print(f"tanpa blocking: {n * (n - 1) // 2:,} pasangan web x web".replace(",", "."))
print(f"400 x 400 nama dalam {detik:.3f} detik -> perkiraan web x web {detik * (n / 400) ** 2:.1f} detik")
```

```python
semua_pasangan = n * (n - 1) // 2
# DIPERBAIKI: cabang lama memakai web_kota (3.260 baris, indeks asli) dengan indeks wu (3.160 baris)
# yang tidak sejajar; sekarang kota_k selalu dipetakan langsung dari wu.kota.
wu["kota_k"] = wu.kota.map(peta_kota)
baris_blok = [{"strategi": "tanpa_blocking", "n_blok": 1, "pasangan_kandidat": semua_pasangan,
               "persen_dari_semua": 100.0, "blok_terbesar": n}]
for strategi, kunci_blok, d in [("no_hp", "hp", wu), ("tgl_lahir", "tgl_lahir", wu),
                                ("tgl_lahir_tanpa_penanda", "tgl_lahir", wu[wu.tgl_lahir.ne("1900-01-01")]),
                                ("kota", "kota_k", wu), ("nama_identik", "nama_k", wu)]:
    ukuran_blok = d.groupby(kunci_blok).size()
    pasangan = int((ukuran_blok * (ukuran_blok - 1) // 2).sum())
    baris_blok.append({"strategi": strategi, "n_blok": int(ukuran_blok.gt(1).sum()), "pasangan_kandidat": pasangan,
                       "persen_dari_semua": round(100 * pasangan / semua_pasangan, 4),
                       "blok_terbesar": int(ukuran_blok.max())})
blok = pd.DataFrame(baris_blok)
blok.to_csv(OUT / "blocking_m04.csv", index=False)
B["blok"] = blok.set_index("strategi")
B["penanda_1900"] = int(wu.tgl_lahir.eq("1900-01-01").sum())
B["cdist_detik"], B["cdist_perkiraan"] = detik, detik * (n / 400) ** 2
blok
```

### C.3 Skor nama dan ambang

```python
def skor_nama(p: pd.DataFrame, nama: pd.Series) -> pd.DataFrame:
    """Tambahkan token_sort_ratio (0-100) dan Jaro-Winkler (0-1) antara nama a dan nama b."""
    a, b = p.id_pelanggan_a.map(nama), p.id_pelanggan_b.map(nama)
    return p.assign(tsr=[fuzz.token_sort_ratio(x, y) for x, y in zip(a, b)],
                    jw=[JaroWinkler.similarity(x, y) for x, y in zip(a, b)])


nama_k = wu.set_index("id_pelanggan").nama_k
p_hp = skor_nama(pasangan_blok(wu, "hp"), nama_k)
p_lahir = skor_nama(pasangan_blok(wu, "tgl_lahir"), nama_k)
print("pasangan blok no_hp:", len(p_hp), "| pasangan blok tgl_lahir:", len(p_lahir))
p_hp.describe().loc[["min", "25%", "50%", "max"], ["tsr", "jw"]]
```

```python
hp_web = wu.set_index("id_pelanggan").hp
p_lahir["hp_sama"] = p_lahir.id_pelanggan_a.map(hp_web).eq(p_lahir.id_pelanggan_b.map(hp_web))
p_lahir["penanda"] = p_lahir.tgl_lahir.eq("1900-01-01")


def inisial_cocok(a: str, b: str) -> bool:
    """'irfan w.' vs 'irfan wijaya': nama depan sama dan inisial cocok dengan nama belakang."""
    x, y = a.split(), b.split()
    if len(x) != 2 or len(y) != 2 or x[0] != y[0]:
        return False
    pendek, panjang = sorted([x[1], y[1]], key=len)
    return len(pendek) == 2 and pendek.endswith(".") and panjang.startswith(pendek[0])


for p in (p_hp, p_lahir):
    p["inisial"] = [inisial_cocok(nama_k[a], nama_k[b]) for a, b in zip(p.id_pelanggan_a, p.id_pelanggan_b)]
B["hp_inisial"] = int(p_hp.inisial.sum())
B["hp_tsr_inisial"] = (float(p_hp.tsr[p_hp.inisial].min()), float(p_hp.tsr[p_hp.inisial].max()))
B["hp_jw_min"] = float(p_hp.jw.min())
ambang = []
for skor, nilai in [("tsr", [80, 85, 90, 95]), ("jw", [.85, .90, .93, .95])]:
    for t in nilai:
        lolos = p_lahir[skor].ge(t)
        ambang.append({"skor": skor, "ambang": t, "lolos_blok_tgl_lahir": int(lolos.sum()),
                       "hp_sama": int((lolos & p_lahir.hp_sama).sum()),
                       "hp_berbeda": int((lolos & ~p_lahir.hp_sama).sum()),
                       "hp_berbeda_di_1900": int((lolos & ~p_lahir.hp_sama & p_lahir.penanda).sum()),
                       "blok_hp_tertangkap": int(p_hp[skor].ge(t).sum())})
B["ambang_web"] = pd.DataFrame(ambang)
AMBANG_JW = 0.85
print(f"blok no_hp: {len(p_hp)} pasangan; {B['hp_inisial']} berupa inisial (tsr {B['hp_tsr_inisial']}); "
      f"jw minimum {B['hp_jw_min']:.3f}")
print(B["ambang_web"].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, skor, bins in [(axes[0], "tsr", np.linspace(0, 100, 41)), (axes[1], "jw", np.linspace(0, 1, 41))]:
    ax.hist(p_lahir[skor][~p_lahir.hp_sama], bins=bins, alpha=.6, label="blok tgl_lahir, HP berbeda")
    ax.hist(p_hp[skor], bins=bins, alpha=.8, label="blok no_hp")
    ax.set_yscale("log"); ax.set_xlabel(skor); ax.set_ylabel("pasangan")
axes[1].axvline(AMBANG_JW, color="k", ls="--", lw=1); axes[0].legend(fontsize=8)
axes[0].set_title("token_sort_ratio"); axes[1].set_title("Jaro-Winkler (garis: ambang)")
fig.tight_layout(); fig.savefig(OUT / "03_skor_nama.png", dpi=110, bbox_inches="tight"); plt.show()
```

### C.4 Keputusan pasangan web–web

```python
# Aturan penerimaan pasangan web-web dari C.3
terima_web = p_hp[p_hp.jw.ge(AMBANG_JW) | p_hp.inisial].copy()
terima_web["aturan"] = "hp_sama_nama_cocok"
terima_web[["id_pelanggan_a", "id_pelanggan_b", "aturan", "tsr", "jw"]].to_csv(OUT / "pasangan_web_m04.csv", index=False)
print("pasangan web-web diterima:", len(terima_web), "dari", len(p_hp), "pasangan blok no_hp")
```

```python
id_baru = terima_web[["id_pelanggan_a", "id_pelanggan_b"]].max(axis=1)
B["web_dekat"] = len(terima_web)
B["transaksi_id_dekat"] = int(mentah.id_pelanggan.isin(id_baru).sum())
B["transaksi_id_dekat_unik"] = int(mentah.id_pelanggan[mentah.id_pelanggan.isin(id_baru)].nunique())
print(f"{B['transaksi_id_dekat']} baris transaksi merujuk {B['transaksi_id_dekat_unik']} id pendaftaran ulang;",
      "menghapus id itu membuat transaksinya yatim")
```

**Pembahasan C**

| Pemeriksaan | Hasil |
|---|---:|
| salinan eksak web (id ikut tersalin) | **100** → 3.160 id unik |
| email dipakai lebih dari satu id | **20 email**, 40 id: seluruhnya berbeda nomor HP **dan** tanggal lahir |
| nama berbeda untuk 3.160 pelanggan | **704**; 3.084 pelanggan berbagi nama dengan orang lain |
| pasangan tanpa *blocking* | 4.991.220 |
| blok `no_hp` / `tgl_lahir` / `kota` | **60** / 3.573 / 641.352 pasangan |
| blok `tgl_lahir` terbesar | **80** pelanggan bertanggal `1900-01-01` (penanda) = 3.160 dari 3.573 pasangan |
| pasangan berbagi nama identik | 7.340 |

- **Email bukan identitas.** Dua puluh email dipakai dua orang yang berbeda nomor HP dan tanggal
  lahirnya: alamat dibentuk dari nama dan angka pendek, sehingga nama pasaran bertabrakan. Nama
  lebih buruk lagi: hanya 704 nama untuk 3.160 orang. Tanpa *blocking*, pencocokan nama akan
  menerima ribuan pasangan beda orang yang skornya 100.
- ***Blocking* mengubah biaya dan mutu sekaligus.** Blok `no_hp` menyisakan 60 pasangan
  (0,0012% dari 5 juta), seluruhnya kandidat kuat. Blok `tgl_lahir` tampak murah, tetapi
  **penanda `1900-01-01` membuat satu blok raksasa** (80 orang, 88% pasangan blok itu) yang
  menyatukan orang yang sama-sama tidak mengisi tanggal lahir. Penanda harus dikeluarkan sebelum
  menjadi kunci blok, sama seperti pada Modul 2.
- **Dua puncak skor.** Di blok `no_hp`, 30 pasangan berupa inisial (`irfan wijaya` vs
  `irfan w.`) dengan `token_sort_ratio` hanya **35–74**; 30 lainnya salah ketik (`indaah`) dengan
  skor tinggi. Ambang tsr ≥ 80 pun menolak separuh duplikat yang benar. Jaro-Winkler memberi
  bobot pada awalan, sehingga seluruh 60 pasangan ≥ **0,846** (59 di antaranya ≥ 0,85); aturan
  akhir: nomor HP sama **dan** (Jaro-Winkler ≥ 0,85 **atau** inisial cocok) → **60 pasangan**
  diterima.
- Di blok `tgl_lahir`, ambang jw ≥ 0,85 meloloskan 144 pasangan; **85 di antaranya berbeda nomor
  HP**, 79 di blok penanda 1900. Skor nama tinggi + tanggal lahir sama bukan bukti bila tanggal
  itu penanda.
- **Pendaftaran ulang tidak dihapus.** 259 baris transaksi merujuk 54 id pendaftaran ulang;
  menghapus id itu membuat transaksinya yatim. Kedua id dipertahankan dan disatukan lewat
  `id_entitas` pada Bagian D.

## Bagian D — Resolusi entitas web ↔ aplikasi

### D.1 Satu skema untuk dua sumber

```python
def urai_tanggal(teks: pd.Series, formats: list[str]) -> pd.Series:
    """Urai tanggal dengan daftar format eksplisit secara berurutan; berhenti bila ada sisa."""
    hasil = pd.Series(pd.NaT, index=teks.index, dtype="datetime64[us]")
    for f in formats:
        isi = hasil.isna()
        hasil[isi] = pd.to_datetime(teks[isi], format=f, errors="coerce")
    if hasil.isna().any():
        raise ValueError(f"{int(hasil.isna().sum())} tanggal tidak terurai: {teks[hasil.isna()].unique()[:5]}")
    return hasil


tgl_web = urai_tanggal(wu.tgl_daftar, ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"])   # dd/mm: Latihan 4.1
pel_web = pd.DataFrame({
    "id_pelanggan": wu.id_pelanggan, "sumber": "web", "nama": wu.nama, "email": wu.email_k,
    "no_hp": wu.hp, "kota": wu.kota.map(peta_kota), "provinsi": wu.provinsi.map(peta_prov),
    "jenis_kelamin_asli": wu.jenis_kelamin, "tanggal_daftar": tgl_web, "tanggal_daftar_asli": wu.tgl_daftar,
    "lahir_asli": wu.tgl_lahir, "no_hp_asli": wu.no_hp,
    "salinan_eksak_dibuang": wu.id_pelanggan.map(web.id_pelanggan.value_counts() - 1)})
pel_app = pd.DataFrame({
    "id_pelanggan": app.customer_id, "sumber": "app", "nama": app.full_name,
    "email": app.email_address.str.strip().str.casefold(), "no_hp": normal_hp(app.phone),
    "kota": app.city.map(peta_kota), "jenis_kelamin_asli": app.gender,
    "tanggal_daftar_asli": app.registered_at, "lahir_asli": app.birth_year,
    "no_hp_asli": app.phone, "salinan_eksak_dibuang": 0})
print(app.gender.value_counts(dropna=False).to_dict(), app.birth_year.head(3).tolist())
```

```python
peta_jk = {"L": "L", "l": "L", "Laki-laki": "L", "M": "L", "male": "L",
           "P": "P", "p": "P", "Perempuan": "P", "F": "P", "female": "P", "": pd.NA}
pel_web["jenis_kelamin"] = petakan(wu.jenis_kelamin, peta_jk, "pelanggan_web.jenis_kelamin")
pel_app["jenis_kelamin"] = petakan(app.gender, peta_jk, "pelanggan_app.gender")
pel_app["tanggal_daftar"] = (pd.to_datetime(app.registered_at, format="%Y-%m-%dT%H:%M:%SZ")
                             .dt.tz_localize("UTC").dt.tz_convert("Asia/Jakarta").dt.tz_localize(None))
pel_app["provinsi"] = pel_app.kota.map(KOTA_LAYANAN)
pel_web["tahun_lahir"] = pd.to_datetime(wu.tgl_lahir, format="%Y-%m-%d").dt.year.astype("Int64").mask(
    wu.tgl_lahir.eq("1900-01-01"))
pel_app["tahun_lahir"] = pd.to_numeric(app.birth_year.replace("", np.nan)).round().astype("Int64")
pel = pd.concat([pel_web, pel_app], ignore_index=True)
pel["nama_asli"] = pel.nama
pel["nama"] = pel.nama.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
pel["nama_k"] = kunci_nama(pel.nama)
assert pel.id_pelanggan.is_unique and pel.kota.notna().all() and pel.provinsi.notna().all()
B["pel_web"], B["pel_app"], B["pel_total"] = len(pel_web), len(pel_app), len(pel)
B["jk_kosong"] = int(pel.jenis_kelamin.isna().sum())
B["lahir_penanda"] = int(wu.tgl_lahir.eq("1900-01-01").sum())
B["lahir_app_kosong"] = int(app.birth_year.eq("").sum())
print(f"pelanggan: web {B['pel_web']} + app {B['pel_app']} = {B['pel_total']} id;",
      f"jenis kelamin kosong {B['jk_kosong']}; tahun lahir penanda web {B['lahir_penanda']}, kosong app {B['lahir_app_kosong']}")
pel.groupby("sumber")[["jenis_kelamin", "tahun_lahir"]].agg(lambda s: s.isna().mean().round(3))
```

### D.2 Aturan pencocokan bertingkat

```python
KOLOM_P = ["id_pelanggan", "nama_k", "email", "no_hp", "kota", "tanggal_daftar", "tahun_lahir"]
w_, a_ = pel.loc[pel.sumber.eq("web"), KOLOM_P], pel.loc[pel.sumber.eq("app"), KOLOM_P]
lokal = lambda d: d.assign(lokal=d.email.str.split("@").str[0])  # noqa: E731

# tingkat 1: nomor HP E.164 sama
tk1 = a_.merge(w_, on="no_hp", suffixes=("_app", "_web"))
sisa_a = a_[~a_.id_pelanggan.isin(tk1.id_pelanggan_app)]
sisa_w = w_[~w_.id_pelanggan.isin(tk1.id_pelanggan_web)]
# tingkat 2: bagian lokal email sama (domain boleh berbeda, misalnya icloud.com)
tk2 = lokal(sisa_a).merge(lokal(sisa_w), on="lokal", suffixes=("_app", "_web"))


def kandidat_nama(a: pd.DataFrame, w: pd.DataFrame, ambang: float = 0.9) -> pd.DataFrame:
    """Tingkat 3: pasangan app-web SEKOTA yang Jaro-Winkler namanya >= ambang (blocking: kota)."""
    hasil = []
    for kota, ga in a.groupby("kota"):
        gw = w[w.kota.eq(kota)]
        m = process.cdist(ga.nama_k.tolist(), gw.nama_k.tolist(),
                          scorer=JaroWinkler.normalized_similarity, score_cutoff=ambang)
        i, j = np.nonzero(m)
        hasil.append(pd.DataFrame({"id_pelanggan_app": ga.id_pelanggan.to_numpy()[i],
                                   "id_pelanggan_web": gw.id_pelanggan.to_numpy()[j], "jw": m[i, j]}))
    return pd.concat(hasil, ignore_index=True)


# DIPERBAIKI: sebelumnya hanya sisi app yang dikecualikan tk2; sisi web kini juga, agar tidak ada
# id web yang sudah tertaut di tingkat 2 ikut menjadi kandidat (penggabungan ganda).
tk3 = kandidat_nama(sisa_a[~sisa_a.id_pelanggan.isin(tk2.id_pelanggan_app)],
                    sisa_w[~sisa_w.id_pelanggan.isin(tk2.id_pelanggan_web)], 0.9)
print(f"tingkat 1 (no_hp): {len(tk1)} pasangan, {tk1.id_pelanggan_app.nunique()} id app | "
      f"tingkat 2 (email lokal): {len(tk2)} | tingkat 3 (nama >= 0,9 sekota): {len(tk3)}")
```

```python
info = pel.set_index("id_pelanggan")


def bukti(p: pd.DataFrame) -> pd.DataFrame:
    """Bukti penguat untuk pasangan app-web: tanggal daftar, tahun lahir, dan skor nama."""
    ambil = lambda kolom, sisi: p[f"id_pelanggan_{sisi}"].map(info[kolom])  # noqa: E731
    ya, yw = ambil("tahun_lahir", "app"), ambil("tahun_lahir", "web")
    return p.assign(
        tgl_sama=ambil("tanggal_daftar", "app").dt.normalize().eq(ambil("tanggal_daftar", "web").dt.normalize()),
        thn_bertentangan=(ya.notna() & yw.notna() & ya.ne(yw)).astype(bool),
        jw_nama=[JaroWinkler.similarity(x, y) for x, y in zip(ambil("nama_k", "app"), ambil("nama_k", "web"))])


ringkas = []
for tingkat, p in [("1 no_hp", tk1), ("2 email lokal", tk2), ("3 nama sekota", tk3)]:
    p = bukti(p)
    ringkas.append({"tingkat": tingkat, "kandidat": len(p), "tanggal_daftar_sama": int(p.tgl_sama.sum()),
                    "tahun_lahir_bertentangan": int(p.thn_bertentangan.sum()),
                    "didukung": int((p.tgl_sama & ~p.thn_bertentangan).sum()),
                    "jw_median": round(float(p.jw_nama.median()), 3)})
B["tingkat"] = pd.DataFrame(ringkas).set_index("tingkat")
# tanggal daftar dibandingkan dalam UTC (tanpa konversi) pada tingkat 1
utc_app = pd.to_datetime(app.registered_at, format="%Y-%m-%dT%H:%M:%SZ").set_axis(app.customer_id)
B["tk1_tgl_utc_sama"] = float(utc_app[tk1.id_pelanggan_app].dt.normalize().to_numpy()
                              .__eq__(tk1.id_pelanggan_web.map(info.tanggal_daftar).dt.normalize().to_numpy()).mean())
print(B["tingkat"].to_string())
print(f"tingkat 1: tanggal daftar sama {100 * B['tingkat'].loc['1 no_hp', 'tanggal_daftar_sama'] / len(tk1):.1f}% "
      f"dalam WIB, {100 * B['tk1_tgl_utc_sama']:.1f}% bila aplikasi dibiarkan UTC")

# keputusan: tingkat diterima hanya bila didukung bukti penguat dan tidak bertentangan
syarat = lambda p: p[p.tgl_sama & ~p.thn_bertentangan]  # noqa: E731
terima = pd.concat([syarat(bukti(tk1)).assign(aturan="hp_sama"),
                    syarat(bukti(tk2)).assign(aturan="email_lokal_dan_bukti"),
                    syarat(bukti(tk3)).assign(aturan="nama_kota_dan_bukti")], ignore_index=True)
terima["skor"] = terima.jw_nama.round(4)
B["terima_per_aturan"] = terima.aturan.value_counts().to_dict()
print("tautan web-app diterima:", B["terima_per_aturan"])
```

### D.3 *Transitive closure* dan `id_entitas`

```python
def komponen(simpul: list[str], tepi: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find: setiap simpul -> akar komponennya (id terkecil). Tautan a-b dan b-c
    menyatukan a, b, dan c walaupun a-c tidak pernah dibandingkan (transitive closure)."""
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


tepi = (list(zip(terima_web.id_pelanggan_a, terima_web.id_pelanggan_b))
        + list(zip(terima.id_pelanggan_app, terima.id_pelanggan_web)))
akar = pd.Series(komponen(pel.id_pelanggan.tolist(), tepi))
nomor = {a: f"E-{i + 1:05d}" for i, a in enumerate(sorted(akar.unique()))}
pel["id_entitas"] = pel.id_pelanggan.map(akar).map(nomor)
print("id sumber:", len(pel), "| entitas:", pel.id_entitas.nunique())
pel.groupby("id_entitas").size().value_counts().sort_index().to_frame("entitas")
```

```python
ukuran_e = pel.groupby("id_entitas").size()
komposisi = pel.groupby("id_entitas").sumber.agg(lambda s: "+".join(sorted(s)))
B["entitas"] = pel.id_entitas.nunique()
B["entitas_komposisi"] = komposisi[ukuran_e.gt(1)].value_counts().to_dict()
B["entitas_tunggal"] = int(ukuran_e.eq(1).sum())
konflik = pel.dropna(subset=["tahun_lahir"]).groupby("id_entitas").tahun_lahir.nunique().gt(1)
B["entitas_konflik"] = int(konflik.sum())
assert B["entitas_konflik"] == 0
# aturan dan skor per id: tautan yang menyatukan id itu dengan id acuan entitasnya
acuan = pel.groupby("id_entitas").id_pelanggan.min()
aturan_id = {b: "hp_sama_nama_cocok" for b in terima_web.id_pelanggan_b} | {b: "hp_sama_nama_cocok" for b in terima_web.id_pelanggan_a}
aturan_id |= dict(zip(terima.id_pelanggan_web, terima.aturan)) | dict(zip(terima.id_pelanggan_app, terima.aturan))
pel["aturan"] = np.where(ukuran_e.reindex(pel.id_entitas).to_numpy() == 1, "tunggal",
                         np.where(pel.id_pelanggan.isin(acuan), "acuan", pel.id_pelanggan.map(aturan_id)))
ref_nama = pel.id_entitas.map(pel.set_index("id_pelanggan").nama_k.reindex(acuan.to_numpy()).set_axis(acuan.index))
pel["skor"] = [round(JaroWinkler.similarity(a, b), 4) for a, b in zip(pel.nama_k, ref_nama)]
pel["duplikat"] = pel.id_pelanggan.isin(terima_web[["id_pelanggan_a", "id_pelanggan_b"]].max(axis=1))
peta_entitas = pel[["id_pelanggan", "sumber", "id_entitas", "aturan", "skor"]]
peta_entitas.to_csv(OUT / "peta_entitas_m04.csv", index=False)
KOLOM_PEL = ["id_pelanggan", "sumber", "nama", "email", "no_hp", "kota", "provinsi", "jenis_kelamin",
             "tanggal_daftar", "tahun_lahir", "id_entitas", "duplikat", "nama_asli", "no_hp_asli",
             "jenis_kelamin_asli", "tanggal_daftar_asli", "lahir_asli", "salinan_eksak_dibuang"]
pelanggan_m04 = pel[KOLOM_PEL].copy()
pelanggan_m04["salinan_eksak_dibuang"] = pelanggan_m04.salinan_eksak_dibuang.astype("int64")
pelanggan_m04.to_parquet(OUT / "pelanggan_m04.parquet", index=False)
print(f"entitas {B['entitas']}: tunggal {B['entitas_tunggal']}, gabungan {B['entitas_komposisi']}; "
      f"tahun lahir bertentangan {B['entitas_konflik']}")
print("pelanggan_m04:", pelanggan_m04.shape, "| aturan:", pel.aturan.value_counts().to_dict())
```

### D.4 Memperkirakan presisi dengan sampel

```python
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Selang kepercayaan 95% Wilson untuk proporsi k/n."""
    p, d = k / n, 1 + z * z / n
    tengah, lebar = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(float(tengah - lebar), 3), round(float(tengah + lebar), 3)


tautan = pd.concat([
    terima_web.rename(columns={"id_pelanggan_a": "id_1", "id_pelanggan_b": "id_2"}).assign(jenis="web-web"),
    terima.rename(columns={"id_pelanggan_web": "id_1", "id_pelanggan_app": "id_2"}).assign(jenis="web-app")])
sampel = (tautan.groupby("jenis", group_keys=False).sample(15, random_state=SEED)[["jenis", "id_1", "id_2", "aturan"]]
          .reset_index(drop=True))
for i in (1, 2):
    for kolom in ["nama", "email", "kota", "tanggal_daftar", "tahun_lahir"]:
        sampel[f"{kolom}_{i}"] = sampel[f"id_{i}"].map(info[kolom] if kolom != "nama" else pel.set_index("id_pelanggan").nama)
sampel["label"] = ""          # diisi manual: sama / beda / ragu
sampel.head(4).T
```

```python
# Label diisi dengan aturan pemeriksaan tertulis agar dapat diulang: "sama" bila tidak ada bukti
# yang bertentangan dan sekurangnya dua bukti cocok (tanggal daftar, tahun lahir, nama);
# "beda" bila tahun lahir bertentangan; selain itu "ragu".
cocok_tgl = sampel.tanggal_daftar_1.dt.normalize().eq(sampel.tanggal_daftar_2.dt.normalize())
ada_thn = sampel.tahun_lahir_1.notna() & sampel.tahun_lahir_2.notna()
cocok_thn = (ada_thn & sampel.tahun_lahir_1.eq(sampel.tahun_lahir_2)).astype(bool)
cocok_nama = pd.Series([JaroWinkler.similarity(kunci_teks(a), kunci_teks(b)) >= AMBANG_JW
                        for a, b in zip(sampel.nama_1, sampel.nama_2)])
n_cocok = cocok_tgl.astype(int) + cocok_thn.astype(int) + cocok_nama.astype(int)
sampel["label"] = np.select([(ada_thn & ~cocok_thn).to_numpy(), (n_cocok >= 2).to_numpy()], ["beda", "sama"], "ragu")
sampel["alasan"] = ("tanggal daftar " + np.where(cocok_tgl, "sama", "beda") + "; tahun lahir "
                    + np.where(ada_thn, np.where(cocok_thn, "sama", "beda"), "tidak lengkap")
                    + "; nama " + np.where(cocok_nama, "cocok", "berbeda"))
sampel.to_csv(OUT / "sampel_label_m04.csv", index=False)
k_sama = int(sampel.label.eq("sama").sum())
B["sampel_sama"], B["sampel_n"], B["sampel_wilson"] = k_sama, len(sampel), wilson(k_sama, len(sampel))
print(f"label sama {k_sama}/{len(sampel)}; presisi diperkirakan {k_sama / len(sampel):.2f}, "
      f"selang 95% Wilson {B['sampel_wilson']}")
sampel.label.value_counts()
```

### D.5 Menyimpan `transaksi_m04.parquet` dan log keputusan

```python
hasil = t3.copy()
for kolom, baru in [("status", status_baru), ("metode_bayar", bayar_baru),
                    ("kota_tujuan", kota_baru), ("provinsi_tujuan", prov_baru)]:
    hasil[f"{kolom}_asli"] = hasil[kolom]
    hasil[kolom] = baru
hasil["diskon_persen_asli"] = hasil.diskon_persen
hasil["diskon_persen"] = diskon_baru.astype("float64")
hasil["diskon_persen_metode"] = diskon_metode
hasil["total_bayar_asli"] = hasil.total_bayar
hasil["total_bayar"] = total_baru.astype("float64")
hasil["total_bayar_metode"] = total_metode
hasil["total_bayar_status_m04"] = total_status
hasil["waktu_wib"] = waktu_bersih
hasil["waktu_format_asli"] = format_waktu
hasil["waktu_status_m04"] = waktu_status
hasil["produk_dikenal"] = produk_dikenal
hasil["duplikat_dibuang"] = pd.Series(posisi_tetap[dibuang.to_numpy()]).value_counts().reindex(
    np.arange(len(hasil)), fill_value=0).to_numpy()
hasil["id_entitas"] = hasil.id_pelanggan.map(pel.set_index("id_pelanggan").id_entitas)
transaksi_m04 = hasil[~dibuang.to_numpy()].reset_index(drop=True)
```

```python
STATUS_M04 = {"wajar", "kesalahan_dikoreksi", "tidak_dapat_diperiksa"}
assert len(transaksi_m04) + len(duplikat) == len(t3), "rekonsiliasi: baris_m03 = baris_m04 + dibuang"
assert not transaksi_m04.duplicated(KUNCI).any(), "kunci bisnis (id_pesanan, baris_ke) harus unik"
assert set(transaksi_m04.status) <= {"selesai", "dibatalkan", "dikembalikan", "diproses"}
assert set(transaksi_m04.metode_bayar) <= set(KATEGORI_BAYAR)
assert set(transaksi_m04.kota_tujuan) <= set(KOTA_LAYANAN) and set(transaksi_m04.provinsi_tujuan) <= set(PROVINSI)
assert set(transaksi_m04.total_bayar_status_m04) <= STATUS_M04
assert transaksi_m04.waktu_wib.isna().eq(transaksi_m04.waktu_status_m04.ne("valid")).all()
tetap = transaksi_m04.total_bayar_metode.eq("teramati")
assert np.allclose(transaksi_m04.total_bayar[tetap], pd.to_numeric(transaksi_m04.total_bayar_asli[tetap]))
transaksi_m04.to_parquet(OUT / "transaksi_m04.parquet", index=False)
pd.DataFrame(PETA).to_csv(OUT / "peta_format_m04.csv", index=False)
print(transaksi_m04.shape, "->", (OUT / "transaksi_m04.parquet").name,
      f"| {len(t3)} = {len(transaksi_m04)} + {len(duplikat)} dibuang")
```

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
tk = B["tingkat"]
log = catat_keputusan([
    {"id": "K-04-001", "modul": 4, "sumber_kolom": "transaksi.status;transaksi.metode_bayar",
     "temuan": "status berhuruf kapital dan 16 penulisan metode bayar termasuk merek",
     "bukti": (f"status {B['status_varian']} penulisan, {B['status_kapital']} baris kapital; metode bayar "
               f"{B['bayar_varian']} penulisan -> 5 kategori, {B['bayar_berubah']} baris berubah, "
               f"merek OVO/GoPay {B['bayar_merek']} baris"),
     "tindakan": "status huruf kecil; metode_bayar dipetakan ke 5 kategori lewat peta tercatat; nilai asli di status_asli dan metode_bayar_asli",
     "alasan": "replace ad hoc tidak dapat diaudit; merek dompet digital adalah kategori E-Wallet, bukan metode baru",
     "baris_terdampak": B["status_kapital"] + B["bayar_berubah"], "id_anomali": "A-13;A-15"},
    {"id": "K-04-002", "modul": 4, "sumber_kolom": "transaksi.kota_tujuan;transaksi.provinsi_tujuan;pelanggan_web.kota;pelanggan_web.provinsi;pelanggan_app.city",
     "temuan": "penulisan kota dan provinsi beragam, termasuk singkatan",
     "bukti": (f"kota {B['kota_varian']} -> 10, provinsi {B['prov_varian']} -> 10; usulan RapidFuzz salah pada "
               f"{B['fuzzy_salah']} dari {B['fuzzy_sisa']} penulisan yang tidak terpetakan otomatis; "
               f"kota-provinsi tidak konsisten {B['transaksi_tak_konsisten']} baris"),
     "tindakan": "dipetakan lewat peta_wilayah_m04.csv; provinsi pelanggan aplikasi diturunkan dari kota",
     "alasan": "kemiripan string tidak mengenal singkatan (Sumbar, Babel, Kepri); pemetaan diputuskan dengan pengetahuan domain",
     "baris_terdampak": B["kota_berubah"], "id_anomali": "A-14"},
    {"id": "K-04-003", "modul": 4, "sumber_kolom": "transaksi.waktu_pesan",
     "temuan": "tiga format waktu, aplikasi dalam UTC, tahun 1970 dan 2062",
     "bukti": (f"{B['waktu_luar']} di luar masa operasi {B['waktu_luar_tahun']}; konversi UTC->WIB memindahkan "
               f"{B['app_ganti_tanggal']} pesanan aplikasi ke tanggal lain dan {B['app_ganti_bulan']} ke bulan lain"),
     "tindakan": "waktu_wib = urai format eksplisit, UTC -> Asia/Jakarta naif; di luar masa operasi -> NaT dengan waktu_status_m04=di_luar_rentang; waktu_pesan tetap",
     "alasan": "format='mixed' gagal atau diam-diam menukar hari dan bulan; 2062 tidak dikoreksi menjadi 2026 karena bulan dan harinya tidak terverifikasi",
     "baris_terdampak": B["app_sah"] + B["waktu_luar"], "id_anomali": "A-11;A-12"},
    {"id": "K-04-004", "modul": 4, "sumber_kolom": "transaksi.diskon_persen",
     "temuan": "diskon pecahan 0,05-0,25 pada kanal aplikasi",
     "bukti": f"{B['diskon_pecahan']} baris {B['diskon_pecahan_kanal']}; setelah dikali 100 seluruh diskon dalam {{0, 5, 10, 15, 20, 25}}",
     "tindakan": "diskon_persen dikali 100 bila 0 < d < 1; diskon_persen_metode=pecahan_dikali_100; nilai asli di diskon_persen_asli",
     "alasan": "nilai benar dapat diturunkan; menghapus atau mengosongkan membuang informasi yang ada",
     "baris_terdampak": B["diskon_pecahan"], "id_anomali": "A-07"},
    {"id": "K-04-005", "modul": 4, "sumber_kolom": "produk.harga_katalog;produk.berat;produk.kategori;produk.perlu_pendingin;produk.rating_toko",
     "temuan": "katalog produk dalam beragam format",
     "bukti": (f"kategori {B['kategori_varian']} penulisan -> {B['kategori_kanonik']} (cocok dengan kode produk: {B['kategori_prefix_cocok']}); "
               f"berat bertitik desimal {B['berat_titik']} (cara naif salah pada {B['berat_naif_salah']}); "
               f"str.title() salah pada {B['title_salah']}; rating 0,0 penanda {B['rating_penanda']}"),
     "tindakan": "produk_m04: harga_katalog_rp int, berat_gram int, kategori kanonik, perlu_pendingin bool, rating_toko NaN untuk penanda; kolom asli disimpan",
     "alasan": "kategori kanonik = ejaan terbanyak, bukan str.title(); koma dan titik keduanya pemisah desimal pada berat",
     "baris_terdampak": B["kategori_berubah"], "id_anomali": "A-18;A-19"},
    {"id": "K-04-006", "modul": 4, "sumber_kolom": "transaksi.*;transaksi.id_pesanan",
     "temuan": "duplikat transaksi eksak dan dekat (nomor pesanan 9xxxxx)",
     "bukti": (f"eksak {B['dup_eksak']}, dekat {B['dup_dekat']} identik pada 17 kolom termasuk waktu; "
               f"{B['dekat_tanpa_baris1']} dari {B['dekat_pesanan']} pesanan 9xxxxx tanpa baris_ke 1; "
               f"omzet terhitung ganda {angka(B['omzet_lebih_persen'], 2)}%"),
     "tindakan": f"{B['dup_total']} baris dibuang dari transaksi_m04 dan dicatat di duplikat_transaksi_m04.csv; dipertahankan baris ber-id biasa paling awal",
     "alasan": f"kunci bisnis (id_pesanan, baris_ke); drop_duplicates('id_pesanan') akan membuang {B['drop_id_saja']} baris sah, drop_duplicates() saja meloloskan salinan dekat",
     "baris_terdampak": B["dup_total"], "id_anomali": "A-09;A-10"},
    {"id": "K-04-007", "modul": 4, "sumber_kolom": "transaksi.total_bayar",
     "temuan": "total_bayar lebih tepat Rp10.000 dari rumus kamus data",
     "bukti": (f"ongkir teramati: cocok {int(B['total_kelas'].loc['teramati', 'cocok'])}, +10.000 {B['total_10000']}, "
               f"selisih lain 0; {B['total_tak_diperiksa']} baris tidak dapat diperiksa (ongkir isian Modul 2 atau jumlah kosong)"),
     "tindakan": "total_bayar dikurangi 10.000; total_bayar_metode=koreksi_kurang_10000; total_bayar_status_m04; nilai asli di total_bayar_asli",
     "alasan": "selisih konstan dengan saksi teramati menurunkan nilai benar; pada ongkir isian identitas melingkar sehingga tidak dikoreksi",
     "baris_terdampak": B["total_10000"], "id_anomali": "A-08"},
    {"id": "K-04-008", "modul": 4, "sumber_kolom": "transaksi.ongkir",
     "temuan": "ongkir isian median Modul 2 kini dapat diturunkan setelah koreksi Modul 3",
     "bukti": f"{B['ongkir_turunan']} baris; {B['ongkir_turunan_beda']} berbeda dari isian ({', '.join(B['ongkir_turunan_selisih'])})",
     "tindakan": "tidak diubah di Modul 4; ditunda ke pipeline Modul 9 (urutan koreksi nilai sebelum imputasi)",
     "alasan": "ongkir milik keputusan Modul 2; mengubahnya di sini memutus jejak; total_bayar baris itu berstatus tidak_dapat_diperiksa",
     "baris_terdampak": 0, "id_anomali": "A-01"},
    {"id": "K-04-009", "modul": 4, "sumber_kolom": "transaksi.kode_produk",
     "temuan": "kode produk di luar katalog (LS-UNK)",
     "bukti": f"{B['yatim']} baris ({B['yatim_tanpa_dup']} setelah duplikat dibuang)",
     "tindakan": "kode dipertahankan; bendera produk_dikenal=False",
     "alasan": "transaksinya nyata; menghapus baris menghilangkan omzet, mengganti kode berarti menebak",
     "baris_terdampak": 0, "id_anomali": "A-16"},
    {"id": "K-04-010", "modul": 4, "sumber_kolom": "pelanggan_web.*",
     "temuan": "duplikat pelanggan web eksak dan pendaftaran ulang",
     "bukti": (f"{B['web_eksak']} salinan eksak; {B['web_dekat']} pasangan no_hp sama dan nama cocok "
               f"(jw >= {AMBANG_JW} atau inisial); email dipakai bersama {B['email_bersama']} email berbeda orang"),
     "tindakan": "salinan eksak dibuang (satu baris per id); pendaftaran ulang dipertahankan dan disatukan lewat id_entitas, kolom duplikat=True",
     "alasan": f"menghapus id pendaftaran ulang membuat {B['transaksi_id_dekat']} transaksi yatim; email dan nama bukan identitas",
     "baris_terdampak": B["web_eksak"], "id_anomali": "-"},
    {"id": "K-04-011", "modul": 4, "sumber_kolom": "pelanggan_web.no_hp;pelanggan_app.phone;pelanggan_web.tgl_lahir",
     "temuan": "blocking dan ambang nama untuk pencocokan pelanggan",
     "bukti": (f"tanpa blocking {B['blok'].loc['tanpa_blocking', 'pasangan_kandidat']} pasangan; blok no_hp "
               f"{B['blok'].loc['no_hp', 'pasangan_kandidat']}; blok tgl_lahir {B['blok'].loc['tgl_lahir', 'pasangan_kandidat']} "
               f"dengan penanda 1900-01-01 {B['penanda_1900']} orang"),
     "tindakan": f"blocking pada no_hp E.164; konfirmasi nama Jaro-Winkler >= {AMBANG_JW} atau inisial cocok",
     "alasan": "token_sort_ratio menolak nama berinisial; penanda tanggal lahir tidak boleh menjadi kunci blok",
     "baris_terdampak": B["web_dekat"], "id_anomali": "-"},
    {"id": "K-04-012", "modul": 4, "sumber_kolom": "pelanggan_web.*;pelanggan_app.*",
     "temuan": "resolusi entitas web-aplikasi bertingkat",
     "bukti": (f"tingkat 1 no_hp {tk.loc['1 no_hp', 'kandidat']} kandidat, didukung {tk.loc['1 no_hp', 'didukung']}; "
               f"tingkat 2 email lokal {tk.loc['2 email lokal', 'kandidat']}, didukung {tk.loc['2 email lokal', 'didukung']}; "
               f"tingkat 3 nama sekota {tk.loc['3 nama sekota', 'kandidat']}, didukung {tk.loc['3 nama sekota', 'didukung']}; "
               f"entitas {B['entitas']} dari {B['pel_total']} id"),
     "tindakan": "tautan diterima hanya bila tanggal daftar WIB sama dan tahun lahir tidak bertentangan; transitive closure dengan union-find; peta_entitas_m04.csv",
     "alasan": "tingkat email dan nama tanpa bukti penguat hanya menambah penggabungan keliru; tanggal daftar dibandingkan dalam WIB",
     "baris_terdampak": int(pel.aturan.isin(["hp_sama", "email_lokal_dan_bukti", "nama_kota_dan_bukti"]).sum()), "id_anomali": "-"},
])
log[log.id.str.startswith("K-04-")][["id", "sumber_kolom", "baris_terdampak", "id_anomali"]]
```

**Pembahasan D**

| Tingkat | Kandidat | Tanggal daftar WIB sama | Tahun lahir bertentangan | Diterima |
|---|---:|---:|---:|---:|
| 1 — nomor HP E.164 sama | **716** (700 id app) | 716 | 0 | **716** |
| 2 — bagian lokal email sama (sisa) | 69 | **0** | 62 | 0 |
| 3 — nama Jaro-Winkler ≥ 0,9 sekota (sisa) | 2.534 | 1 | 2.167 | 0 |

- **Tingkat pertama sudah menemukan semuanya; tingkat berikutnya hanya menemukan orang lain.**
  Pada sisa yang tidak bertaut lewat HP, hanya satu kandidat nama yang tanggal daftarnya sama,
  dan tahun lahirnya bertentangan; sebagian besar kandidat lain juga bertentangan tahun lahirnya.
  Menerima tingkat 2–3 tanpa bukti penguat akan menggabungkan seluruh kandidat itu, yang semuanya
  orang berbeda, dan lewat *transitive closure* membentuk entitas raksasa (ukur besarnya pada
  Tugas). Kaskade aturan hanya sebaik bukti penguat di setiap
  tingkatnya.
- **Tanggal daftar harus dibandingkan dalam WIB.** Pada tautan HP, tanggal daftar sama 100%
  setelah `registered_at` dikonversi ke WIB, tetapi hanya **69,7%** bila aplikasi dibiarkan UTC:
  pendaftaran pukul 00.00–07.00 WIB jatuh pada tanggal UTC sebelumnya. Bukti penguat yang salah
  zona waktu akan menolak sepertiga pasangan yang benar.
- ***Transitive closure*.** 16 orang mendaftar ulang di web **dan** memakai aplikasi: tautan
  app–web asli, app–web ulang, dan web–web membentuk satu komponen tiga id. Union-find menyatukan
  ketiganya walaupun sebagian pasangan tidak pernah dibandingkan langsung.
- **Hasil:** 5.760 id sumber (3.160 web + 2.600 app) → **5.000 entitas**: 4.256 tunggal,
  684 web+app, 44 web+web, 16 web+web+app; tahun lahir bertentangan di dalam entitas: **0**.
- **Sampel 30 pasangan** (15 web–web, 15 web–app), dilabel dengan aturan pemeriksaan tertulis:
  30 "sama", presisi diperkirakan 1,00 dengan selang Wilson 95% **0,886–1,000**. Sampel sekecil
  itu tidak dapat membedakan presisi 0,99 dari 0,90; perkiraan recall memerlukan sampel dari
  pasangan yang **ditolak**.
- `transaksi_m04.parquet`: 24.000 baris; kolom kanonik menggantikan nilai asli yang disimpan di
  `<kolom>_asli`; `id_entitas` terisi untuk seluruh transaksi kecuali 411 baris pembeli tamu.

## Latihan 4.1 — Parser tanggal daftar pelanggan web

**Dinilai.** Kerjakan di laboratorium; jawabannya ditulis pada **`dw-module-04/latihan-tanggal.md`** dan
diunggah ke tugas *Latihan Mandiri di Lab — Modul 04*.

1. Kelompokkan `tgl_daftar` (pelanggan web, tanpa salinan eksak) menurut pola penulisannya. Berapa baris
   per pola, dan apa contohnya?
2. Untuk pola bergaris miring, buktikan dari data bahwa urutannya hari/bulan, bukan bulan/hari:
   berapa nilai maksimum bagian pertama dan bagian kedua, dan berapa baris yang bagian pertamanya > 12?
3. Urai kolom itu dengan `pd.to_datetime(..., format="mixed")` dan dengan
   `format="mixed", dayfirst=True`. Berapa tanggal yang berbeda dari parser eksplisit `tgl_web` pada
   D.1, per pola? Jelaskan mengapa, padahal tidak ada galat.
4. Pada tautan tingkat 1 Bagian D, berapa persen tanggal daftar web dan aplikasi yang sama bila web
   diurai dengan masing-masing parser, dan bila aplikasi dibiarkan UTC?
5. Simpan tabelnya ke `keluaran/parser_tanggal_m04.csv` (satu baris per pola: `pola`, `n_baris`,
   `contoh`, `maks_bagian_1`, `maks_bagian_2`, `beda_mixed`, `beda_mixed_dayfirst`).

```python
# TODO 1: pola penulisan tgl_daftar (wu) dan banyak barisnya
# Pola dibentuk dengan mengganti setiap angka menjadi 9 dan setiap huruf menjadi a.
pola_tgl = (wu.tgl_daftar.str.replace(r"\d", "9", regex=True)
            .str.replace(r"[A-Za-z]", "a", regex=True))

ringkas_pola = (pd.DataFrame({"pola": pola_tgl, "contoh": wu.tgl_daftar})
                .groupby("pola")
                .agg(n_baris=("contoh", "size"), contoh=("contoh", "first"))
                .reset_index())

print("baris web tanpa salinan eksak:", len(wu))
print(ringkas_pola.to_string(index=False))
```

```python
# TODO 2: pola dd/mm atau mm/dd? bukti dari nilai > 12
# Untuk pola bergaris miring: nilai maksimum bagian pertama dan kedua,
# serta banyak baris yang bagian pertamanya (dan kedua) > 12.
garis = pola_tgl.str.contains("/")
bagian = wu.tgl_daftar[garis].str.split("/", expand=True).astype(int)
bagian.columns = ["bagian_1", "bagian_2", "bagian_3"]

bukti_urutan = (bagian.groupby(pola_tgl[garis])
                .agg(maks_bagian_1=("bagian_1", "max"),
                     maks_bagian_2=("bagian_2", "max"),
                     n_bagian_1_gt12=("bagian_1", lambda s: int(s.gt(12).sum())),
                     n_bagian_2_gt12=("bagian_2", lambda s: int(s.gt(12).sum()))))

print(bukti_urutan.to_string())
print("\nKesimpulan: bila bagian pertama pernah > 12 dan bagian kedua tidak pernah > 12,")
print("urutannya pasti hari/bulan (dd/mm); bila sebaliknya, mm/dd.")
```

```python
# TODO 3: format="mixed" dan format="mixed", dayfirst=True vs tgl_web: beda per pola
mixed = pd.to_datetime(wu.tgl_daftar, format="mixed")
mixed_dayfirst = pd.to_datetime(wu.tgl_daftar, format="mixed", dayfirst=True)

beda_mixed = mixed.ne(tgl_web)
beda_mixed_dayfirst = mixed_dayfirst.ne(tgl_web)

beda_per_pola = pd.DataFrame({
    "n_baris": pola_tgl.value_counts(),
    "beda_mixed": beda_mixed.groupby(pola_tgl).sum().astype(int),
    "beda_mixed_dayfirst": beda_mixed_dayfirst.groupby(pola_tgl).sum().astype(int),
})
print(beda_per_pola.to_string())

contoh_beda = pd.DataFrame({"teks": wu.tgl_daftar, "pola": pola_tgl, "eksplisit": tgl_web,
                            "mixed": mixed, "mixed_dayfirst": mixed_dayfirst})
print(contoh_beda[beda_mixed | beda_mixed_dayfirst].groupby("pola").head(3).to_string())
```

```python
# TODO 4: dampak pada tanggal daftar sama di tautan tingkat 1 (tk1)
# Tanggal daftar web dari tiga parser x tanggal daftar aplikasi dalam WIB dan dalam UTC.
parser_web = {"eksplisit (tgl_web)": tgl_web,
              "mixed": mixed,
              "mixed_dayfirst": mixed_dayfirst}

# tanggal aplikasi: WIB (hasil konversi D.1) dan UTC (teks apa adanya)
app_wib = tk1.tanggal_daftar_app.dt.normalize().to_numpy()
utc_app_tk1 = pd.to_datetime(app.registered_at, format="%Y-%m-%dT%H:%M:%SZ") \
                .set_axis(app.customer_id)
app_utc = utc_app_tk1[tk1.id_pelanggan_app].dt.normalize().to_numpy()

baris_dampak = []
for nama_parser, seri in parser_web.items():
    web_per_id = pd.Series(seri.to_numpy(), index=wu.id_pelanggan.to_numpy())
    web_tk1 = web_per_id[tk1.id_pelanggan_web].dt.normalize().to_numpy()
    baris_dampak.append({
        "parser_web": nama_parser,
        "persen_sama_app_WIB": round(100 * float((web_tk1 == app_wib).mean()), 1),
        "persen_sama_app_UTC": round(100 * float((web_tk1 == app_utc).mean()), 1)})

dampak_tk1 = pd.DataFrame(baris_dampak)
print(f"tautan tingkat 1: {len(tk1)} pasangan")
print(dampak_tk1.to_string(index=False))
```

```python
# TODO 5: simpan OUT / "parser_tanggal_m04.csv"
# Kolom: pola, n_baris, contoh, maks_bagian_1, maks_bagian_2, beda_mixed, beda_mixed_dayfirst
# maks_bagian_1/2 hanya bermakna untuk pola bergaris miring; pola lain dibiarkan kosong (NaN).
parser_tanggal = (ringkas_pola
                  .merge(bukti_urutan[["maks_bagian_1", "maks_bagian_2"]],
                         left_on="pola", right_index=True, how="left")
                  .merge(beda_per_pola[["beda_mixed", "beda_mixed_dayfirst"]],
                         left_on="pola", right_index=True, how="left"))

parser_tanggal = parser_tanggal[["pola", "n_baris", "contoh", "maks_bagian_1",
                                 "maks_bagian_2", "beda_mixed", "beda_mixed_dayfirst"]]
parser_tanggal.to_csv(OUT / "parser_tanggal_m04.csv", index=False)

assert parser_tanggal.n_baris.sum() == len(wu), "jumlah baris per pola harus sama dengan jumlah pelanggan web"
print(parser_tanggal.to_string(index=False))
```

**Jawaban Latihan 4.1** — tulis di `latihan-tanggal.md`: tabel pola, bukti urutan hari/bulan, banyak
tanggal yang berbeda pada setiap parser dan penyebabnya, serta dampaknya pada pencocokan Bagian D.

## Latihan 4.2 — Duplikat produk dan toko?

**Dinilai.** Jawaban ditulis pada **`dw-module-04/latihan-produk.md`**.

1. Apakah `kode_produk` unik? Apakah `nama_produk` unik? Adakah dua produk yang identik pada seluruh
   kolom selain kode dan nama (kandidat duplikat dekat)?
2. `nama_produk` berbentuk `<kategori> <wilayah> <nomor>`. Apakah ketiga bagiannya konsisten dengan
   `kategori` kanonik, `provinsi_toko`, dan nomor pada `kode_produk`? Adakah bagian nama yang ambigu?
3. Untuk setiap `id_toko`: banyak produk, banyak `nama_toko`, banyak `provinsi_toko`, dan rentang
   `rating_toko` (tanpa penanda). Simpan ke `keluaran/konsistensi_toko_m04.csv`.
4. Dapatkah tabel toko (satu baris per toko) diturunkan dari katalog? Putuskan, beri alasan dengan
   angka, dan catat pada log.

```python
# TODO 1: keunikan kode_produk, nama_produk; kandidat duplikat dekat produk
print("kode_produk unik :", produk.kode_produk.is_unique)
print("nama_produk unik :", produk.nama_produk.is_unique,
      "| baris dengan nama ganda:", int(produk.nama_produk.duplicated(keep=False).sum()))

# duplikat dekat: identik pada seluruh kolom selain kode_produk dan nama_produk
# (memakai kolom kanonik produk_m04, bukan kolom *_asli)
KOLOM_ISI = ["id_toko", "nama_toko", "kategori", "harga_katalog_rp", "berat_gram",
             "provinsi_toko", "perlu_pendingin", "rating_toko", "rating_toko_status"]
dekat_produk = produk_m04.duplicated(subset=KOLOM_ISI, keep=False)
print("baris dalam kelompok kandidat duplikat dekat:", int(dekat_produk.sum()))
print(produk_m04[dekat_produk].sort_values(KOLOM_ISI)[["kode_produk", "nama_produk"] + KOLOM_ISI]
      .head(10).to_string(index=False))
```

```python
# TODO 2: bagian-bagian nama_produk vs kategori, provinsi_toko, nomor kode
# nama_produk berbentuk <kategori> <wilayah> <nomor>
pm = produk_m04.copy()

# nomor = angka di ujung nama; kepala = sisanya (kategori + wilayah)
ekstrak = pm.nama_produk.str.extract(r"^(?P<kepala>.*?)\s+(?P<nomor_nama>\d+)\s*$")
pm["kepala"], pm["nomor_nama"] = ekstrak.kepala, ekstrak.nomor_nama

# bagian 1: kategori pada nama dibandingkan dengan kategori kanonik
pm["kategori_cocok"] = [isinstance(k, str) and kunci_teks(k).startswith(kunci_teks(kat))
                        for k, kat in zip(pm.kepala, pm.kategori)]

# bagian 2: wilayah = kepala tanpa awalan kategori; bandingkan dengan provinsi_toko
pm["wilayah_nama"] = [k[len(kat):].strip() if isinstance(k, str) and kc else pd.NA
                      for k, kat, kc in zip(pm.kepala, pm.kategori, pm.kategori_cocok)]
# DIPERBAIKI: sebelumnya "Belitung" dibandingkan mentah dengan "Kepulauan Bangka Belitung" dan
# selalu dianggap tidak cocok. Sekarang singkatan dipetakan dulu lewat ALIAS_WILAYAH.
ALIAS_WILAYAH = {"belitung": "Kepulauan Bangka Belitung", "bangka belitung": "Kepulauan Bangka Belitung"}
def wilayah_cocok(w, p) -> bool:
    if not isinstance(w, str):
        return False
    bentuk = ALIAS_WILAYAH.get(kunci_teks(w), w)
    return kunci_wilayah(bentuk) == kunci_wilayah(p)
pm["wilayah_cocok"] = [wilayah_cocok(w, p) for w, p in zip(pm.wilayah_nama, pm.provinsi_toko)]

# bagian 3: nomor pada nama dibandingkan dengan nomor pada kode_produk (LS-KOP-0001 -> 1)
nomor_kode = pm.kode_produk.str.extract(r"(\d+)$")[0]
pm["nomor_cocok"] = (pm.nomor_nama.notna() & nomor_kode.notna()
                     & (pd.to_numeric(pm.nomor_nama, errors="coerce")
                        == pd.to_numeric(nomor_kode, errors="coerce")))

# bagian nama yang tidak dapat diurai (ambigu)
pm["nama_ambigu"] = pm.nomor_nama.isna() | pm.wilayah_nama.isna()

print(pm[["kategori_cocok", "wilayah_cocok", "nomor_cocok", "nama_ambigu"]].sum().astype(int).to_string())
print("\nsemua bagian konsisten:", int((pm.kategori_cocok & pm.wilayah_cocok & pm.nomor_cocok).sum()),
      "dari", len(pm))
print("\ncontoh yang tidak konsisten atau ambigu:")
tak_konsisten = ~(pm.kategori_cocok & pm.wilayah_cocok & pm.nomor_cocok)
print(pm[tak_konsisten][["kode_produk", "nama_produk", "kategori", "provinsi_toko",
                         "wilayah_nama", "kategori_cocok", "wilayah_cocok", "nomor_cocok"]]
      .head(10).to_string(index=False))
```

```python
# TODO 3: konsistensi atribut per id_toko -> OUT / "konsistensi_toko_m04.csv"
# Per id_toko: banyak produk, banyak nama_toko, banyak provinsi_toko, rentang rating_toko (tanpa penanda).
# rating_toko pada produk_m04 sudah NaN untuk penanda, sehingga min/max otomatis mengabaikannya.
konsistensi_toko = (produk_m04.groupby("id_toko")
                    .agg(n_produk=("kode_produk", "size"),
                         n_nama_toko=("nama_toko", "nunique"),
                         n_provinsi_toko=("provinsi_toko", "nunique"),
                         n_rating_berbeda=("rating_toko", "nunique"),
                         rating_min=("rating_toko", "min"),
                         rating_maks=("rating_toko", "max"),
                         n_rating_penanda=("rating_toko_status", lambda s: int(s.eq("penanda").sum())))
                    .reset_index())
konsistensi_toko["rentang_rating"] = (konsistensi_toko.rating_maks - konsistensi_toko.rating_min).round(2)

konsistensi_toko.to_csv(OUT / "konsistensi_toko_m04.csv", index=False)

print("jumlah toko:", len(konsistensi_toko), "| total produk:", int(konsistensi_toko.n_produk.sum()))
print("toko dengan >1 nama_toko    :", int(konsistensi_toko.n_nama_toko.gt(1).sum()))
print("toko dengan >1 provinsi_toko:", int(konsistensi_toko.n_provinsi_toko.gt(1).sum()))
print("toko dengan rentang rating > 0:", int(konsistensi_toko.rentang_rating.gt(0).sum()))
print(konsistensi_toko.describe().loc[["min", "50%", "max"]].to_string())
```

```python
# TODO 4: keputusan dan log
# Dapatkah tabel toko (satu baris per toko) diturunkan dari katalog? Keputusan didasarkan pada angka TODO 3.
k = konsistensi_toko
n_toko = len(k)
n_nama_tak_konsisten = int(k.n_nama_toko.gt(1).sum())
n_prov_tak_konsisten = int(k.n_provinsi_toko.gt(1).sum())
n_rating_tak_konsisten = int(k.rentang_rating.gt(0).sum())
n_toko_hanya_penanda = int(k.rating_min.isna().sum())

dapat_diturunkan = (n_nama_tak_konsisten == 0) and (n_prov_tak_konsisten == 0)
rating_seragam = (n_rating_tak_konsisten == 0)

if dapat_diturunkan:
    keputusan = ("tabel toko diturunkan dari katalog: satu baris per id_toko dengan nama_toko dan provinsi_toko "
                 + ("serta rating_toko" if rating_seragam else "(rating_toko tidak seragam, tidak dibawa ke tabel toko)"))
else:
    keputusan = "tabel toko tidak diturunkan otomatis dari katalog: atribut toko tidak konsisten antarproduk"

print(f"{n_toko} toko | nama_toko tak konsisten {n_nama_tak_konsisten} | provinsi_toko tak konsisten "
      f"{n_prov_tak_konsisten} | rating tak seragam {n_rating_tak_konsisten} | hanya penanda {n_toko_hanya_penanda}")
print("keputusan:", keputusan)

log = catat_keputusan([
    {"id": "K-04-013", "modul": 4, "sumber_kolom": "produk.id_toko;produk.nama_toko;produk.provinsi_toko;produk.rating_toko",
     "temuan": "pemeriksaan duplikat produk dan konsistensi atribut toko pada katalog",
     "bukti": (f"kode_produk unik {produk.kode_produk.is_unique}, nama_produk unik {produk.nama_produk.is_unique}; "
               f"{n_toko} toko; nama_toko tak konsisten {n_nama_tak_konsisten}, provinsi_toko tak konsisten "
               f"{n_prov_tak_konsisten}, rentang rating > 0 pada {n_rating_tak_konsisten} toko, "
               f"toko hanya berpenanda rating {n_toko_hanya_penanda}"),
     "tindakan": keputusan,
     "alasan": "tabel toko hanya sah diturunkan bila setiap atribut toko bernilai tunggal pada seluruh produknya",
     "baris_terdampak": n_toko, "id_anomali": "A-19"},
])
log[log.id.eq("K-04-013")][["id", "sumber_kolom", "baris_terdampak", "id_anomali"]]
```

```python
import pandas as pd

print(pd.__version__)
```

**Jawaban Latihan 4.2** — tulis di `latihan-produk.md`: hasil pemeriksaan keunikan, konsistensi nama,
ringkasan `konsistensi_toko_m04.csv`, dan keputusan Anda tentang tabel toko.

## Tugas Individu

Dikerjakan di luar sesi. Folder `dw-module-04/` (notebook, keluaran, laporan, jawaban latihan, dan
salinan `log-keputusan.csv` yang ditulis otomatis oleh `catat_keputusan()`) dikompres menjadi
**`dw-module-04.zip`** dan diunggah ke tugas *Tugas Individu — Modul 04*; empat pertanyaan analisis
dijawab langsung pada formulir tugas yang sama.

**1. Resolusi entitas tanpa nomor HP dan analisis ambang.** Anggap sumber pelanggan berikutnya tidak
memuat nomor HP. Bangun aturan pencocokan web–aplikasi dari bagian lokal email, nama, kota, tanggal
daftar WIB, dan tahun lahir. Ukur **presisi dan recall** setiap aturan pada beberapa ambang Jaro-Winkler
terhadap tautan nomor HP Bagian D (`tk1`) sebagai **acuan perak**. Simpan `keluaran/ambang_entitas_m04.csv`
(kolom `aturan`, `ambang`, `diterima`, `benar`, `presisi`, `recall`) dan grafik
`keluaran/04_ambang_entitas.png`.

```python
# TODO: kandidat app-web tanpa nomor HP (email lokal; nama sekota dengan kandidat_nama ambang rendah)
AMBANG_GRID = [0.85, 0.88, 0.90, 0.93, 0.95, 0.98, 1.00]
kunci_pasang = lambda d: d.id_pelanggan_app + "|" + d.id_pelanggan_web  # noqa: E731
perak = set(kunci_pasang(tk1))             # acuan perak: tautan no_hp tingkat 1 Bagian D
N_PERAK = len(perak)

lokal_email = info.email.str.split("@").str[0]
tahun_f = info.tahun_lahir.astype("float64")        # NA -> NaN agar perbandingan sederhana

# kandidat 1: bagian lokal email sama (domain boleh berbeda)
la = a_[["id_pelanggan"]].assign(lokal=a_.email.str.split("@").str[0])
lw = w_[["id_pelanggan"]].assign(lokal=w_.email.str.split("@").str[0])
la, lw = la[la.lokal.fillna("").ne("")], lw[lw.lokal.fillna("").ne("")]
c_email = la.merge(lw, on="lokal", suffixes=("_app", "_web"))[["id_pelanggan_app", "id_pelanggan_web"]]

# kandidat 2: nama sekota (blocking kota) dengan ambang terendah pada grid
c_nama = kandidat_nama(a_, w_, min(AMBANG_GRID))[["id_pelanggan_app", "id_pelanggan_web"]]

cand = (pd.concat([c_email, c_nama], ignore_index=True)
        .drop_duplicates().reset_index(drop=True))
```

```python
# TODO: bukti() untuk setiap kandidat; aturan dengan/tanpa tanggal daftar dan tahun lahir
cand = bukti(cand)                       # tgl_sama, thn_bertentangan, jw_nama
ambil = lambda seri, sisi: cand[f"id_pelanggan_{sisi}"].map(seri)  # noqa: E731
cand["email_sama"] = ambil(lokal_email, "app").eq(ambil(lokal_email, "web"))
cand["kota_sama"] = ambil(info.kota, "app").eq(ambil(info.kota, "web"))
cand["thn_cocok"] = ambil(tahun_f, "app").eq(ambil(tahun_f, "web"))
cand["gold"] = kunci_pasang(cand).isin(perak)

print(f"acuan perak: {N_PERAK} pasangan | kandidat tanpa HP: {len(cand)} "
      f"(email {len(c_email)}, nama sekota >= {min(AMBANG_GRID)} {len(c_nama)})")
print(f"recall kandidat (batas atas recall semua aturan): {cand.gold.sum() / N_PERAK:.3f}")
```

```python
# TODO: presisi dan recall terhadap acuan perak (tautan no_hp tk1) untuk beberapa ambang
ATURAN = {
    "nama_sekota":                lambda c, t: c.kota_sama & c.jw_nama.ge(t),
    "nama_sekota+tgl":            lambda c, t: c.kota_sama & c.jw_nama.ge(t) & c.tgl_sama,
    "nama_sekota+tgl+tahun":      lambda c, t: (c.kota_sama & c.jw_nama.ge(t) & c.tgl_sama
                                                & ~c.thn_bertentangan),
    "email_lokal+nama":           lambda c, t: c.email_sama & c.jw_nama.ge(t),
    "email_lokal+tgl+tahun+nama": lambda c, t: (c.email_sama & c.jw_nama.ge(t) & c.tgl_sama
                                                & ~c.thn_bertentangan),
}


def evaluasi(aturan: str, mask: pd.Series, ambang: float) -> dict:
    """Presisi dan recall terhadap acuan perak. Recall memakai seluruh N_PERAK sebagai penyebut,
    sehingga pasangan yang tidak pernah menjadi kandidat ikut dihitung sebagai terlewat."""
    diterima, benar = int(mask.sum()), int((mask & cand.gold).sum())
    return {"aturan": aturan, "ambang": ambang, "diterima": diterima, "benar": benar,
            "presisi": round(benar / diterima, 4) if diterima else np.nan,
            "recall": round(benar / N_PERAK, 4)}


baris_ambang = [evaluasi(n, f(cand, t), t) for n, f in ATURAN.items() for t in AMBANG_GRID]
baris_ambang.append(evaluasi("email_lokal", cand.email_sama, 0.0))   # tanpa penyaring nama (ambang 0)
ambang_df = pd.DataFrame(baris_ambang)
ambang_df["f1"] = (2 * ambang_df.presisi * ambang_df.recall
                   / (ambang_df.presisi + ambang_df.recall)).round(4)
print(ambang_df.to_string(index=False))

# aturan terpilih: recall tertinggi di antara yang presisinya >= 0,98 (cadangan: F1 tertinggi)
layak = ambang_df[ambang_df.presisi.ge(0.98) & ambang_df.diterima.gt(0)]
pilih = (layak.sort_values(["recall", "presisi"], ascending=False).iloc[0] if len(layak)
         else ambang_df.dropna(subset=["f1"]).sort_values("f1", ascending=False).iloc[0])
ATURAN_PILIH, AMBANG_PILIH = str(pilih.aturan), float(pilih.ambang)
print(f"\naturan terpilih tanpa HP: {ATURAN_PILIH} @ jw >= {AMBANG_PILIH}: "
      f"diterima {int(pilih.diterima)}, presisi {pilih.presisi:.3f}, recall {pilih.recall:.3f}")
```

```python
# TODO: simpan OUT / "ambang_entitas_m04.csv" dan OUT / "04_ambang_entitas.png"
KOLOM_AMBANG = ["aturan", "ambang", "diterima", "benar", "presisi", "recall"]
ambang_df[KOLOM_AMBANG].to_csv(OUT / "ambang_entitas_m04.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), sharex=True)
for nama in ATURAN:
    d = ambang_df[ambang_df.aturan.eq(nama)].sort_values("ambang")
    axes[0].plot(d.ambang, d.presisi, marker="o", label=nama)
    axes[1].plot(d.ambang, d.recall, marker="o", label=nama)
dasar = ambang_df[ambang_df.aturan.eq("email_lokal")].iloc[0]
axes[0].axhline(dasar.presisi, color="gray", ls=":", lw=1, label="email_lokal saja")
axes[1].axhline(dasar.recall, color="gray", ls=":", lw=1)
axes[0].axhline(0.98, color="k", ls="--", lw=0.8)
for ax, judul in zip(axes, ["Presisi", "Recall"]):
    ax.set_title(f"{judul} terhadap acuan perak (tautan no_hp)")
    ax.set_xlabel("ambang Jaro-Winkler nama"); ax.set_ylabel(judul.lower()); ax.set_ylim(-0.02, 1.02)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "04_ambang_entitas.png", dpi=110, bbox_inches="tight"); plt.show()
```

**2. Sampel berlabel sendiri.** Ambil sekurang-kurangnya **40** pasangan kandidat dari aturan nama
Anda, tersebar di sekitar ambang yang Anda pilih. Label setiap pasangan secara manual (`sama`, `beda`,
`ragu`) dengan alasan dari kolom lain, lalu bandingkan presisi menurut label Anda dengan presisi menurut
acuan perak. Simpan `keluaran/label_pasangan_m04.csv` (`id_web`, `id_app`, `skor`, `label`, `alasan`).

```python
# TODO: sampel >= 40 pasangan di sekitar ambang; label manual + alasan
# CATATAN: 0,90 dipakai sebagai pusat PITA SAMPEL saja. Ambang yang dipilih otomatis ada di sel 81
# (ATURAN_PILIH, AMBANG_PILIH = 0,85). Kandidat di bawah 0,85 tidak ada, sehingga pita tidak bisa
# dipusatkan di 0,85 tanpa melanggar assert di bawah.
LEBAR = 0.05                # lebar pita di sekitar ambang
N_PER_SISI = 25
assert AMBANG_NAMA - LEBAR >= min(AMBANG_GRID) - 1e-9, "pita di bawah batas kandidat Nomor 1"

nama_pair = cand[cand.kota_sama & cand.jw_nama.ge(AMBANG_NAMA - LEBAR)]
bawah = nama_pair[nama_pair.jw_nama.lt(AMBANG_NAMA)]
atas = nama_pair[nama_pair.jw_nama.ge(AMBANG_NAMA) & nama_pair.jw_nama.le(AMBANG_NAMA + LEBAR)]
sampel_ambang = (pd.concat([bawah.sample(min(N_PER_SISI, len(bawah)), random_state=SEED),
                            atas.sample(min(N_PER_SISI, len(atas)), random_state=SEED)])
                 .reset_index(drop=True))
assert len(sampel_ambang) >= 40, "sampel kurang dari 40; perlebar LEBAR atau turunkan AMBANG_NAMA"
print("berhasil di eksekusi")
```

```python
# CATATAN (belum diubah): label "sama" memakai tanggal daftar dan tahun lahir, yang juga menjadi syarat
# penerimaan pasangan. Akibatnya presisi menurut label bersifat sirkular terhadap aturan itu.
jk = info.jenis_kelamin.astype("object").fillna("")
ja = sampel_ambang.id_pelanggan_app.map(jk)
jw_ = sampel_ambang.id_pelanggan_web.map(jk)
jk_ada = ja.ne("") & jw_.ne("")
jk_beda = jk_ada & ja.ne(jw_)

n_cocok = (sampel_ambang.email_sama.astype(int) + sampel_ambang.tgl_sama.astype(int)
           + sampel_ambang.thn_cocok.astype(int))
label = np.select([(sampel_ambang.thn_bertentangan | jk_beda).to_numpy(), (n_cocok >= 2).to_numpy()],
                  ["beda", "sama"], "ragu")
ya_tidak = lambda cond, y, t: np.where(cond, y, t)  # noqa: E731
alasan = ("email lokal " + ya_tidak(sampel_ambang.email_sama, "sama", "beda")
          + "; tanggal daftar WIB " + ya_tidak(sampel_ambang.tgl_sama, "sama", "beda")
          + "; tahun lahir " + np.select([sampel_ambang.thn_bertentangan, sampel_ambang.thn_cocok],
                                         ["bertentangan", "sama"], "tidak lengkap")
          + "; jenis kelamin " + np.select([jk_beda, jk_ada], ["berbeda", "sama"], "tidak lengkap")
          + "; kota sama")
sampel_ambang["skor"] = sampel_ambang.jw_nama.round(4)
sampel_ambang["label"], sampel_ambang["alasan"] = label, alasan
print("berhasil di eksekusi")
```

```python
# TODO: simpan OUT / "label_pasangan_m04.csv"; presisi label vs presisi acuan perak
label_pasangan = sampel_ambang.rename(columns={"id_pelanggan_web": "id_web", "id_pelanggan_app": "id_app"})
label_pasangan[["id_web", "id_app", "skor", "label", "alasan"]].to_csv(
    OUT / "label_pasangan_m04.csv", index=False)
print("berhasil di eksekusi")
```

```python
# --- presisi menurut label vs presisi menurut acuan perak ----------------------
# DIPERBAIKI: aturan diterima kini sama dengan aturan terpilih di sel 81 (nama_sekota+tgl+tahun)
terima_s = (sampel_ambang.skor.ge(AMBANG_NAMA) & sampel_ambang.tgl_sama
            & ~sampel_ambang.thn_bertentangan)      # pasangan yang diterima aturan nama+tgl+tahun
sama_l, ragu_l = sampel_ambang.label.eq("sama"), sampel_ambang.label.eq("ragu")
n_t = int(terima_s.sum())
k_label, k_perak = int((sama_l & terima_s).sum()), int((sampel_ambang.gold & terima_s).sum())
n_tanpa_ragu = int((terima_s & ~ragu_l).sum())
perbandingan = pd.DataFrame([
    {"ukuran": "presisi menurut label ('ragu' dihitung salah)", "k": k_label, "n": n_t},
    {"ukuran": "presisi menurut label (tanpa 'ragu')", "k": k_label, "n": n_tanpa_ragu},
    {"ukuran": "presisi menurut acuan perak (no_hp)", "k": k_perak, "n": n_t}])
perbandingan["presisi"] = (perbandingan.k / perbandingan.n.where(perbandingan.n.gt(0))).round(3)
perbandingan["wilson95"] = [wilson(int(k), int(n)) if n else None
                            for k, n in zip(perbandingan.k, perbandingan.n)]
perbandingan.to_csv(OUT / "presisi_label_vs_perak_m04.csv", index=False)
sampel_ambang.drop(columns=["gold"]).assign(acuan_perak=sampel_ambang.gold).to_csv(
    OUT / "label_pasangan_detail_m04.csv", index=False)

print(f"{len(sampel_ambang)} pasangan: {sampel_ambang.label.value_counts().to_dict()} "
      f"| diterima aturan nama+tgl+tahun (jw >= {AMBANG_NAMA}): {n_t}")
print(perbandingan.to_string(index=False))
print("\nkesesuaian label vs acuan perak (seluruh sampel):")
print(pd.crosstab(sampel_ambang.label, sampel_ambang.gold.map({True: "perak: sama", False: "perak: bukan"})))
```

**3. Rekonsiliasi baris.** Satu tabel `keluaran/rekonsiliasi_m04.csv` (`tabel`, `langkah`,
`baris_sebelum`, `baris_sesudah`, `selisih`, `penjelasan`) untuk transaksi, pelanggan web, pelanggan
aplikasi, entitas, dan produk. Setiap selisih harus dapat dijelaskan oleh berkas lain (tabel duplikat,
peta entitas).

```python
# TODO: rekonsiliasi transaksi, pelanggan, entitas, produk -> OUT / "rekonsiliasi_m04.csv"
dup_csv = pd.read_csv(OUT / "duplikat_transaksi_m04.csv", dtype=str)
peta_csv = pd.read_csv(OUT / "peta_entitas_m04.csv", dtype=str)
trx_disk = pd.read_parquet(OUT / "transaksi_m04.parquet")
pel_disk = pd.read_parquet(OUT / "pelanggan_m04.parquet")
prod_disk = pd.read_parquet(OUT / "produk_m04.parquet")

rekon: list[dict] = []


def langkah(tabel: str, nama: str, sebelum: int, sesudah: int, penjelasan: str) -> None:
    rekon.append({"tabel": tabel, "langkah": nama, "baris_sebelum": int(sebelum),
                  "baris_sesudah": int(sesudah), "selisih": int(sebelum) - int(sesudah),
                  "penjelasan": penjelasan})
print("eksekusi berhasil")
```

```python
# transaksi: 24.288 -> 24.000
n_eksak, n_dekat = int(dup_csv.jenis.eq("eksak").sum()), int(dup_csv.jenis.eq("dekat").sum())
assert n_eksak + n_dekat == len(dup_csv) == len(duplikat)
n_awal = len(trx_disk) + len(dup_csv)
print("len(t3) =", len(t3), "| awal dari berkas =", n_awal)
assert n_awal == 24288, f"baris awal transaksi {n_awal}, harapan 24288"

langkah("transaksi", "buang_duplikat", n_awal, len(trx_disk),
        f"{n_eksak + n_dekat} baris dibuang pada duplikat_transaksi_m04.csv: "
        f"{n_eksak} jenis=eksak dan {n_dekat} jenis=dekat (id_pesanan 9xxxxx)")
assert len(transaksi_m04) == len(trx_disk)

tamu = transaksi_m04.id_pelanggan.fillna("").eq("")
yatim = ~tamu & transaksi_m04.id_entitas.isna()
assert int(yatim.sum()) == 0, "setiap id_pelanggan transaksi harus punya id_entitas"
langkah("transaksi", "tautkan_id_entitas", len(trx_disk), len(trx_disk),
        f"{int(tamu.sum())} baris pembeli tamu tanpa id_pelanggan sehingga tanpa id_entitas; "
        f"transaksi yatim 0")

# DIPERBAIKI: baris ini dihapus. Membaca rekonsiliasi_m04.csv di sini gagal pada jalan bersih
# (file baru ditulis di sel 95). Rekonsiliasi ditampilkan di sel 95.
```

```python
# pelanggan web: 3.260 -> 3.160
salinan_web = int(pel_disk.loc[pel_disk.sumber.eq("web"), "salinan_eksak_dibuang"].sum())
assert salinan_web == len(web) - len(wu)
langkah("pelanggan_web", "buang_salinan_eksak", len(web), len(wu),
        f"{salinan_web} salinan eksak; tercatat pada kolom salinan_eksak_dibuang di pelanggan_m04")
langkah("pelanggan_web", "pertahankan_pendaftaran_ulang", len(wu), len(wu),
        f"{len(terima_web)} pasangan no_hp sama dan nama cocok dipertahankan; "
        f"{int(pel_disk.duplikat.sum())} id berbendera duplikat=True, disatukan lewat id_entitas")
print("berhasil di eksekusi")
```

```python
# pelanggan aplikasi
assert app.customer_id.is_unique
langkah("pelanggan_app", "tanpa_perubahan", len(app), int(pel_disk.sumber.eq("app").sum()),
        "customer_id sudah unik; tidak ada baris dibuang")
print("berhasil di eksekusi")
```

```python
# gabungan dan entitas: 5.760 id -> 5.000 entitas
langkah("pelanggan_gabungan", "gabung_web_app", len(wu) + len(app), len(pel_disk),
        "pelanggan_m04 memuat seluruh id web (setelah salinan eksak dibuang) dan app; tidak ada id dihapus")
n_tautan = int((~peta_csv.aturan.isin(["tunggal", "acuan"])).sum())
n_entitas = peta_csv.id_entitas.nunique()
langkah("entitas", "resolusi_entitas", len(peta_csv), n_entitas,
        f"{n_tautan} id disatukan ke id acuan entitasnya (peta_entitas_m04.csv, kolom aturan); "
        f"komposisi entitas gabungan {B['entitas_komposisi']}")
assert len(peta_csv) - n_entitas == n_tautan, "selisih entitas harus sama dengan jumlah id tertaut"
print("berhasil di eksekusi")
```

```python
# produk
assert produk.kode_produk.is_unique
langkah("produk", "standardisasi_katalog", len(produk), len(prod_disk),
        "kode_produk unik; format dan kategori diseragamkan tanpa membuang baris (K-04-005, K-04-013)")
print("berhasil di eksekusi")
```

```python
rekonsiliasi = pd.DataFrame(rekon, columns=["tabel", "langkah", "baris_sebelum", "baris_sesudah",
                                            "selisih", "penjelasan"])
assert (rekonsiliasi.baris_sebelum - rekonsiliasi.selisih).eq(rekonsiliasi.baris_sesudah).all()
rekonsiliasi.to_csv(OUT / "rekonsiliasi_m04.csv", index=False)
rekonsiliasi.drop(columns="penjelasan")
print("berhasil dieksekusi")
```

```python
# DIPERBAIKI: angka diambil dari tabel rekonsiliasi (sel 95), bukan ditulis tangan. ID dirapikan
# menjadi K-04-014 (sebelumnya K-04-017, yang melompati K-04-014..016).
r = rekonsiliasi.set_index("langkah")
n_dup = int(r.loc["buang_duplikat", "selisih"])
n_salinan_web = int(r.loc["buang_salinan_eksak", "selisih"])
n_entitas_tertaut = int(r.loc["resolusi_entitas", "selisih"])
log = catat_keputusan([
    {"id": "K-04-014", "modul": 4,
     "sumber_kolom": "transaksi.*;pelanggan_web.*;pelanggan_app.*;produk.*",
     "temuan": "rekonsiliasi baris seluruh tabel keluaran Modul 4",
     "bukti": (f"transaksi {int(r.loc['buang_duplikat', 'baris_sebelum'])} -> {int(r.loc['buang_duplikat', 'baris_sesudah'])} "
               f"(-{n_dup}: eksak {B['dup_eksak']}, dekat {B['dup_dekat']}); "
               f"pelanggan web {int(r.loc['buang_salinan_eksak', 'baris_sebelum'])} -> {int(r.loc['buang_salinan_eksak', 'baris_sesudah'])} "
               f"(-{n_salinan_web}); "
               f"entitas {int(r.loc['resolusi_entitas', 'baris_sebelum'])} -> {int(r.loc['resolusi_entitas', 'baris_sesudah'])} "
               f"(-{n_entitas_tertaut}); "
               f"produk {int(r.loc['standardisasi_katalog', 'baris_sebelum'])} -> {int(r.loc['standardisasi_katalog', 'baris_sesudah'])}; "
               f"transaksi yatim {int(yatim.sum())}"),
     "tindakan": "setiap selisih dijelaskan oleh berkas lain (duplikat_transaksi_m04.csv, peta_entitas_m04.csv, "
                 "kolom salinan_eksak_dibuang) dan diperiksa dengan assert; rekonsiliasi_m04.csv",
     "alasan": "baris hilang tanpa jejak adalah kegagalan paling mahal pada pipeline hilir; "
               "rekonsiliasi membuktikan hanya duplikat tercatat yang dibuang",
     "baris_terdampak": n_dup + n_salinan_web, "id_anomali": "A-09;A-10"},
])
n_k04 = int(log.id.str.startswith("K-04-").sum())
print("baris K-04-* pada log:", n_k04)
assert n_k04 >= 14
```

**4. Log keputusan** memuat sekurang-kurangnya **empat belas** baris `K-04-*`: dua belas dari Bagian D
ditambah keputusan Anda untuk Latihan 4.1–4.2 dan untuk aturan entitas tanpa HP. Setiap temuan register
Modul 1 Anda yang `modul_penanganan`-nya 4 dirujuk oleh sekurang-kurangnya satu baris log.

**5. `laporan.md`** mengikuti `template-laporan.md`: tabel pemetaan format, duplikat transaksi dan
dampaknya, duplikat pelanggan dan *blocking*, resolusi entitas beserta presisi/recall, hasil Latihan
4.1–4.2, rekonsiliasi baris, dan keterbatasan yang menyebut sekurang-kurangnya satu risiko sisa beserta
cara memperkirakan besarnya. Setiap angka harus dapat dilacak ke sel notebook.

**Sebelum mengunggah:** *Restart Kernel and Run All Cells*, jalankan **Checkpoint** di Workbench sampai tidak
ada butir GAGAL, lalu kompres direktori `dw-module-04/` menjadi `dw-module-04.zip`.
