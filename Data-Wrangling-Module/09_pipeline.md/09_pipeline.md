# Modul 9 — Desain Pipeline Integrasi Data

## Daftar Isi

- [Bagian A — Dari notebook ke pipeline](#bagian-a--dari-notebook-ke-pipeline)
  - [A.1 Menyiapkan notebook](#a1-menyiapkan-notebook)
  - [A.2 Kerangka paket `pipeline_lapak/`](#a2-kerangka-paket-pipeline_lapak)
  - [A.3 Dari log keputusan ke langkah pipeline](#a3-dari-log-keputusan-ke-langkah-pipeline)
  - [A.4 DAG: urutan jalan dihitung, bukan ditulis](#a4-dag-urutan-jalan-dihitung-bukan-ditulis)
  - [A.5 Konfigurasi dan urutan langkah pembersihan](#a5-konfigurasi-dan-urutan-langkah-pembersihan)
  - [Pembahasan A](#pembahasan-a)
- [Bagian B — Validasi sebagai kode](#bagian-b--validasi-sebagai-kode)
  - [B.1 Satu aturan, satu objek](#b1-satu-aturan-satu-objek)
  - [B.2 Tiga tindakan: hentikan, karantina, tandai](#b2-tiga-tindakan-hentikan-karantina-tandai)
  - [B.3 Karantina dan rekonsiliasi](#b3-karantina-dan-rekonsiliasi)
  - [B.4 Laporan mutu](#b4-laporan-mutu)
  - [Pembahasan B](#pembahasan-b)
- [Bagian C — Idempoten dan dapat diulang](#bagian-c--idempoten-dan-dapat-diulang)
  - [C.1 Dua run, satu sidik](#c1-dua-run-satu-sidik)
  - [C.2 Sidik isi, bukan sidik berkas](#c2-sidik-isi-bukan-sidik-berkas)
  - [C.3 Metadata run dan lineage](#c3-metadata-run-dan-lineage)
  - [C.4 Uji regresi terhadap Modul 4 dan Modul 6](#c4-uji-regresi-terhadap-modul-4-dan-modul-6)
  - [Pembahasan C](#pembahasan-c)
- [Bagian D — Muat ke *mart*: dimensi dan fakta](#bagian-d--muat-ke-mart-dimensi-dan-fakta)
  - [D.1 Skema bintang di SQLite dan Parquet](#d1-skema-bintang-di-sqlite-dan-parquet)
  - [D.2 Satu definisi omzet, empat angka yang direkonsiliasi](#d2-satu-definisi-omzet-empat-angka-yang-direkonsiliasi)
  - [D.3 Anggota "tidak dikenal" dan atribut yang salah alamat](#d3-anggota-tidak-dikenal-dan-atribut-yang-salah-alamat)
  - [D.4 Waktu per langkah dan tipe hemat memori](#d4-waktu-per-langkah-dan-tipe-hemat-memori)
  - [D.5 Log keputusan](#d5-log-keputusan)
  - [Pembahasan D](#pembahasan-d)
- [Latihan 9.1 — Dari sel monolitik ke fungsi murni dan uji unit](#latihan-91--dari-sel-monolitik-ke-fungsi-murni-dan-uji-unit)
- [Latihan 9.2 — Penjadwalan dan pemantauan](#latihan-92--penjadwalan-dan-pemantauan)
- [Tugas Individu](#tugas-individu)

**Praktikum Data Wrangling (SD25-20007) · Program Studi Sains Data ITERA**

Workbench menyimpan notebook ini di laptop sebagai **`dw-module-09/09_pipeline.ipynb`**. Sel A.2
menulis kerangka paket **`dw-module-09/pipeline_lapak/`** dan **`dw-module-09/config.yaml`** bila
keduanya belum ada; sesudah itu berkas-berkas tersebut milik Anda dan tidak pernah ditimpa. Pipeline
membaca data mentah dari `data/raw/` (panel *Dataset di laptop*, Local Runner menyala) dan profil toko
dari `data/acuan/toko_m07.parquet`. Keluaran acuan Modul 4 dan 6 di `data/acuan/` hanya dipakai sebagai
acuan uji regresi. Berkas `data/acuan/` adalah keluaran acuan yang disediakan, bukan keluaran Anda
sendiri, sehingga kesalahan di modul sebelumnya tidak terbawa ke sini: unduh `data-acuan-modul-09.zip` di
halaman modul dan ekstrak di folder `data-wrangling/`. Buku ajar: Bab 10.6, 11.2, 12, dan 13.1.

| Bagian | Isi notebook ini | Dinilai? |
|---|---|---|
| A–D Prosedur terbimbing | **kode lengkap dan pembahasan**; pipeline berjalan untuk lingkup terbimbing | dijalankan dan lulus checkpoint |
| Latihan 9.1–9.2 | kerangka `TODO` | **ya** — *Latihan Mandiri di Lab* (20% nilai modul) |
| Tugas Individu | kerangka `TODO` di notebook dan di paket | **ya** — *Tugas Individu* (80% nilai modul) |

Lingkup terbimbing: transaksi dan katalog produk, dari data mentah sampai `fakta_penjualan`,
`dim_waktu`, `dim_wilayah`, dan `dim_produk`. Tugas Individu melengkapinya dengan pelanggan
(`dim_pelanggan`, `id_entitas`) dan ringkasan bulanan.

**Aturan main**
1. `data/raw/` dan `data/acuan/` bersifat *read-only*.
2. Keputusan ditulis di paket `pipeline_lapak/` dan `config.yaml`, bukan di sel notebook; notebook hanya menjalankan, memeriksa, dan menjelaskan.
3. Tidak ada baris yang hilang diam-diam: setiap baris masukan sampai ke *mart* atau ke `keluaran/karantina/` beserta alasannya, dan jumlahnya direkonsiliasi.
4. Pipeline aman dijalankan ulang: dua run atas masukan yang sama memberi sidik isi yang sama.
5. Setiap keputusan dicatat pada `log-keputusan.csv` di akar workspace.
6. Sebelum mengumpulkan: *Kernel → Restart Kernel and Run All Cells*, lalu jalankan Checkpoint.

## Bagian A — Dari notebook ke pipeline

### A.1 Menyiapkan notebook

```python
import hashlib
import importlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import replace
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

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "data" / "raw").is_dir()), None)
if ROOT is None:   # dataset mentah belum disiapkan di laptop ini
    raise FileNotFoundError(
        "Folder data/raw/ (dataset mentah) belum ada di folder data-wrangling/. Di aplikasi "
        "DSWorkbench, nyalakan Local Runner lalu tekan Siapkan berkas modul pada modul ini; "
        "dataset disiapkan ke data/raw/. Setelah itu jalankan ulang sel ini.")
MODUL = ROOT / "dw-module-09"      # folder tempat Workbench menyimpan notebook ini
LOG = ROOT / "log-keputusan.csv"
LOG_SEBELUMNYA = [LOG]             # log keputusan Modul 2-8 milik Anda sendiri
OUT = MODUL / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = MODUL / "config.yaml"
SEED = 2026
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)
print("Akar repositori :", ROOT.name)
print("Folder modul    :", MODUL.name, "| pandas", pd.__version__)
```

### A.2 Kerangka paket `pipeline_lapak/`

Pipeline tidak hidup di notebook. Sel-sel berikut menulis kerangka paketnya ke folder modul,
**hanya bila berkasnya belum ada**. Sesudah itu berkas tersebut milik Anda: sunting dengan editor
teks (atau JupyterLab), dan notebook ini tidak akan menimpanya. Untuk memulai ulang satu berkas
dari kerangka, ganti nama berkas lama lalu jalankan sel ini lagi.

Isi kerangka tidak perlu dibaca sekarang; setiap modul dibahas pada bagian yang memakainya.

```python
def tulis_bila_belum_ada(relatif: str, isi: str) -> None:
    """Tulis berkas kerangka HANYA bila belum ada; suntingan Anda tidak pernah ditimpa."""
    path = MODUL / relatif
    if path.exists():
        print(f"sudah ada, tidak diubah : {relatif}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(isi.lstrip("\n"), encoding="utf-8")
    print(f"ditulis                 : {relatif} ({len(isi.splitlines())} baris)")
```

```python
tulis_bila_belum_ada("config.yaml", r'''
# Konfigurasi pipeline Lapak Sumatera -- Modul 9.
# Jalur data_mentah dan sumber_opsional relatif terhadap akar workspace (folder
# leluhur terdekat yang memuat data/raw/); keluaran relatif terhadap folder berkas ini.
versi_konfigurasi: 1
seed: 2026

jalur:
  data_mentah: data/raw
  keluaran: keluaran

sumber_opsional:
  toko_m07: data/acuan/toko_m07.parquet

# Langkah yang aktif. Urutan jalan dihitung dari ketergantungan, bukan dari urutan daftar ini.
# Lingkup terbimbing. Tugas Individu: tambahkan `pelanggan` dan `ringkasan` setelah fungsinya Anda tulis.
langkah: [ekstrak, validasi_masuk, produk, transaksi, deduplikasi, pesanan, mart, validasi_keluar, muat]

# Urutan langkah pembersihan transaksi (K-09-001): format dan koreksi nilai SEBELUM imputasi.
# Urutan modul 2-4 apa adanya: [imputasi_ongkir, koreksi_nilai, format, total_bayar]
urutan_bersihkan: [format, koreksi_nilai, imputasi_ongkir, total_bayar]

masa_operasi:
  awal: "2025-01-01 00:00:00"
  akhir: "2026-06-30 23:59:59"

pola_id_salinan: 'LS-\d{4}-9\d{5}'

penanda:
  tanggal_lahir: "1900-01-01"

ambang:
  rasio_harga_salah: 100        # harga_satuan / harga katalog (K-03-001)
  grosir_minimum: 50            # unit (K-03-005)
  kelipatan_ongkir: 500         # rupiah (K-02-002)
  selisih_total: 10000          # rupiah (K-04-007)
  toleransi_rupiah: 1
  jaro_winkler_nama: 0.85       # web-web, nomor HP sama (K-04-011)
  jaro_winkler_nama_sekota: 0.9 # web-aplikasi tingkat 3 (K-04-012)

kota_layanan:
  Banda Aceh: Aceh
  Medan: Sumatera Utara
  Padang: Sumatera Barat
  Pekanbaru: Riau
  Jambi: Jambi
  Palembang: Sumatera Selatan
  Bengkulu: Bengkulu
  Bandar Lampung: Lampung
  Pangkalpinang: Kepulauan Bangka Belitung
  Batam: Kepulauan Riau

kategori_bayar: [E-Wallet, Transfer Bank, COD, Kartu Kredit, Paylater]

# Penulisan yang tidak dapat dipetakan otomatis (huruf dan spasi) dan diputuskan dengan
# pengetahuan domain. Nilai di luar daftar ini menghentikan pipeline.
peta_khusus:
  metode_bayar:
    EWALLET: E-Wallet
    OVO: E-Wallet
    GoPay: E-Wallet
    transfer: Transfer Bank
    Bayar di Tempat: COD
    CC: Kartu Kredit
  kota:
    Plg: Palembang
    B. Lampung: Bandar Lampung
  provinsi:
    NAD: Aceh
    Sumut: Sumatera Utara
    Sumatra Utara: Sumatera Utara
    Sumbar: Sumatera Barat
    Sumsel: Sumatera Selatan
    Babel: Kepulauan Bangka Belitung
    Kepri: Kepulauan Riau
  perlu_pendingin: {"Ya": true, "Y": true, "1": true, "Tidak": false, "T": false, "0": false}
  jenis_kelamin: {"L": L, "l": L, "Laki-laki": L, "M": L, "male": L,
                  "P": P, "p": P, "Perempuan": P, "F": P, "female": P, "": ""}

# Uji regresi (Bagian C): keluaran pipeline vs keluaran acuan Modul 4 dan 6. Jalur acuan
# relatif terhadap akar workspace; acuan yang tidak ada dilaporkan "lewat", bukan galat.
regresi:
  - {tabel: transaksi, hasil: antara/transaksi_m09.parquet, acuan: data/acuan/transaksi_m04.parquet, kunci: [id_pesanan, baris_ke]}
  - {tabel: produk, hasil: antara/produk_m09.parquet, acuan: data/acuan/produk_m04.parquet, kunci: [kode_produk]}
  - {tabel: pesanan, hasil: antara/pesanan_m09.parquet, acuan: data/acuan/pesanan_m06.parquet, kunci: [id_pesanan]}
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/__init__.py", r'''
"""pipeline_lapak -- pipeline integrasi data Lapak Sumatera (Modul 9).

Dari data mentah (``data/raw/``) sampai *mart* penjualan, tanpa notebook:

    python -m pipeline_lapak --config config.yaml

Setiap modul adalah satu tahap; setiap fungsi di dalamnya murni (menerima tabel,
mengembalikan tabel baru) sehingga dapat diuji sendiri-sendiri.

    konfigurasi   membaca config.yaml dan menyelesaikan jalur
    ekstrak       membaca sumber apa adanya (teks), menyidik berkas masukan
    validasi      aturan mutu sebagai kode, laporan mutu, karantina
    bersihkan     keputusan Modul 2-4 pada transaksi dan katalog produk
    deduplikasi   duplikat transaksi, duplikat pelanggan, resolusi entitas
    integrasi     tabel pesanan, dimensi, fakta, ringkasan bulanan
    muat          Parquet + SQLite, ditulis utuh atau tidak sama sekali
    sidik         sidik isi tabel (bukan sidik berkas)
    alur          DAG langkah, urutan jalan, metadata run, lineage
"""

__version__ = "1.0.0"
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/__main__.py", r'''
"""Antarmuka baris perintah: ``python -m pipeline_lapak --config config.yaml``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import alur, konfigurasi
from .validasi import PelanggaranMutu


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline_lapak",
                                 description="Pipeline Lapak Sumatera: data mentah -> mart penjualan")
    ap.add_argument("--config", required=True, type=Path, help="berkas konfigurasi YAML")
    ap.add_argument("--keluaran", type=Path, default=None,
                    help="folder keluaran pengganti (bawaan: jalur.keluaran pada konfigurasi)")
    ap.add_argument("--urutan", default=None,
                    help="urutan langkah bersihkan pengganti, dipisah koma (untuk percobaan urutan)")
    ap.add_argument("--rencana", action="store_true", help="cetak urutan jalan langkah lalu keluar")
    args = ap.parse_args(argv)

    cfg = konfigurasi.muat(args.config)
    if args.keluaran is not None:
        cfg["_keluaran"] = args.keluaran.resolve()
    if args.urutan:
        cfg["urutan_bersihkan"] = [x.strip() for x in args.urutan.split(",")]
        if cfg["urutan_bersihkan"][-1] != "total_bayar" or set(cfg["urutan_bersihkan"]) != konfigurasi.LANGKAH_BERSIHKAN:
            ap.error("--urutan harus memuat keempat langkah dan diakhiri total_bayar")
    urut = alur.urutan_jalan(list(cfg["langkah"]))
    if args.rencana:
        for i, nama in enumerate(urut, 1):
            print(f"{i:>2}. {nama:<16} tahap {alur.LANGKAH[nama].tahap:<16} butuh {', '.join(alur.LANGKAH[nama].butuh) or '-'}")
        return 0
    try:
        run = alur.jalankan(cfg)
    except PelanggaranMutu as galat:
        print(f"GAGAL (mutu): {galat}", file=sys.stderr)
        print(f"Mart tidak diubah. Lihat {cfg['_keluaran'] / 'mutu_gagal_m09.csv'}", file=sys.stderr)
        return 2
    detik = sum(x["detik"] for x in run["langkah"])
    print(f"run {run['run_id']} {run['status']} | {len(run['langkah'])} langkah, {detik:.1f} detik "
          f"| versi kode {run['versi_kode']}")
    for lapisan in ("antara", "mart", "karantina"):
        print(f"  {lapisan:<10}", ", ".join(f"{t} {n}" for t, n in run["baris"][lapisan].items()) or "-")
    print(f"  sidik keluaran {run['sidik_keluaran'][:16]} -> {cfg['_keluaran']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/konfigurasi.py", r'''
"""Membaca ``config.yaml``: jalur, urutan langkah, ambang, dan tabel pemetaan.

Semua angka dan pemetaan yang pada Modul 2-8 tertulis di sel notebook
dipindahkan ke satu berkas konfigurasi. Kode tahap tidak memuat konstanta
keputusan; ia membaca ``cfg``.
"""
from __future__ import annotations

from pathlib import Path

import yaml

WAJIB = ["jalur", "langkah", "urutan_bersihkan", "masa_operasi", "ambang", "kota_layanan",
         "kategori_bayar", "peta_khusus"]
LANGKAH_BERSIHKAN = {"format", "koreksi_nilai", "imputasi_ongkir", "total_bayar"}


def cari_akar(mulai: Path) -> Path:
    """Akar workspace = folder leluhur terdekat yang memuat ``data/raw/``."""
    for p in [mulai, *mulai.parents]:
        if (p / "data" / "raw").is_dir():
            return p
    raise FileNotFoundError(f"data/raw/ tidak ditemukan di {mulai} maupun folder di atasnya")


def muat(berkas: str | Path) -> dict:
    """Baca konfigurasi, periksa kelengkapannya, dan selesaikan jalur menjadi mutlak.

    Jalur ``data_mentah`` dan ``sumber_opsional`` relatif terhadap akar workspace;
    jalur ``keluaran`` relatif terhadap folder berkas konfigurasi.
    """
    berkas = Path(berkas).resolve()
    with open(berkas, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    kurang = [k for k in WAJIB if k not in cfg]
    if kurang:
        raise KeyError(f"{berkas.name}: kunci wajib tidak ada: {', '.join(kurang)}")
    urut = cfg["urutan_bersihkan"]
    if set(urut) != LANGKAH_BERSIHKAN or len(urut) != len(LANGKAH_BERSIHKAN):
        raise ValueError(f"urutan_bersihkan harus memuat tepat {sorted(LANGKAH_BERSIHKAN)}")
    if urut[-1] != "total_bayar":
        raise ValueError("urutan_bersihkan: total_bayar diperiksa paling akhir (ia butuh diskon, harga, jumlah, "
                         "dan ongkir yang sudah final)")
    folder = berkas.parent
    akar = cari_akar(folder)
    cfg["_berkas"], cfg["_folder"], cfg["_akar"] = berkas, folder, akar
    cfg["_mentah"] = akar / cfg["jalur"]["data_mentah"]
    cfg["_keluaran"] = folder / cfg["jalur"]["keluaran"]
    cfg["_opsional"] = {nama: akar / rel for nama, rel in (cfg.get("sumber_opsional") or {}).items()}
    return cfg
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/ekstrak.py", r'''
"""Tahap ekstrak: membaca sumber apa adanya dan menyidik berkas masukan.

Tidak ada pembersihan di sini. Semua kolom dibaca sebagai teks
(``dtype=str, keep_default_na=False``) agar tidak ada token yang diam-diam
berubah menjadi NaN sebelum tahap validasi melihatnya.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

SUMBER = {"transaksi": "transaksi.csv", "produk": "produk.csv",
          "pelanggan_web": "pelanggan_web.csv", "pelanggan_app": "pelanggan_app.csv"}


def sidik_berkas(path: Path) -> str:
    """SHA-256 isi berkas (byte demi byte)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baca_mentah(cfg: dict) -> dict[str, pd.DataFrame]:
    """Empat berkas CSV mentah sebagai tabel teks. Berhenti bila ada yang tidak ditemukan."""
    tabel = {}
    for nama, berkas in SUMBER.items():
        path = cfg["_mentah"] / berkas
        if not path.exists():
            raise FileNotFoundError(f"sumber wajib tidak ada: {path}")
        tabel[nama] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return tabel


def baca_opsional(cfg: dict) -> dict[str, pd.DataFrame | None]:
    """Sumber opsional (profil toko Modul 7). ``None`` bila berkasnya tidak ada.

    Pipeline tidak pernah menghubungi server Modul 7; ia hanya membaca hasil
    ekstraksi yang sudah disimpan. Tanpa berkas itu atribut profil toko kosong.
    """
    hasil = {}
    for nama, path in cfg["_opsional"].items():
        hasil[nama] = pd.read_parquet(path) if path.exists() else None
    return hasil


def sidik_masukan(cfg: dict) -> dict[str, str]:
    """Sidik setiap berkas masukan yang dipakai run ini (untuk metadata run)."""
    sidik = {berkas: sidik_berkas(cfg["_mentah"] / berkas) for berkas in SUMBER.values()}
    for nama, path in cfg["_opsional"].items():
        sidik[f"opsional:{nama}"] = sidik_berkas(path) if path.exists() else "tidak-ada"
    return sidik
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/validasi.py", r'''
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
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/bersihkan.py", r'''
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
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/deduplikasi.py", r'''
"""Tahap deduplikasi: duplikat transaksi, duplikat pelanggan, dan resolusi entitas.

Duplikat tidak dihapus diam-diam: fungsi di sini hanya MENANDAI baris yang
berlebih; tahap validasi memindahkannya ke karantina beserta alasannya, dan
rekonsiliasi ``masuk = keluar + karantina`` diperiksa sesudahnya.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def satukan_pelanggan(web: pd.DataFrame, app: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Akun web (tanpa salinan eksak) + akun aplikasi dalam satu skema kanonik, dengan ``id_entitas``.

    Masukan: ``web`` SUDAH tanpa salinan eksak (karantina dilakukan tahap validasi) dan
    membawa kolom ``salinan_eksak_dibuang``; ``app`` mentah. Keluaran: satu baris per
    id sumber dengan kolom ``KOLOM_AKUN`` (kontrak ``pelanggan_m04``).

    Aturan tautan (K-04-010 .. K-04-012): web-web bila nomor HP E.164 sama dan nama
    cocok (Jaro-Winkler >= ambang atau inisial cocok); web-aplikasi bertingkat (HP,
    lalu email lokal, lalu nama sekota), masing-masing hanya diterima bila tanggal
    daftar WIB sama dan tahun lahir tidak bertentangan; lalu *transitive closure*.
    """
    # TODO (Tugas Individu): satukan akun web dan aplikasi, lalu bentuk id_entitas (Pekerjaan Wajib 1)
    raise NotImplementedError("TODO Tugas: satukan akun web dan aplikasi, lalu bentuk id_entitas (Pekerjaan Wajib 1)")
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/integrasi.py", r'''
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
    # TODO (Tugas Individu): dimensi pelanggan berbutir entitas, tanpa data pribadi langsung (Pekerjaan Wajib 1)
    raise NotImplementedError("TODO Tugas: dimensi pelanggan berbutir entitas, tanpa data pribadi langsung (Pekerjaan Wajib 1)")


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
    # TODO (Tugas Individu): ringkasan bulanan dari fakta dan dimensi, kisi lengkap tanpa NaN (Pekerjaan Wajib 2)
    raise NotImplementedError("TODO Tugas: ringkasan bulanan dari fakta dan dimensi, kisi lengkap tanpa NaN (Pekerjaan Wajib 2)")
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/muat.py", r'''
"""Tahap muat: Parquet dan SQLite, diterbitkan utuh atau tidak sama sekali.

Seluruh keluaran ditulis lebih dulu ke folder sementara. Baru setelah semuanya
berhasil, folder ``antara/``, ``mart/``, dan ``karantina/`` yang lama diganti.
Run yang gagal di tengah jalan tidak meninggalkan mart setengah jadi, dan berkas
dari run sebelumnya yang tidak lagi dihasilkan tidak tertinggal.

Tabel tidak memuat kolom yang berubah setiap run (waktu muat, run_id); metadata
run disimpan terpisah di ``run_m09.json``.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

LAPISAN = ("antara", "mart", "karantina")
NAMA_SQLITE = "mart_lapak_m09.sqlite"

DDL = {
    "dim_waktu": """CREATE TABLE dim_waktu (
        id_tanggal INTEGER PRIMARY KEY, tanggal TEXT UNIQUE, tahun INTEGER, bulan TEXT, minggu TEXT,
        hari_ke INTEGER CHECK (hari_ke BETWEEN 0 AND 6), nama_hari TEXT, akhir_pekan INTEGER,
        hari_dalam_bulan INTEGER, bulan_lengkap INTEGER, minggu_lengkap INTEGER)""",
    "dim_wilayah": "CREATE TABLE dim_wilayah (kota TEXT PRIMARY KEY, provinsi TEXT NOT NULL)",
    "dim_produk": """CREATE TABLE dim_produk (
        kode_produk TEXT PRIMARY KEY, nama_produk TEXT, kategori TEXT NOT NULL, id_toko TEXT, nama_toko TEXT,
        harga_katalog_rp INTEGER CHECK (harga_katalog_rp > 0), berat_gram INTEGER CHECK (berat_gram > 0),
        perlu_pendingin INTEGER, provinsi_asal TEXT, rating_katalog REAL,
        produk_dikenal INTEGER NOT NULL CHECK (produk_dikenal IN (0, 1)),
        toko_kota TEXT REFERENCES dim_wilayah (kota), toko_provinsi TEXT, toko_rating REAL, toko_status TEXT,
        toko_sumber_profil TEXT)""",
    "dim_pelanggan": """CREATE TABLE dim_pelanggan (
        id_entitas TEXT PRIMARY KEY, kota TEXT REFERENCES dim_wilayah (kota), provinsi TEXT,
        jenis_kelamin TEXT CHECK (jenis_kelamin IN ('L', 'P')), tahun_lahir INTEGER, n_akun INTEGER NOT NULL,
        kanal_daftar TEXT NOT NULL, tanggal_daftar_pertama TEXT)""",
    "fakta_penjualan": """CREATE TABLE fakta_penjualan (
        id_pesanan TEXT NOT NULL, baris_ke INTEGER NOT NULL,
        id_tanggal INTEGER NOT NULL REFERENCES dim_waktu (id_tanggal),
        kode_produk TEXT NOT NULL REFERENCES dim_produk (kode_produk),
        id_pelanggan TEXT, {entitas}
        kota_tujuan TEXT NOT NULL REFERENCES dim_wilayah (kota),
        kanal TEXT NOT NULL CHECK (kanal IN ('web', 'app')), metode_bayar TEXT NOT NULL, kurir TEXT,
        status TEXT NOT NULL CHECK (status IN ('selesai', 'diproses', 'dibatalkan', 'dikembalikan')),
        waktu_pesanan TEXT, masuk_omzet INTEGER NOT NULL, pembeli_tamu INTEGER NOT NULL,
        pembelian_grosir INTEGER NOT NULL, produk_dikenal INTEGER NOT NULL,
        jumlah INTEGER CHECK (jumlah > 0), harga_satuan INTEGER NOT NULL CHECK (harga_satuan > 0),
        diskon_persen REAL NOT NULL CHECK (diskon_persen BETWEEN 0 AND 100),
        nilai_barang INTEGER NOT NULL, ongkir INTEGER NOT NULL CHECK (ongkir >= 0),
        total_bayar INTEGER NOT NULL CHECK (total_bayar >= 0),
        rating_ulasan INTEGER CHECK (rating_ulasan BETWEEN 1 AND 5),
        PRIMARY KEY (id_pesanan, baris_ke))""",
    "ringkasan_bulanan": """CREATE TABLE ringkasan_bulanan (
        bulan TEXT NOT NULL, provinsi TEXT NOT NULL, kategori TEXT NOT NULL, metrik TEXT NOT NULL,
        nilai REAL NOT NULL, PRIMARY KEY (bulan, provinsi, kategori, metrik))""",
}
URUTAN_SQLITE = ["dim_waktu", "dim_wilayah", "dim_produk", "dim_pelanggan", "fakta_penjualan", "ringkasan_bulanan"]
SESUDAH_MUAT = ["CREATE INDEX ix_fakta_tanggal ON fakta_penjualan (id_tanggal)",
                "CREATE INDEX ix_fakta_produk ON fakta_penjualan (kode_produk)",
                """CREATE VIEW v_omzet_bulanan AS
                   SELECT w.bulan, COUNT(DISTINCT f.id_pesanan) AS pesanan, SUM(f.total_bayar) AS omzet
                   FROM fakta_penjualan f JOIN dim_waktu w USING (id_tanggal)
                   WHERE f.masuk_omzet = 1 GROUP BY w.bulan"""]


def rekaman(df: pd.DataFrame) -> list[tuple]:
    """DataFrame -> daftar tuple bertipe Python asli; NaN/NA/NaT menjadi None (NULL), waktu menjadi teks."""
    d = df.copy()
    for k in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[k]):
            d[k] = d[k].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif pd.api.types.is_bool_dtype(d[k]):
            d[k] = d[k].astype("Int64")
    obj = d.astype(object).where(d.notna(), None)
    return [tuple(x.item() if isinstance(x, np.generic) else x for x in r)
            for r in obj.itertuples(index=False, name=None)]


def tulis_sqlite(mart: dict[str, pd.DataFrame], path: Path) -> None:
    """Bangun basis data mart dari nol: dimensi dulu, lalu fakta; kunci asing ditagih."""
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        for nama in URUTAN_SQLITE:
            if nama not in mart:
                continue
            df = mart[nama]
            ddl = DDL[nama]
            if nama == "fakta_penjualan":
                ada = "id_entitas" in df.columns and "dim_pelanggan" in mart
                ddl = ddl.format(entitas="id_entitas TEXT REFERENCES dim_pelanggan (id_entitas)," if ada
                                 else ("id_entitas TEXT," if "id_entitas" in df.columns else ""))
            con.execute(ddl)
            kolom = list(df.columns)
            con.executemany(f"INSERT INTO {nama} ({', '.join(kolom)}) VALUES ({', '.join('?' * len(kolom))})",
                            rekaman(df))
        for sql in SESUDAH_MUAT:
            con.execute(sql)
        con.commit()
        yatim = con.execute("PRAGMA foreign_key_check").fetchall()
        if yatim:
            raise sqlite3.IntegrityError(f"{len(yatim)} baris melanggar kunci asing di mart")
    finally:
        con.close()


def terbitkan(lapisan: dict[str, dict[str, pd.DataFrame]], keluaran: Path) -> None:
    """Tulis ketiga lapisan ke folder sementara, lalu ganti folder lama sekaligus."""
    keluaran.mkdir(parents=True, exist_ok=True)
    sementara = keluaran / f".sementara-{os.getpid()}"
    if sementara.exists():
        shutil.rmtree(sementara)
    try:
        for nama in LAPISAN:
            folder = sementara / nama
            folder.mkdir(parents=True)
            for tabel, df in lapisan.get(nama, {}).items():
                df.to_parquet(folder / f"{tabel}.parquet", index=False)
        tulis_sqlite(lapisan["mart"], sementara / "mart" / NAMA_SQLITE)
        for nama in LAPISAN:                       # semuanya berhasil: baru sekarang yang lama diganti
            if (keluaran / nama).exists():
                shutil.rmtree(keluaran / nama)
            os.replace(sementara / nama, keluaran / nama)
    finally:
        shutil.rmtree(sementara, ignore_errors=True)
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/sidik.py", r'''
"""Sidik isi tabel: dua tabel berisi sama memberi sidik sama, apa pun berkasnya.

Sidik berkas (SHA-256 byte) berubah bila kompresi, versi pustaka, urutan
penulisan, atau tata letak halaman SQLite berubah, walaupun isinya sama.
Sidik isi dihitung dari bentuk kanonik tabel: baris diurutkan menurut kunci,
kolom dalam urutan tetap, angka dan waktu dalam format tetap.
"""
from __future__ import annotations

import hashlib

import pandas as pd


def kanonik(df: pd.DataFrame, kunci: list[str]) -> bytes:
    """Bentuk kanonik tabel sebagai CSV (UTF-8): urut kunci, format angka dan waktu tetap."""
    d = df.sort_values(kunci, kind="mergesort").reset_index(drop=True)
    for k in d.columns:
        if isinstance(d[k].dtype, pd.CategoricalDtype):
            d[k] = d[k].astype("str")
    teks = d.to_csv(index=False, float_format="%.4f", date_format="%Y-%m-%dT%H:%M:%S",
                    na_rep="", lineterminator="\n")
    return teks.encode("utf-8")


def sidik_tabel(df: pd.DataFrame, kunci: list[str]) -> str:
    """SHA-256 bentuk kanonik tabel (64 heksadesimal)."""
    return hashlib.sha256(kanonik(df, kunci)).hexdigest()
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/regresi.py", r'''
"""Uji regresi: keluaran pipeline dibandingkan dengan keluaran notebook Modul 4 dan 6.

Pipeline menulis ulang keputusan yang dulu diambil di notebook. Uji regresi
menjawab satu pertanyaan: apakah penulisan ulang itu menghasilkan tabel yang
sama? Perbedaan tidak selalu salah, tetapi setiap perbedaan harus dapat
dijelaskan dengan satu keputusan tercatat.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KOLOM = ["tabel", "acuan", "kolom", "baris_dibandingkan", "beda", "maks_selisih", "status", "keterangan"]


def bandingkan(hasil: pd.DataFrame, acuan: pd.DataFrame, kunci: list[str], toleransi: float = 1.0) -> pd.DataFrame:
    """Bandingkan dua tabel pada kunci yang sama, kolom demi kolom.

    Angka pecahan dibandingkan dengan toleransi mutlak (rupiah); kolom lain harus
    sama persis, dan kosong dianggap sama dengan kosong. Kolom acuan yang belum ada
    di hasil dilaporkan ``belum_ada``; kunci yang hanya ada di satu sisi dilaporkan
    pada baris ``(kunci)``.
    """
    a, b = hasil.set_index(kunci).sort_index(), acuan.set_index(kunci).sort_index()
    bersama = a.index.intersection(b.index)
    baris = [{"kolom": "(kunci)", "baris_dibandingkan": len(bersama),
              "beda": len(a.index.difference(b.index)) + len(b.index.difference(a.index)), "maks_selisih": np.nan}]
    a, b = a.loc[bersama], b.loc[bersama]
    for k in b.columns:
        if k not in a.columns:
            baris.append({"kolom": k, "baris_dibandingkan": 0, "beda": 0, "maks_selisih": np.nan, "status": "belum_ada"})
            continue
        x, y = a[k], b[k]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            x, y = x.astype("float64"), y.astype("float64")
            beda = ~np.isclose(x, y, atol=toleransi, equal_nan=True)
            maks = float(np.nanmax(np.abs(x - y))) if len(x) and not np.isnan(x - y).all() else 0.0
        else:
            beda = ~((x == y) | (x.isna() & y.isna())).fillna(False).to_numpy(dtype=bool)
            maks = np.nan
        baris.append({"kolom": k, "baris_dibandingkan": len(bersama), "beda": int(beda.sum()), "maks_selisih": maks})
    for r in baris:
        r.setdefault("status", "sama" if r["beda"] == 0 else "berbeda")
    return pd.DataFrame(baris)


def regresi(cfg: dict, keluaran: Path | None = None) -> pd.DataFrame:
    """Jalankan seluruh perbandingan pada ``cfg['regresi']``. Acuan yang tidak ada dilaporkan ``lewat``."""
    keluaran = Path(keluaran) if keluaran is not None else cfg["_keluaran"]
    bagian = []
    for r in cfg.get("regresi") or []:
        path_acuan, path_hasil = cfg["_akar"] / r["acuan"], keluaran / r["hasil"]
        dasar = {"tabel": r["tabel"], "acuan": r["acuan"]}
        if not path_acuan.exists() or not path_hasil.exists():
            apa = "acuan" if not path_acuan.exists() else "hasil pipeline"
            bagian.append(pd.DataFrame([dasar | {"kolom": "(tabel)", "baris_dibandingkan": 0, "beda": 0,
                                                 "maks_selisih": np.nan, "status": "lewat",
                                                 "keterangan": f"{apa} tidak ada: {r['acuan'] if apa == 'acuan' else r['hasil']}"}]))
            continue
        d = bandingkan(pd.read_parquet(path_hasil), pd.read_parquet(path_acuan), r["kunci"],
                       cfg["ambang"]["toleransi_rupiah"])
        bagian.append(d.assign(**dasar, keterangan=""))
    if not bagian:
        return pd.DataFrame(columns=KOLOM)
    return pd.concat(bagian, ignore_index=True)[KOLOM]
''')
```

```python
tulis_bila_belum_ada("pipeline_lapak/alur.py", r'''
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
    # TODO (Tugas Individu): aturan validasi_masuk untuk pelanggan_web dan pelanggan_app (Pekerjaan Wajib 3)
    raise NotImplementedError("TODO Tugas: aturan validasi_masuk untuk pelanggan_web dan pelanggan_app (Pekerjaan Wajib 3)")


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
    # TODO (Tugas Individu): karantina salinan eksak web, satukan akun, aturan mutu, dan rekonsiliasinya (Pekerjaan Wajib 1 dan 3)
    raise NotImplementedError("TODO Tugas: karantina salinan eksak web, satukan akun, aturan mutu, dan rekonsiliasinya (Pekerjaan Wajib 1 dan 3)")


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
''')
```

```python
if not (MODUL / "pipeline_lapak" / "__main__.py").exists() or not CONFIG.exists():
    raise FileNotFoundError(f"Paket pipeline_lapak/ atau config.yaml belum ada di {MODUL}. "
                            "Lihat sel A.2 dan bagian Prasyarat naskah.")
if str(MODUL) not in sys.path:
    sys.path.insert(0, str(MODUL))
import pipeline_lapak
from pipeline_lapak import alur, bersihkan, deduplikasi, ekstrak, integrasi, konfigurasi, muat, regresi, sidik, validasi


def muat_ulang() -> None:
    """Muat ulang seluruh modul paket; panggil sesudah menyunting berkas di pipeline_lapak/."""
    for modul in (konfigurasi, ekstrak, validasi, bersihkan, deduplikasi, integrasi, muat, sidik, regresi, alur):
        importlib.reload(modul)


def pipeline(*argumen: str, diam: bool = False) -> subprocess.CompletedProcess:
    """Jalankan `python -m pipeline_lapak --config config.yaml ...` dari folder modul, sebagai proses baru."""
    r = subprocess.run([sys.executable, "-m", "pipeline_lapak", "--config", str(CONFIG), *argumen],
                       cwd=MODUL, capture_output=True, text=True)
    if not diam:
        print(r.stdout.strip() or r.stderr.strip()[-600:])
    return r


def rp(x: float) -> str:
    """Rupiah berformat Indonesia untuk teks bukti: 1234567 -> 'Rp 1.234.567'."""
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def angka(x: float, d: int = 1) -> str:
    """Angka berformat Indonesia untuk teks bukti: 90.66 -> '90,7'."""
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


muat_ulang()
cfg = konfigurasi.muat(CONFIG)
B = {}          # angka-angka temuan; dipakai lagi pada kolom bukti log keputusan
print("paket", pipeline_lapak.__version__, "| langkah aktif:", ", ".join(cfg["langkah"]))
```

### A.3 Dari log keputusan ke langkah pipeline

```python
log_lama = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in LOG_SEBELUMNYA if p.exists()]
log_lama = (pd.concat(log_lama, ignore_index=True) if log_lama
            else pd.DataFrame(columns=["id", "modul", "sumber_kolom", "tindakan"]))
log_lama = log_lama[log_lama.id.str.match(r"K-0[2-8]-")].drop_duplicates("id")
if log_lama.empty:
    print("Log keputusan Modul 2-8 tidak ditemukan; peta keputusan hanya memuat daftar pada paket.")

# alur.KEPUTUSAN: keputusan tercatat -> (langkah, fungsi) yang mewujudkannya sebagai kode
peta = log_lama[["id", "modul", "sumber_kolom", "tindakan"]].copy()
peta["langkah"] = peta.id.map(lambda i: alur.KEPUTUSAN.get(i, ("", ""))[0])
peta["fungsi"] = peta.id.map(lambda i: alur.KEPUTUSAN.get(i, ("", ""))[1])
peta["tahap"] = peta.langkah.map(lambda n: alur.LANGKAH[n].tahap if n else "")
peta.to_csv(OUT / "peta_keputusan_m09.csv", index=False)
pd.crosstab(peta.modul, peta.tahap.replace("", "(bukan kode pipeline)"))
```

```python
B["keputusan_lama"] = len(peta)
B["keputusan_kode"] = int(peta.langkah.ne("").sum())
bukan = peta[peta.langkah.eq("")]
B["keputusan_sensor"] = int(bukan.sumber_kolom.str.startswith("sensor").sum())
B["keputusan_bukan_kode_modul"] = bukan.modul.value_counts().sort_index().to_dict()
B["fungsi_terbanyak"] = peta[peta.fungsi.ne("")].fungsi.value_counts().head(3).to_dict()
print(f"{B['keputusan_lama']} keputusan K-02..K-08: {B['keputusan_kode']} menjadi kode pipeline, "
      f"{B['keputusan_lama'] - B['keputusan_kode']} tidak ({B['keputusan_bukan_kode_modul']}; sensor {B['keputusan_sensor']})")
print("fungsi yang memikul keputusan terbanyak:", B["fungsi_terbanyak"])
bukan[["id", "sumber_kolom", "tindakan"]].head(8)
```

### A.4 DAG: urutan jalan dihitung, bukan ditulis

```python
rencana = pd.DataFrame([{"langkah": n, "tahap": l.tahap, "butuh": ", ".join(l.butuh) or "-",
                         "aktif": n in cfg["langkah"]} for n, l in alur.LANGKAH.items()])
print("urutan jalan:", " -> ".join(alur.urutan_jalan(list(cfg["langkah"]))))
rencana
```

```python
# Urutan pada konfigurasi tidak menentukan apa pun: daftar yang diacak memberi urutan jalan yang sama.
acak = list(pd.Series(cfg["langkah"]).sample(frac=1, random_state=SEED))
B["urutan_acak_sama"] = alur.urutan_jalan(acak) == alur.urutan_jalan(list(cfg["langkah"]))
galat_dag = {}
for nama, daftar in [("tanpa_produk", [n for n in cfg["langkah"] if n != "produk"]),
                     ("langkah_asing", [*cfg["langkah"], "kirim_email"])]:
    try:
        alur.urutan_jalan(daftar)
    except (ValueError, KeyError) as galat:
        galat_dag[nama] = str(galat).strip("'\"")[:110]
B["galat_dag"] = galat_dag
print("daftar langkah diacak -> urutan jalan sama:", B["urutan_acak_sama"])
for nama, pesan in galat_dag.items():
    print(f"{nama}: {pesan}")

# gambar DAG: kolom = kedalaman (lintasan terpanjang dari ekstrak)
aktif = alur.urutan_jalan(list(cfg["langkah"]))
tepi = [(b, n) for n in aktif for b in (*alur.LANGKAH[n].butuh, *(s for s in alur.LANGKAH[n].sesudah if s in aktif))]
dalam = {}
for n in aktif:
    dalam[n] = 1 + max([dalam[b] for b, x in tepi if x == n], default=-1)
B["dag_simpul"], B["dag_tepi"], B["dag_kedalaman"] = len(aktif), len(tepi), max(dalam.values()) + 1
posisi, isi = {}, {}
for n in aktif:
    isi.setdefault(dalam[n], []).append(n)
for d, daftar in isi.items():
    for i, n in enumerate(daftar):
        posisi[n] = (d, i - (len(daftar) - 1) / 2)
tahap_unik = list(dict.fromkeys(alur.LANGKAH[n].tahap for n in aktif))
fig, ax = plt.subplots(figsize=(12, 3.4))
for a_, b_ in tepi:
    ax.annotate("", xy=posisi[b_], xytext=posisi[a_], arrowprops=dict(arrowstyle="->", color="gray", shrinkA=26, shrinkB=26))
for n, (x, y) in posisi.items():
    ax.text(x, y, n, ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc=f"C{tahap_unik.index(alur.LANGKAH[n].tahap)}", alpha=.35))
ax.set_xlim(-.6, max(dalam.values()) + .6); ax.set_ylim(-1.2, 1.2); ax.axis("off")
ax.set_title("DAG langkah aktif (warna = tahap)")
fig.tight_layout(); fig.savefig(OUT / "01_dag.png", dpi=110); plt.show()
print(f"{B['dag_simpul']} langkah, {B['dag_tepi']} ketergantungan, kedalaman {B['dag_kedalaman']}")
```

### A.5 Konfigurasi dan urutan langkah pembersihan

```python
print("urutan_bersihkan:", cfg["urutan_bersihkan"])
print("ambang          :", cfg["ambang"])
print("peta khusus     :", {k: len(v) for k, v in cfg["peta_khusus"].items()}, "penulisan")
r = pipeline()                       # run pertama: seluruh langkah aktif, keluaran ke keluaran/
assert r.returncode == 0, r.stderr[-800:]
```

```python
# Tiga urutan langkah pembersihan, masing-masing ke folder sementara (keluaran/ tidak disentuh).
URUTAN = {"modul_2_3_4": "imputasi_ongkir,koreksi_nilai,format,total_bayar",     # urutan modul apa adanya
          "koreksi_dulu": "koreksi_nilai,imputasi_ongkir,format,total_bayar",
          "konfigurasi": ",".join(cfg["urutan_bersihkan"])}
TMP = Path(tempfile.mkdtemp(prefix="m09-"))
hasil_urutan = {}
for nama, urutan in URUTAN.items():
    r = pipeline("--urutan", urutan, "--keluaran", str(TMP / nama), diam=True)
    assert r.returncode == 0, r.stderr[-800:]
    hasil_urutan[nama] = pd.read_parquet(TMP / nama / "antara" / "transaksi_m09.parquet")
acu = hasil_urutan["modul_2_3_4"]
tabel_urutan = pd.DataFrame([{
    "urutan": nama, "langkah": URUTAN[nama].replace(",", " > "),
    "ongkir_teramati": int(t.ongkir_metode.eq("teramati").sum()),
    "ongkir_deduktif": int(t.ongkir_metode.eq("deduktif").sum()),
    "ongkir_median": int(t.ongkir_metode.eq("median_provinsi").sum()),
    "baris_metode_berubah": int(t.ongkir_metode.ne(acu.ongkir_metode).sum()),
    "baris_ongkir_berubah": int((~np.isclose(t.ongkir, acu.ongkir, atol=1)).sum()),
    "jumlah_ongkir": float(t.ongkir.sum()), "jumlah_total_bayar": float(t.total_bayar.sum())}
    for nama, t in hasil_urutan.items()])
tabel_urutan.to_csv(OUT / "urutan_m09.csv", index=False)
tabel_urutan.drop(columns="langkah")
```

```python
u = tabel_urutan.set_index("urutan")
b_, a_ = hasil_urutan["konfigurasi"], acu
berubah = ~np.isclose(b_.ongkir, a_.ongkir, atol=1)
B["median_modul"], B["median_koreksi_dulu"], B["median_konfigurasi"] = (int(u.ongkir_median[k_]) for k_ in URUTAN)
B["ongkir_berubah"] = int(berubah.sum())
B["ongkir_selisih"] = float((b_.ongkir - a_.ongkir).sum())
B["ongkir_selisih_maks"] = float((b_.ongkir - a_.ongkir).abs().max())
B["total_sama"] = bool(np.isclose(u.jumlah_total_bayar, u.jumlah_total_bayar.iloc[0]).all())
sebab = pd.DataFrame({"harga_x100": b_.harga_satuan_metode.ne("teramati"), "jumlah_negatif": b_.jumlah_metode.ne("teramati"),
                      "diskon_pecahan": b_.diskon_persen_metode.ne("teramati")})[a_.ongkir_metode.eq("median_provinsi").to_numpy()]
B["sebab_median"] = sebab.sum().to_dict()
B["median_tanpa_sebab"] = int((~sebab.any(axis=1)).sum())
B["median_tepat"] = int((a_.ongkir_metode.eq("median_provinsi") & ~berubah).sum())
print(f"ongkir isian median: {B['median_modul']} (urutan modul) -> {B['median_koreksi_dulu']} (koreksi nilai dulu) "
      f"-> {B['median_konfigurasi']} (format dan koreksi dulu)")
print(f"sebab {B['median_modul']} baris itu gagal diturunkan pada urutan modul: {B['sebab_median']}; tanpa sebab {B['median_tanpa_sebab']}")
print(f"nilai ongkir berubah pada {B['ongkir_berubah']} baris (median kebetulan tepat pada {B['median_tepat']}); "
      f"jumlah ongkir {rp(B['ongkir_selisih'])}, selisih terbesar {rp(B['ongkir_selisih_maks'])}; "
      f"jumlah total_bayar sama di ketiga urutan: {B['total_sama']}")
```

### Pembahasan A

- **Tidak semua keputusan menjadi kode.** Dari 90 keputusan `K-02` sampai `K-08`, 41 dipetakan ke
  sebuah langkah dan fungsi pipeline; 49 tidak. Yang tidak dipetakan bukan terlupa: 12 keputusan Modul 5
  (fitur untuk model) dan 5 keputusan sensor berada di luar lingkup *mart* penjualan, 12 keputusan
  Modul 7 menyangkut cara mengekstrak (pipeline hanya membaca hasilnya), dan sisanya keputusan
  analisis ("tidak diimputasi", "rasio dihitung dari pembilang dan penyebut") yang tidak mengubah
  tabel. Fungsi yang memikul keputusan terbanyak adalah `integrasi.dim_produk` (6),
  `bersihkan.ungkap_penanda` (5), dan `bersihkan.langkah_koreksi_nilai` (5). Peta ini ikut tertulis
  di `lineage_m09.csv`, sehingga setiap tabel keluaran menunjuk keputusan yang membentuknya.
- **Urutan jalan dihitung.** Daftar `langkah` pada konfigurasi hanya menyatakan *apa* yang aktif;
  mengacak daftar itu memberi urutan jalan yang sama, karena urutannya diturunkan dari deklarasi
  `butuh` setiap langkah (pengurutan topologis). Dua galat tertangkap **sebelum** ada data yang dibaca:
  langkah `transaksi` tanpa `produk` ("membutuhkan ['produk'], yang tidak aktif"), dan nama langkah yang
  tidak dikenal. Pada lingkup terbimbing DAG-nya 9 langkah dengan 10 ketergantungan dan hampir berupa
  satu rantai; cabang baru muncul ketika langkah `pelanggan` diaktifkan pada Tugas, karena ia hanya
  membutuhkan `validasi_masuk` dan tidak bergantung pada pembersihan transaksi.
- **Urutan pembersihan adalah keputusan, dan hasilnya terukur.** Modul 2 mengimputasi ongkir sebelum
  Modul 3 mengoreksi harga dan jumlah, dan sebelum Modul 4 memperbaiki diskon. Pada urutan itu 61 ongkir
  jatuh ke median provinsi. Semuanya gagal diturunkan karena **saksinya** masih salah: 51 berdiskon
  pecahan, 6 berharga seratus kali lipat, 4 berjumlah negatif. Mengoreksi nilai lebih dulu menyisakan
  51; menyeragamkan format (termasuk diskon) dan mengoreksi nilai lebih dulu menyisakan **0**. Modul 4
  (K-04-008) hanya menghitung 10 karena memeriksa baris yang dikoreksi Modul 3 saja.
- **Akibatnya.** Median kebetulan tepat pada 39 dari 61 baris; pada 22 baris nilai ongkirnya berubah,
  paling besar Rp 88.000, dan jumlah ongkir naik Rp 613.500. Jumlah `total_bayar` sama di ketiga
  urutan: ongkir hanya memindahkan rupiah antara "nilai barang" dan "ongkos kirim" di dalam total yang
  sama. Jadi omzet tidak berubah, tetapi setiap analisis ongkir dan nilai barang berubah.
- **Keputusan (K-09-001).** `urutan_bersihkan: [format, koreksi_nilai, imputasi_ongkir, total_bayar]`
  ditulis di `config.yaml`, dan `konfigurasi.muat()` menolak urutan yang tidak mengakhiri dengan
  `total_bayar`. Urutan modul adalah urutan belajar; urutan pipeline mengikuti ketergantungan:
  imputasi memakai kolom lain sebagai saksi, jadi saksi harus sudah benar.

## Bagian B — Validasi sebagai kode

### B.1 Satu aturan, satu objek

```python
T = {f"mentah_{nama}": df for nama, df in ekstrak.baca_mentah(cfg).items()}     # tabel mentah, semuanya teks
mentah = T["mentah_transaksi"]

contoh = validasi.Aturan(
    id="X-01", tabel="mentah_transaksi", jenis="rentang", keterangan="jumlah >= 1",
    periksa=lambda t: ~pd.to_numeric(t["mentah_transaksi"].jumlah).ge(1),      # mask baris yang MELANGGAR
    tindakan="tandai")
mutu_contoh, karantina_contoh = [], {}
validasi.terapkan([contoh], T, "contoh", mutu_contoh, karantina_contoh)
validasi.laporan_mutu(mutu_contoh)
```

```python
aturan_masuk = alur.aturan_masuk(cfg)
mutu_masuk = []
validasi.terapkan(aturan_masuk, T, "validasi_masuk", mutu_masuk, {})
validasi.laporan_mutu(mutu_masuk)[["aturan", "jenis", "keterangan", "n_diperiksa", "n_melanggar", "tindakan", "status"]]
```

### B.2 Tiga tindakan: hentikan, karantina, tandai

```python
# Percobaan 1: seluruh aturan masuk dijadikan "hentikan" (fail-fast di gerbang).
semua_hentikan = [replace(a, tindakan="hentikan") for a in aturan_masuk]
try:
    validasi.terapkan(semua_hentikan, T, "validasi_masuk", [], {})
    pesan_hentikan = "tidak berhenti"
except validasi.PelanggaranMutu as galat:
    pesan_hentikan = str(galat)
print(pesan_hentikan[:260], "...")
```

```python
m_masuk = validasi.laporan_mutu(mutu_masuk)
B["aturan_masuk"] = len(m_masuk)
B["aturan_masuk_dilanggar"] = int(m_masuk.n_melanggar.gt(0).sum())
B["aturan_masuk_gagal_bila_keras"] = pesan_hentikan.count("pelanggaran)")
# Percobaan 2: seluruh aturan "tandai" dijadikan "karantina".
semua_karantina = [replace(a, tindakan="karantina") if a.tindakan == "tandai" else a for a in aturan_masuk]
q_semua = {}
T_karantina = validasi.terapkan(semua_karantina, T, "validasi_masuk", [], q_semua)
B["karantina_semua"] = len(mentah) - len(T_karantina["mentah_transaksi"])
B["karantina_semua_persen"] = 100 * B["karantina_semua"] / len(mentah)
tb = pd.to_numeric(mentah.total_bayar)
B["karantina_semua_rp"] = float(tb[~mentah.index.isin(T_karantina["mentah_transaksi"].index)].sum())
B["karantina_semua_rp_persen"] = 100 * B["karantina_semua_rp"] / float(tb.sum())
print(f"{B['aturan_masuk']} aturan masuk, {B['aturan_masuk_dilanggar']} dilanggar; bila semuanya 'hentikan', "
      f"{B['aturan_masuk_gagal_bila_keras']} aturan menghentikan pipeline dan tidak ada keluaran")
print(f"bila semuanya 'karantina': {B['karantina_semua']} baris ({angka(B['karantina_semua_persen'])}%) keluar dari aliran, "
      f"{rp(B['karantina_semua_rp'])} ({angka(B['karantina_semua_rp_persen'])}% total_bayar mentah)")
```

### B.3 Karantina dan rekonsiliasi

```python
KUNCI_T = ["id_pesanan", "baris_ke"]
t9 = pd.read_parquet(OUT / "antara" / "transaksi_m09.parquet")
q_transaksi = pd.read_parquet(OUT / "karantina" / "transaksi.parquet")
print(f"mentah {len(mentah)} = antara {len(t9)} + karantina {len(q_transaksi)}:", len(mentah) == len(t9) + len(q_transaksi))
print(q_transaksi.groupby(["aturan", "duplikat_jenis"]).size().rename("baris").reset_index().to_string(index=False))
q_transaksi[["aturan", "duplikat_jenis", "baris_m03", "id_pesanan", "baris_ke", "id_pesanan_dipertahankan", "total_bayar"]].head(4)
```

```python
B["mentah"], B["antara"], B["karantina"] = len(mentah), len(t9), len(q_transaksi)
B["karantina_jenis"] = q_transaksi.duplikat_jenis.value_counts().to_dict()
B["karantina_rp"] = float(pd.to_numeric(q_transaksi.total_bayar).sum())
# Tiga jalan pintas yang tidak meninggalkan catatan:
B["drop_semua_kolom"] = len(mentah) - len(mentah.drop_duplicates())
B["drop_kunci"] = len(mentah) - len(mentah.drop_duplicates(KUNCI_T))
B["drop_id_saja"] = len(mentah) - len(mentah.drop_duplicates("id_pesanan"))
katalog = pd.read_parquet(OUT / "antara" / "produk_m09.parquet")
inner = t9.merge(katalog[["kode_produk", "kategori"]], on="kode_produk", how="inner")
B["inner_hilang"] = len(t9) - len(inner)
B["inner_hilang_rp"] = float(t9.total_bayar.sum() - inner.total_bayar.sum())
print(f"karantina {B['karantina']} baris {B['karantina_jenis']}, {rp(B['karantina_rp'])}")
print(f"drop_duplicates(): {B['drop_semua_kolom']} baris hilang; drop_duplicates(kunci): {B['drop_kunci']}; "
      f"drop_duplicates('id_pesanan'): {B['drop_id_saja']} -- ketiganya tanpa catatan")
print(f"inner join ke katalog: {B['inner_hilang']} baris hilang tanpa galat, {rp(B['inner_hilang_rp'])}")
```

### B.4 Laporan mutu

```python
mutu = pd.read_csv(OUT / "mutu_m09.csv")
ringkas_mutu = pd.crosstab(mutu.tahap, mutu.status).reindex(list(dict.fromkeys(mutu.tahap)))
print(len(mutu), "aturan |", mutu.jenis.nunique(), "jenis |", mutu.tahap.nunique(), "tahap")
ringkas_mutu
```

```python
B["aturan"] = len(mutu)
B["aturan_status"] = mutu.status.value_counts().to_dict()
B["aturan_jenis"] = mutu.jenis.value_counts().to_dict()
B["aturan_ditandai_baris"] = int(mutu.n_melanggar[mutu.status.eq("ditandai")].sum())
ditandai = mutu[mutu.status.eq("ditandai")][["tahap", "aturan", "keterangan", "n_melanggar"]]
print(ditandai.to_string(index=False))

# Aturan B-19: ongkir deduktif diuji terhadap saksi yang tidak ikut dalam identitas total_bayar.
kunci_saksi = ["provinsi_tujuan", "kode_produk", "jumlah"]
teramati = t9[t9.ongkir_metode.eq("teramati") & t9.jumlah.notna()]
per_kunci = teramati.groupby(kunci_saksi).ongkir.agg(["nunique", "median"])
B["saksi_kunci"], B["saksi_kunci_ganda"] = len(per_kunci), int(per_kunci["nunique"].gt(1).sum())
ded = t9[t9.ongkir_metode.eq("deduktif")].merge(per_kunci["median"].rename("saksi").reset_index(), on=kunci_saksi, how="left")
ded["selisih"] = ded.ongkir - ded.saksi
B["deduktif"], B["deduktif_bersaksi"] = len(ded), int(ded.saksi.notna().sum())
B["saksi_selisih"] = ded.selisih.dropna().value_counts().sort_index().to_dict()
B["saksi_beda"] = int(ded.selisih.abs().gt(1).sum())
B["a08_laju"] = 100 * t9.total_bayar_metode.ne("teramati").sum() / t9.ongkir_metode.eq("teramati").sum()
B["saksi_tak_teruji"] = B["deduktif"] - B["deduktif_bersaksi"]
B["saksi_duga_sisa"] = B["saksi_tak_teruji"] * B["a08_laju"] / 100
print(f"\nongkir teramati: {B['saksi_kunci']} kombinasi (provinsi, produk, jumlah), {B['saksi_kunci_ganda']} bernilai lebih dari satu")
print(f"ongkir deduktif {B['deduktif']}: {B['deduktif_bersaksi']} punya saksi, selisih {B['saksi_selisih']}")
print(f"laju total_bayar +10.000 pada ongkir teramati {angka(B['a08_laju'], 2)}% -> dugaan pada {B['saksi_tak_teruji']} baris tanpa saksi: "
      f"{angka(B['saksi_duga_sisa'])} baris")

fig, ax = plt.subplots(figsize=(10, 3.4))
warna = {"lulus": "C2", "ditandai": "C1", "dikarantina": "C3", "gagal": "k"}
ringkas_mutu.reindex(columns=[k_ for k_ in warna if k_ in ringkas_mutu.columns]).plot.barh(
    stacked=True, ax=ax, color=[warna[k_] for k_ in warna if k_ in ringkas_mutu.columns])
ax.invert_yaxis(); ax.set_xlabel("banyak aturan"); ax.set_ylabel(""); ax.set_title("Laporan mutu: aturan per tahap dan status")
fig.tight_layout(); fig.savefig(OUT / "02_mutu.png", dpi=110); plt.show()
```

### Pembahasan B

- **Satu tindakan untuk semua aturan tidak dapat dipakai.** Dari 14 aturan pada data mentah, 7
  dilanggar. Bila semuanya `hentikan`, pipeline berhenti di gerbang dan tidak pernah menghasilkan apa
  pun, padahal ketujuh pelanggaran itu sudah diketahui dan punya penanganan. Bila semuanya `karantina`,
  2.019 baris (8,3%, Rp 823,9 juta atau 8,4% `total_bayar` mentah) keluar dari aliran, termasuk 1.111
  baris yang hanya kehilangan ongkir dan 515 yang hanya berdiskon pecahan: baris yang dapat diperbaiki
  dengan bukti. Bila semuanya `tandai`, tidak ada yang menjaga struktur.
- **Pembagian yang dipakai.** `hentikan` untuk pelanggaran struktur (kolom hilang, kunci kosong,
  nilai di luar himpunan yang tidak dikenal petanya) dan untuk **pasca-kondisi**: sesudah `bersihkan`
  tidak boleh ada jumlah di bawah 1 atau identitas `total_bayar` yang meleset pada ongkir teramati.
  Pasca-kondisi yang gagal berarti kode salah, bukan data. `karantina` untuk baris yang tidak boleh
  mengalir (salinan). `tandai` untuk pelanggaran yang ditangani tahap berikutnya lewat kolom status.
- **Karantina direkonsiliasi.** 24.288 baris mentah = 24.000 baris antara + 288 baris karantina (192
  salinan eksak, 96 salinan dekat, Rp 126,0 juta). Karantina menyimpan **muatan mentah** baris itu,
  aturan yang menolaknya, alasannya, dan baris yang dipertahankan. Tiga jalan pintas menghilangkan
  baris tanpa catatan: `drop_duplicates()` membuang 192 dan meloloskan 96 salinan dekat;
  `drop_duplicates("id_pesanan")` membuang 8.448 baris sah; *inner join* ke katalog membuang 76 baris
  (Rp 23,2 juta) tanpa galat. Aturan rekonsiliasi `D-03` dan `P-07` gagal pada ketiganya.
- **Laporan mutu.** 54 aturan pada 5 tahap dan 8 jenis: 39 lulus, 14 ditandai, 1 dikarantina. Setiap
  baris "ditandai" menunjuk penanganannya: `M-09` (70 jumlah di bawah 1) hilang sesudah `bersihkan`
  kecuali 1 baris yang dikosongkan (`B-08`); `M-08` (18 waktu di luar masa operasi) menjadi 8 baris
  fakta tanpa tanggal (`P-12`), karena 10 baris mendapat waktu dari baris lain pesanannya.
- **Aturan B-19: saksi dari luar identitas.** Ongkir deduktif diturunkan dari `total_bayar`, sehingga
  kesalahan `total_bayar` +10.000 pada baris itu terserap ke ongkir dan identitasnya tetap cocok
  (K-04-007 menyebutnya melingkar). Ongkir teramati ternyata fungsi dari tiga kolom: pada 16.082
  kombinasi (provinsi tujuan, produk, jumlah) tidak ada satu pun yang bernilai lebih dari satu. Dari
  1.100 ongkir deduktif, 534 punya saksi seperti itu: 532 sama persis, **2 lebih tepat Rp 10.000**.
  566 sisanya tidak punya saksi; dengan laju kesalahan 0,49% pada baris berongkir teramati, dugaannya
  sekitar 3 baris lagi.
- **Keputusan (K-09-005).** Kedua baris ditandai, tidak dikoreksi. Saksi hanya menjangkau 49% baris
  deduktif; mengoreksi yang terjangkau saja membuat dua baris yang sama salahnya diperlakukan berbeda.
  Risikonya dilaporkan: paling banyak sekitar 5 baris, Rp 50.000 dari omzet Rp 8,0 miliar.

## Bagian C — Idempoten dan dapat diulang

### C.1 Dua run, satu sidik

```python
def potret() -> pd.DataFrame:
    """Sidik isi (dari sidik_m09.csv tulisan pipeline) dan sidik berkas setiap tabel keluaran."""
    s = pd.read_csv(OUT / "sidik_m09.csv")
    s["sidik_berkas"] = [ekstrak.sidik_berkas(OUT / l_ / f"{t_}.parquet") for l_, t_ in zip(s.lapisan, s.tabel)]
    return s


assert pipeline(diam=True).returncode == 0
jalan_1 = potret()
time.sleep(1.1)                                   # run kedua pada detik yang berbeda
assert pipeline(diam=True).returncode == 0
jalan_2 = potret()
idem = jalan_1.merge(jalan_2, on=["lapisan", "tabel", "baris", "kolom", "kunci"], how="outer", suffixes=("_1", "_2"))
idem = idem.rename(columns={"sidik_isi_1": "sidik_jalan_1", "sidik_isi_2": "sidik_jalan_2"})
idem["sama"] = idem.sidik_jalan_1.eq(idem.sidik_jalan_2)
idem["berkas_sama"] = idem.sidik_berkas_1.eq(idem.sidik_berkas_2)
idem.drop(columns=["sidik_berkas_1", "sidik_berkas_2"]).to_csv(OUT / "idempotensi_m09.csv", index=False)
print("semua sidik isi sama:", bool(idem.sama.all()), "| tabel:", len(idem))
idem.assign(sidik_jalan_1=idem.sidik_jalan_1.str[:12], sidik_jalan_2=idem.sidik_jalan_2.str[:12])[
    ["lapisan", "tabel", "baris", "sidik_jalan_1", "sidik_jalan_2", "sama", "berkas_sama"]]
```

### C.2 Sidik isi, bukan sidik berkas

```python
fakta = pd.read_parquet(OUT / "mart" / "fakta_penjualan.parquet")
KUNCI_F = alur.KUNCI["fakta_penjualan"]
asli = OUT / "mart" / "fakta_penjualan.parquet"


def banding(nama: str, df: pd.DataFrame, **opsi) -> dict:
    """Tulis df ke berkas sementara, lalu bandingkan sidik berkas dan sidik isinya dengan fakta asli."""
    path = TMP / f"{nama}.parquet"
    df.to_parquet(path, index=False, **opsi)
    return {"percobaan": nama, "sidik_berkas_sama": ekstrak.sidik_berkas(path) == ekstrak.sidik_berkas(asli),
            "sidik_isi_sama": sidik.sidik_tabel(pd.read_parquet(path), KUNCI_F) == sidik.sidik_tabel(fakta, KUNCI_F)}


percobaan = [banding("tulis_ulang_apa_adanya", fakta),
             banding("kompresi_zstd", fakta, compression="zstd"),
             banding("urutan_baris_diacak", fakta.sample(frac=1, random_state=SEED)),
             banding("kolom_waktu_muat", fakta.assign(dimuat_pada=pd.Timestamp.now().floor("s"))),
             banding("satu_rupiah_berubah", fakta.assign(total_bayar=fakta.total_bayar.where(fakta.index != 7, fakta.total_bayar + 1)))]
pd.DataFrame(percobaan)
```

```python
# SQLite: berkas yang dimuat ulang DI TEMPAT (hapus lalu sisipkan) vs dibangun dari nol.
db_asli = OUT / "mart" / muat.NAMA_SQLITE
db_ulang = TMP / "muat_ulang.sqlite"
shutil.copyfile(db_asli, db_ulang)


def sidik_sqlite(path: Path, tabel: str, kunci: list[str]) -> str:
    with sqlite3.connect(path) as con:
        return sidik.sidik_tabel(pd.read_sql_query(f"SELECT * FROM {tabel}", con), kunci)


con = sqlite3.connect(db_ulang)
isi = con.execute("SELECT * FROM fakta_penjualan").fetchall()
con.execute("DELETE FROM fakta_penjualan")
con.executemany(f"INSERT INTO fakta_penjualan VALUES ({', '.join('?' * len(isi[0]))})", isi[::-1])   # urutan lain
con.commit()
try:                                              # menyisipkan lagi baris yang sama: ditolak kunci primer
    con.execute(f"INSERT INTO fakta_penjualan VALUES ({', '.join('?' * len(isi[0]))})", isi[0])
    pesan_pk = "diterima"
except sqlite3.IntegrityError as galat:
    pesan_pk = str(galat)
# tabel tanpa kunci primer: append dua kali menggandakan isinya tanpa galat
contoh_500 = fakta.head(500).drop(columns="waktu_pesanan")
for _ in range(2):
    contoh_500.to_sql("tanpa_kunci", con, if_exists="append", index=False)
n_tanpa_kunci = con.execute("SELECT COUNT(*) FROM tanpa_kunci").fetchone()[0]
con.execute("DROP TABLE tanpa_kunci"); con.commit(); con.close()
percobaan.append({"percobaan": "sqlite_dimuat_ulang_di_tempat",
                  "sidik_berkas_sama": ekstrak.sidik_berkas(db_ulang) == ekstrak.sidik_berkas(db_asli),
                  "sidik_isi_sama": sidik_sqlite(db_ulang, "fakta_penjualan", KUNCI_F) == sidik_sqlite(db_asli, "fakta_penjualan", KUNCI_F)})
tabel_percobaan = pd.DataFrame(percobaan)
tabel_percobaan.to_csv(OUT / "sidik_percobaan_m09.csv", index=False)
print("sisip ulang baris yang sama:", pesan_pk)
print("append dua kali ke tabel tanpa kunci primer:", n_tanpa_kunci, "baris dari", len(contoh_500))
tabel_percobaan
```

```python
B["idem_tabel"], B["idem_sama"], B["idem_berkas_sama"] = len(idem), int(idem.sama.sum()), int(idem.berkas_sama.sum())
B["percobaan"] = tabel_percobaan.set_index("percobaan")[["sidik_berkas_sama", "sidik_isi_sama"]].to_dict("index")
B["append_ganda"] = n_tanpa_kunci
B["ukuran_db"] = (db_asli.stat().st_size, db_ulang.stat().st_size)
print(f"idempotensi: {B['idem_sama']} dari {B['idem_tabel']} sidik isi sama; sidik berkas sama pada {B['idem_berkas_sama']}")
for nama, h in B["percobaan"].items():
    print(f"  {nama:<30} berkas sama: {h['sidik_berkas_sama']!s:<5} isi sama: {h['sidik_isi_sama']}")
print(f"ukuran SQLite: {B['ukuran_db'][0]:,} vs {B['ukuran_db'][1]:,} byte setelah dimuat ulang di tempat".replace(",", "."))
```

### C.3 Metadata run dan lineage

```python
run = json.loads((OUT / "run_m09.json").read_text(encoding="utf-8"))
riwayat = pd.read_csv(OUT / "riwayat_run_m09.csv")
lineage = pd.read_csv(OUT / "lineage_m09.csv")
print({k_: run[k_] for k_ in ["run_id", "mulai_utc", "status", "versi_kode", "urutan_bersihkan", "toko_m07_tersedia"]})
print("sidik masukan:", {k_: v_[:12] for k_, v_ in run["sidik_masukan"].items()})
print(riwayat.tail(3).assign(sidik_keluaran=lambda d: d.sidik_keluaran.str[:12]).to_string(index=False))
lineage
```

```python
B["riwayat_run"] = len(riwayat)
akhir = riwayat.tail(2)
B["run_id_beda"] = bool(akhir.run_id.nunique() == 2)
B["sidik_keluaran_sama"] = bool(akhir.sidik_keluaran.nunique() == 1)
B["versi_kode"] = run["versi_kode"]
B["lineage_tabel"] = len(lineage)
B["lineage_keputusan"] = int(lineage.keputusan.fillna("").str.count("K-").sum())
print(f"dua run terakhir: run_id berbeda {B['run_id_beda']}, sidik keluaran sama {B['sidik_keluaran_sama']}; "
      f"lineage {B['lineage_tabel']} tabel, {B['lineage_keputusan']} rujukan keputusan")
```

### C.4 Uji regresi terhadap Modul 4 dan Modul 6

```python
PENJELASAN = {   # kolom yang boleh berbeda dari keluaran modul, beserta keputusan yang menjelaskannya
    "ongkir": "K-09-001: urutan pembersihan (format dan koreksi sebelum imputasi ongkir)",
    "ongkir_metode": "K-09-001: urutan pembersihan (format dan koreksi sebelum imputasi ongkir)",
    "nilai_barang": "K-09-001: nilai_barang = total_bayar - ongkir, mengikuti ongkir",
}


def uji_regresi(keluaran: Path, urutan: str) -> pd.DataFrame:
    r = regresi.regresi(cfg, keluaran)
    r.insert(0, "urutan", urutan)
    beda = r.status.eq("berbeda")
    r.loc[beda, "keterangan"] = r.kolom[beda].map(PENJELASAN).fillna("BELUM DIJELASKAN")
    r.loc[r.status.eq("belum_ada"), "keterangan"] = "kolom dari langkah yang belum aktif (Tugas Individu)"
    return r


reg = pd.concat([uji_regresi(OUT, "konfigurasi"), uji_regresi(TMP / "modul_2_3_4", "modul_2_3_4")], ignore_index=True)
reg.to_csv(OUT / "regresi_m09.csv", index=False)
print(pd.crosstab([reg.urutan, reg.tabel], reg.status).to_string())
reg[reg.status.isin(["berbeda", "lewat"])]
```

```python
r_modul, r_cfg = reg[reg.urutan.eq("modul_2_3_4")], reg[reg.urutan.eq("konfigurasi")]
B["reg_kolom"] = int(r_cfg.status.isin(["sama", "berbeda"]).sum())
B["reg_modul_beda"] = int(r_modul.status.eq("berbeda").sum())
B["reg_cfg_beda"] = r_cfg[r_cfg.status.eq("berbeda")].set_index(["tabel", "kolom"]).beda.to_dict()
B["reg_belum_dijelaskan"] = int(reg.keterangan.eq("BELUM DIJELASKAN").sum())
B["reg_lewat"] = sorted(set(reg.tabel[reg.status.eq("lewat")]))
print(f"{B['reg_kolom']} kolom dibandingkan; urutan modul: {B['reg_modul_beda']} kolom berbeda; "
      f"urutan konfigurasi: {B['reg_cfg_beda']}; belum dijelaskan {B['reg_belum_dijelaskan']}; lewat {B['reg_lewat']}")
```

### Pembahasan C

- **Dua run, satu sidik.** Run kedua, pada detik yang berbeda dan dengan `run_id` berbeda, memberi
  sidik isi yang sama pada 8 dari 8 tabel (tiga tabel antara, empat tabel *mart*, satu tabel
  karantina). Di mesin ini sidik **berkas** Parquet-nya juga sama, tetapi itu bukan janji: ia
  bergantung pada versi pyarrow dan pilihan penulisannya.
- **Mengapa sidik isi.** Menulis ulang fakta dengan kompresi lain, atau dengan urutan baris diacak,
  mengubah sidik berkas tetapi tidak mengubah sidik isi. Basis data SQLite yang dimuat ulang di tempat
  (hapus lalu sisipkan) berubah byte-nya dan membesar sekitar 9% karena halaman kosong, sementara isinya
  sama. Sebaliknya, satu rupiah yang berubah pada satu baris mengubah sidik isi. Sidik isi dihitung dari
  bentuk kanonik: baris diurutkan menurut kunci, kolom dan format angka tetap, lalu SHA-256.
- **Apa yang merusak idempotensi.** Kolom waktu muat di dalam tabel membuat dua run identik tampak
  berbeda. Memuat dengan `append` ke tabel tanpa kunci primer menggandakan 500 baris menjadi 1.000 tanpa
  galat; pada tabel fakta yang berkunci primer, sisipan kedua ditolak (`UNIQUE constraint failed`).
  Karena itu *mart* dibangun ulang utuh pada setiap run, kunci primer dideklarasikan, dan semua yang
  berubah per run (`run_id`, waktu, lama tiap langkah, versi kode) ditulis di `run_m09.json` dan
  `riwayat_run_m09.csv`, di luar tabel.
- **Metadata run dan lineage.** Tiga hal membuat sebuah run dapat diulang: sidik setiap berkas masukan,
  versi kode (sidik sumber paket dan konfigurasi), dan urutan langkahnya. Dua run terakhir pada riwayat
  ber-`run_id` berbeda dan ber-`sidik_keluaran` sama. Bila sidik keluaran berubah, riwayat menunjukkan
  apakah masukan atau kodenya yang berubah. `lineage_m09.csv` memuat 7 tabel dengan 36 rujukan keputusan.
- **Uji regresi.** 78 kolom pada tiga tabel dibandingkan dengan keluaran Modul 4 dan 6. Pada **urutan
  modul**, tidak ada satu kolom pun yang berbeda: penulisan ulang notebook menjadi paket tidak mengubah
  angka. Pada **urutan konfigurasi**, empat kolom berbeda: `transaksi.ongkir` (22 baris) dan
  `transaksi.ongkir_metode` (61), lalu `pesanan.ongkir` dan `pesanan.nilai_barang` (22 pesanan) yang
  mengikutinya. Keempatnya dijelaskan K-09-001; tidak ada yang "BELUM DIJELASKAN". Kolom `id_entitas`
  berstatus `belum_ada` sampai langkah `pelanggan` Anda tulis.
- **Cara membacanya.** Perbedaan yang menunjuk satu keputusan tercatat adalah keputusan; yang tidak
  dapat dijelaskan adalah galat. Tanpa run pada urutan modul, kedua hal itu tidak dapat dipisahkan:
  22 baris ongkir yang berbeda bisa saja kesalahan salin. Bila berkas acuan Modul 4 atau 6 tidak ada,
  barisnya berstatus `lewat` dan uji ini tidak membuktikan apa pun; itu harus tertulis di laporan.

## Bagian D — Muat ke *mart*: dimensi dan fakta

### D.1 Skema bintang di SQLite dan Parquet

```python
MART = OUT / "mart"
mart = {p.stem: pd.read_parquet(p) for p in sorted(MART.glob("*.parquet"))}
fakta, d_produk, d_waktu, d_wilayah = (mart[n] for n in ["fakta_penjualan", "dim_produk", "dim_waktu", "dim_wilayah"])
con = sqlite3.connect(MART / muat.NAMA_SQLITE)
con.execute("PRAGMA foreign_keys = ON")
isi_db = pd.read_sql_query("SELECT type AS jenis, name AS nama FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name", con)
isi_db["baris"] = [con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] if j in ("table", "view") else None
                   for j, n in zip(isi_db.jenis, isi_db.nama)]
print("pelanggaran kunci asing:", len(con.execute("PRAGMA foreign_key_check").fetchall()))
print({n: df.shape for n, df in mart.items()})
isi_db
```

```python
# Satu pertanyaan, dua mesin: omzet per kategori dan provinsi (kueri bintang) di SQLite dan di pandas.
SQL_BINTANG = """
SELECT p.kategori, w.provinsi, COUNT(DISTINCT f.id_pesanan) AS pesanan, SUM(f.total_bayar) AS omzet
FROM fakta_penjualan f
JOIN dim_produk  p ON p.kode_produk = f.kode_produk
JOIN dim_wilayah w ON w.kota = f.kota_tujuan
WHERE f.masuk_omzet = 1
GROUP BY p.kategori, w.provinsi ORDER BY p.kategori, w.provinsi"""
dari_sql = pd.read_sql_query(SQL_BINTANG, con)
dari_pandas = (fakta[fakta.masuk_omzet]
               .merge(d_produk[["kode_produk", "kategori"]], on="kode_produk", validate="many_to_one")
               .merge(d_wilayah.rename(columns={"kota": "kota_tujuan"}), on="kota_tujuan", validate="many_to_one")
               .groupby(["kategori", "provinsi"], as_index=False)
               .agg(pesanan=("id_pesanan", "nunique"), omzet=("total_bayar", "sum")))
print("SQLite = pandas:", dari_sql.equals(dari_pandas.astype(dari_sql.dtypes.to_dict())), "|", len(dari_sql), "baris")
omzet_bulanan = pd.read_sql_query("SELECT * FROM v_omzet_bulanan ORDER BY bulan", con)
OMZET = int(fakta.total_bayar[fakta.masuk_omzet].sum())
assert int(omzet_bulanan.omzet.sum()) == OMZET == int(dari_sql.omzet.sum())
omzet_bulanan.tail(3)
```

### D.2 Satu definisi omzet, empat angka yang direkonsiliasi

```python
baris_selesai = fakta.status.eq("selesai")
waktu_baris_sah = t9.set_index(KUNCI_T).waktu_wib.notna().to_numpy()       # t9 dan fakta sejajar (urutan sama)
assert (t9.id_pesanan.to_numpy() == fakta.id_pesanan.to_numpy()).all()
ditolak_db = ~fakta.produk_dikenal | fakta.jumlah.isna()                    # ditolak constraint Modul 8
definisi = [
    ("mart (butir pesanan): selesai dan waktu PESANAN sah", fakta.masuk_omzet),
    ("Modul 4 (butir baris): selesai dan waktu BARIS sah", baris_selesai & waktu_baris_sah),
    ("Modul 8 (basis data): selesai, tanpa baris yang ditolak constraint", baris_selesai & ~ditolak_db),
    ("semua status", pd.Series(True, index=fakta.index)),
]
rekon_omzet = pd.DataFrame([{"definisi": nama, "baris": int(m.sum()), "pesanan": int(fakta.id_pesanan[m].nunique()),
                             "omzet": int(fakta.total_bayar[m].sum())} for nama, m in definisi])
rekon_omzet["selisih_terhadap_mart"] = rekon_omzet.omzet - OMZET
rekon_omzet.to_csv(OUT / "rekonsiliasi_omzet_m09.csv", index=False)
rekon_omzet
```

```python
o = rekon_omzet.set_index("definisi").omzet
B["omzet"], B["omzet_pesanan"] = OMZET, int(fakta.id_pesanan[fakta.masuk_omzet].nunique())
B["omzet_baris"], B["omzet_db"], B["omzet_semua"] = int(o.iloc[1]), int(o.iloc[2]), int(o.iloc[3])
m_nat = fakta.masuk_omzet & ~waktu_baris_sah                               # baris ber-NaT yang pesanannya berwaktu
B["baris_terselamatkan"], B["baris_terselamatkan_rp"] = int(m_nat.sum()), int(fakta.total_bayar[m_nat].sum())
m_tw = baris_selesai & ~fakta.masuk_omzet                                  # selesai tanpa waktu pesanan
B["selesai_tanpa_waktu"] = (int(fakta.id_pesanan[m_tw].nunique()), int(fakta.total_bayar[m_tw].sum()))
m_tolak = baris_selesai & ditolak_db
B["tolak_selesai"] = (int(m_tolak.sum()), int(fakta.total_bayar[m_tolak].sum()))
B["tolak_semua"] = (int(ditolak_db.sum()), int(fakta.total_bayar[ditolak_db].sum()))
assert B["omzet_baris"] + B["baris_terselamatkan_rp"] == OMZET
assert OMZET + B["selesai_tanpa_waktu"][1] - B["tolak_selesai"][1] == B["omzet_db"]
print(f"mart {rp(OMZET)} ({B['omzet_pesanan']} pesanan)")
print(f"  = Modul 4 {rp(B['omzet_baris'])} + {B['baris_terselamatkan']} baris ber-NaT pada pesanan berwaktu {rp(B['baris_terselamatkan_rp'])}")
print(f"  = Modul 8 {rp(B['omzet_db'])} - {B['selesai_tanpa_waktu'][0]} pesanan selesai tanpa waktu {rp(B['selesai_tanpa_waktu'][1])} "
      f"+ {B['tolak_selesai'][0]} baris selesai yang ditolak {rp(B['tolak_selesai'][1])}")
```

### D.3 Anggota "tidak dikenal" dan atribut yang salah alamat

```python
tersirat = d_produk[~d_produk.produk_dikenal]
print("dim_produk:", len(d_produk), "baris =", int(d_produk.produk_dikenal.sum()), "katalog +", len(tersirat), "anggota tersirat")
print(tersirat[["kode_produk", "kategori", "nama_produk", "harga_katalog_rp", "produk_dikenal"]].head(3).to_string(index=False))
print("\ndim_waktu, anggota tidak diketahui:")
print(d_waktu[d_waktu.id_tanggal.eq(integrasi.ID_TANGGAL_TAK_DIKETAHUI)].to_string(index=False))
d_produk.toko_sumber_profil.value_counts(dropna=False).rename("produk").to_frame().T
```

```python
f_tak = ~fakta.produk_dikenal
B["tersirat"], B["tak_dikenal_baris"] = len(tersirat), int(f_tak.sum())
B["tak_dikenal_omzet"] = (int((f_tak & fakta.masuk_omzet).sum()), int(fakta.total_bayar[f_tak & fakta.masuk_omzet].sum()))
B["tak_dikenal_semua_rp"] = int(fakta.total_bayar[f_tak].sum())
# bila 76 baris itu dikarantina (atau ditolak kunci asing) alih-alih diberi anggota tersirat
sisa = fakta[~f_tak]
B["pesanan_tanpa_baris"] = int(fakta.id_pesanan.nunique() - sisa.id_pesanan.nunique())
B["tanggal_0"] = (int(fakta.id_tanggal.eq(0).sum()), int(fakta.id_pesanan[fakta.id_tanggal.eq(0)].nunique()),
                  int(fakta.total_bayar[fakta.id_tanggal.eq(0)].sum()))
B["nat_baris"] = int(t9.waktu_wib.isna().sum())
B["tamu"] = (int(fakta.pembeli_tamu.sum()), int(fakta.id_pesanan[fakta.pembeli_tamu].nunique()),
             int(fakta.total_bayar[fakta.pembeli_tamu & fakta.masuk_omzet].sum()))
B["periode"] = {"hari": int(d_waktu.tanggal.notna().sum()),
                "minggu_tak_lengkap": sorted(d_waktu.minggu[d_waktu.minggu_lengkap.eq(False)].unique()),
                "bulan_tak_lengkap": sorted(d_waktu.bulan[d_waktu.bulan_lengkap.eq(False)].unique())}
kat = d_produk[d_produk.produk_dikenal]
per_toko = kat.groupby("id_toko").agg(provinsi=("provinsi_asal", "nunique"), rating=("rating_katalog", "nunique"))
B["toko"] = int(kat.id_toko.nunique())
B["toko_multi_provinsi"], B["toko_multi_rating"] = int(per_toko.provinsi.gt(1).sum()), int(per_toko.rating.gt(1).sum())
B["profil_toko"] = d_produk.toko_sumber_profil.value_counts(dropna=False).to_dict()
B["asal_beda_toko"] = int((kat.toko_provinsi.notna() & kat.provinsi_asal.ne(kat.toko_provinsi)).sum())
B["produk_berprofil"] = int(kat.toko_provinsi.notna().sum())
print(f"produk di luar katalog: {B['tersirat']} anggota tersirat, {B['tak_dikenal_baris']} baris fakta ({rp(B['tak_dikenal_semua_rp'])}); "
      f"{B['tak_dikenal_omzet'][0]} baris masuk omzet {rp(B['tak_dikenal_omzet'][1])}; bila dibuang, {B['pesanan_tanpa_baris']} pesanan tanpa baris")
print(f"tanggal tidak diketahui: {B['tanggal_0'][0]} baris fakta ({B['tanggal_0'][1]} pesanan, {rp(B['tanggal_0'][2])}) dari {B['nat_baris']} baris ber-NaT")
print(f"pembeli tamu: {B['tamu'][0]} baris, {B['tamu'][1]} pesanan, omzet {rp(B['tamu'][2])}; id_pelanggan dibiarkan kosong")
print(f"periode: {B['periode']}")
print(f"toko: {B['toko_multi_provinsi']} dari {B['toko']} punya lebih dari satu provinsi_asal, {B['toko_multi_rating']} lebih dari satu rating_katalog; "
      f"provinsi_asal berbeda dari toko_provinsi pada {B['asal_beda_toko']} dari {B['produk_berprofil']} produk berprofil; sumber profil {B['profil_toko']}")
```

### D.4 Waktu per langkah dan tipe hemat memori

```python
kinerja = pd.DataFrame(run["langkah"])
kinerja["porsi"] = kinerja.detik / kinerja.detik.sum()
kinerja.to_csv(OUT / "kinerja_m09.csv", index=False)

KOLOM_KATEGORI = ["kota_tujuan", "kanal", "metode_bayar", "kurir", "status", "kode_produk"]
hemat = fakta.astype({k_: "category" for k_ in KOLOM_KATEGORI})
memori = pd.Series({"apa adanya": fakta.memory_usage(deep=True).sum(), "category": hemat.memory_usage(deep=True).sum()}) / 1e6
fakta.to_csv(TMP / "fakta.csv", index=False)
ukuran = pd.Series({"parquet": (MART / "fakta_penjualan.parquet").stat().st_size, "csv": (TMP / "fakta.csv").stat().st_size}) / 1e6
print("memori (MB):", memori.round(2).to_dict(), "| berkas (MB):", ukuran.round(2).to_dict())
print("sidik isi sama setelah category:", sidik.sidik_tabel(hemat, KUNCI_F) == sidik.sidik_tabel(fakta, KUNCI_F))
kinerja.round(3).T
```

```python
B["detik_total"] = float(kinerja.detik.sum())
B["langkah_terlama"] = (kinerja.langkah[kinerja.detik.idxmax()], float(kinerja.porsi.max() * 100))
B["detik_validasi"] = float(kinerja.detik[kinerja.tahap.str.startswith("validasi")].sum())
B["memori"] = (float(memori.iloc[0]), float(memori.iloc[1]), float(100 * (1 - memori.iloc[1] / memori.iloc[0])))
B["ukuran"] = (float(ukuran["parquet"]), float(ukuran["csv"]))
mulai = time.perf_counter(); pd.read_parquet(MART / "fakta_penjualan.parquet"); semua_kolom = time.perf_counter() - mulai
mulai = time.perf_counter(); pd.read_parquet(MART / "fakta_penjualan.parquet", columns=["id_tanggal", "total_bayar", "masuk_omzet"])
tiga_kolom = time.perf_counter() - mulai
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.barh(kinerja.langkah, kinerja.detik, color=["C1" if t_.startswith("validasi") else "C0" for t_ in kinerja.tahap])
ax.invert_yaxis(); ax.set_xlabel("detik"); ax.set_title(f"Waktu per langkah (total {angka(B['detik_total'], 2)} detik; jingga = validasi)")
fig.tight_layout(); fig.savefig(OUT / "03_waktu_langkah.png", dpi=110); plt.show()
print(f"run {angka(B['detik_total'], 2)} detik; terlama {B['langkah_terlama'][0]}; memori fakta {angka(B['memori'][0], 2)} -> "
      f"{angka(B['memori'][1], 2)} MB (hemat {angka(B['memori'][2])}%); Parquet {angka(B['ukuran'][0], 2)} MB vs CSV {angka(B['ukuran'][1], 2)} MB; "
      f"baca 3 kolom {1000 * tiga_kolom:.0f} ms vs semua kolom {1000 * semua_kolom:.0f} ms")
```

### D.5 Log keputusan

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
    {"id": "K-09-001", "modul": 9, "sumber_kolom": "transaksi.ongkir;config.urutan_bersihkan",
     "temuan": "hasil imputasi ongkir bergantung pada urutan langkah pembersihan",
     "bukti": (f"ongkir isian median {B['median_modul']} (urutan modul) -> {B['median_koreksi_dulu']} (koreksi nilai dulu) -> "
               f"{B['median_konfigurasi']} (format dan koreksi dulu); sebab gagal turun {B['sebab_median']}; nilai berubah pada "
               f"{B['ongkir_berubah']} baris, jumlah ongkir {rp(B['ongkir_selisih'])}, total_bayar tetap"),
     "tindakan": "urutan_bersihkan = format, koreksi_nilai, imputasi_ongkir, total_bayar; ditulis di config.yaml dan diperiksa saat dimuat",
     "alasan": "imputasi memakai kolom lain sebagai saksi, jadi saksi harus sudah benar; urutan modul adalah urutan belajar, bukan urutan ketergantungan (lanjutan K-04-008)",
     "baris_terdampak": B["median_modul"], "id_anomali": "A-01"},
    {"id": "K-09-002", "modul": 9, "sumber_kolom": "log-keputusan.csv;pipeline_lapak.alur.KEPUTUSAN",
     "temuan": "tidak semua keputusan Modul 2-8 menjadi kode pipeline",
     "bukti": (f"{B['keputusan_kode']} dari {B['keputusan_lama']} keputusan dipetakan ke langkah dan fungsi; "
               f"sisanya per modul {B['keputusan_bukan_kode_modul']} (sensor {B['keputusan_sensor']})"),
     "tindakan": "peta keputusan -> (langkah, fungsi) disimpan di paket dan ditulis ke lineage; ambang dan tabel pemetaan pindah ke config.yaml",
     "alasan": "keputusan analisis dan keputusan di luar lingkup mart penjualan tidak mengubah tabel; memaksanya masuk menambah kode tanpa pemakai",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-09-003", "modul": 9, "sumber_kolom": "pipeline_lapak.validasi;keluaran/mutu_m09.csv",
     "temuan": "satu tindakan untuk semua aturan tidak dapat dipakai",
     "bukti": (f"{B['aturan_masuk_dilanggar']} dari {B['aturan_masuk']} aturan masuk dilanggar: semuanya 'hentikan' = tidak ada keluaran; "
               f"semuanya 'karantina' = {B['karantina_semua']} baris ({angka(B['karantina_semua_persen'])}%, {rp(B['karantina_semua_rp'])}) keluar; "
               f"laporan mutu {B['aturan']} aturan {B['aturan_status']}"),
     "tindakan": "hentikan untuk pelanggaran struktur dan pasca-kondisi; karantina untuk baris yang tidak boleh mengalir; tandai untuk yang ditangani tahap berikutnya",
     "alasan": "baris yang dapat diperbaiki dengan bukti tidak dikarantina; pasca-kondisi yang gagal berarti kode salah, bukan data",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-09-004", "modul": 9, "sumber_kolom": "transaksi.*;keluaran/karantina/transaksi.parquet",
     "temuan": "duplikat transaksi dipindahkan ke karantina, bukan dibuang",
     "bukti": (f"{B['mentah']} = {B['antara']} + {B['karantina']} ({B['karantina_jenis']}, {rp(B['karantina_rp'])}); "
               f"drop_duplicates() {B['drop_semua_kolom']}, drop_duplicates('id_pesanan') {B['drop_id_saja']}, "
               f"inner join katalog {B['inner_hilang']} baris hilang tanpa catatan"),
     "tindakan": "aturan D-01 bertindakan karantina; muatan mentah, aturan, alasan, dan baris yang dipertahankan disimpan; D-03 merekonsiliasi",
     "alasan": "baris yang keluar dari aliran harus dapat ditunjukkan dan dihitung; rekonsiliasi gagal bila ada yang hilang",
     "baris_terdampak": B["karantina"], "id_anomali": "A-09;A-10"},
    {"id": "K-09-005", "modul": 9, "sumber_kolom": "transaksi.ongkir;transaksi.total_bayar",
     "temuan": "ongkir deduktif yang menyerap kesalahan total_bayar dapat dikenali dengan saksi di luar identitas",
     "bukti": (f"ongkir teramati tunggal pada {B['saksi_kunci']} kombinasi (provinsi, produk, jumlah), {B['saksi_kunci_ganda']} ganda; "
               f"{B['deduktif_bersaksi']} dari {B['deduktif']} ongkir deduktif bersaksi, selisih {B['saksi_selisih']}; "
               f"dugaan pada {B['saksi_tak_teruji']} tanpa saksi {angka(B['saksi_duga_sisa'])} baris"),
     "tindakan": "aturan B-19 menandai; nilai tidak diubah dan baris tetap berstatus tidak_dapat_diperiksa",
     "alasan": "saksi hanya menjangkau sebagian baris; mengoreksi yang terjangkau saja membuat perlakuan tidak seragam, jadi risikonya dilaporkan",
     "baris_terdampak": B["saksi_beda"], "id_anomali": "A-08"},
    {"id": "K-09-006", "modul": 9, "sumber_kolom": "keluaran/sidik_m09.csv;keluaran/run_m09.json",
     "temuan": "idempotensi dibuktikan dengan sidik isi; metadata run tidak boleh berada di dalam tabel",
     "bukti": (f"dua run: {B['idem_sama']} dari {B['idem_tabel']} sidik isi sama, run_id berbeda; kompresi lain dan urutan baris lain mengubah "
               f"berkas tetapi tidak isi; kolom waktu muat mengubah isi; append tanpa kunci primer {B['append_ganda']} baris dari 500"),
     "tindakan": "sidik isi = SHA-256 bentuk kanonik (urut kunci, format tetap); run_id, waktu, dan versi kode di run_m09.json; mart dibangun ulang utuh",
     "alasan": "sidik berkas bergantung pada kompresi, versi pustaka, dan tata letak halaman; kolom yang berubah setiap run membuat dua run identik tampak berbeda",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-09-007", "modul": 9, "sumber_kolom": "keluaran/regresi_m09.csv",
     "temuan": "keluaran pipeline sama dengan Modul 4 dan 6 pada urutan modul; berbeda hanya karena K-09-001",
     "bukti": (f"{B['reg_kolom']} kolom dibandingkan; urutan modul {B['reg_modul_beda']} kolom berbeda; urutan konfigurasi "
               f"{ {'.'.join(k_): v_ for k_, v_ in B['reg_cfg_beda'].items()} }; belum dijelaskan {B['reg_belum_dijelaskan']}; lewat {B['reg_lewat']}"),
     "tindakan": "uji regresi dijalankan pada setiap perubahan paket; setiap kolom yang berbeda wajib menunjuk satu keputusan",
     "alasan": "tanpa pembanding, penulisan ulang ke paket dapat mengubah angka tanpa ada yang tahu; perbedaan yang dijelaskan adalah keputusan, yang tidak adalah galat",
     "baris_terdampak": B["ongkir_berubah"], "id_anomali": "-"},
    {"id": "K-09-008", "modul": 9, "sumber_kolom": "fakta_penjualan.masuk_omzet;fakta_penjualan.waktu_pesanan",
     "temuan": "definisi omzet mart berbutir pesanan; tiga definisi lain direkonsiliasi",
     "bukti": (f"mart {rp(B['omzet'])} ({B['omzet_pesanan']} pesanan) = Modul 4 {rp(B['omzet_baris'])} + {B['baris_terselamatkan']} baris "
               f"{rp(B['baris_terselamatkan_rp'])} = Modul 8 {rp(B['omzet_db'])} - {rp(B['selesai_tanpa_waktu'][1])} + {rp(B['tolak_selesai'][1])}"),
     "tindakan": "masuk_omzet = status selesai dan waktu pesanan (paling awal di antara barisnya) sah; disimpan sebagai atribut baris fakta",
     "alasan": "status dan waktu adalah atribut pesanan (K-06-001, K-08-003); definisi berbutir baris membuang baris sah dari pesanan yang berwaktu",
     "baris_terdampak": B["baris_terselamatkan"], "id_anomali": "A-11"},
    {"id": "K-09-009", "modul": 9, "sumber_kolom": "dim_produk.produk_dikenal;fakta_penjualan.kode_produk",
     "temuan": "baris berkode produk di luar katalog diberi anggota dimensi tersirat, bukan ditolak",
     "bukti": (f"{B['tersirat']} anggota tersirat, {B['tak_dikenal_baris']} baris fakta {rp(B['tak_dikenal_semua_rp'])}; {B['tak_dikenal_omzet'][0]} baris "
               f"masuk omzet {rp(B['tak_dikenal_omzet'][1])}; bila ditolak, {B['pesanan_tanpa_baris']} pesanan tanpa baris; Modul 8 menolak {B['tolak_semua'][0]} baris {rp(B['tolak_semua'][1])}"),
     "tindakan": "dim_produk memuat kode itu dengan kategori 'Tidak dikenal' dan produk_dikenal = False; aturan B-18 dan P-13 menandai",
     "alasan": "basis data operasional menolak karena katalog adalah sumber kebenaran produk; mart analitik harus merekonsiliasi omzet, jadi barisnya tetap ada dan ditandai",
     "baris_terdampak": B["tak_dikenal_baris"], "id_anomali": "A-16"},
    {"id": "K-09-010", "modul": 9, "sumber_kolom": "dim_produk.provinsi_asal;dim_produk.rating_katalog;dim_produk.toko_provinsi;dim_waktu.id_tanggal;fakta_penjualan.id_pelanggan",
     "temuan": "atribut ditempatkan menurut butirnya; anggota tidak diketahui hanya untuk yang beridentitas",
     "bukti": (f"{B['toko_multi_provinsi']} dari {B['toko']} toko lebih dari satu provinsi_asal, {B['toko_multi_rating']} lebih dari satu rating_katalog; "
               f"profil toko {B['profil_toko']}; id_tanggal 0 pada {B['tanggal_0'][0]} baris ({B['tanggal_0'][1]} pesanan); "
               f"pembeli tamu {B['tamu'][0]} baris dibiarkan kosong"),
     "tindakan": "provinsi_asal dan rating_katalog menjadi atribut produk; toko_* hanya dari profil toko Modul 7 (kosong bila tidak ada); id_tanggal 0 untuk pesanan tanpa waktu; pembeli tamu tanpa anggota dimensi",
     "alasan": "memilih satu provinsi per toko dari katalog membuang ketidakkonsistenan tanpa catatan; satu anggota 'tamu' menciptakan pelanggan fiktif berpesanan terbanyak (K-02-008)",
     "baris_terdampak": B["tanggal_0"][0], "id_anomali": "A-11"},
])
con.close()
shutil.rmtree(TMP, ignore_errors=True)
log[log.id.str.startswith("K-09")][["id", "sumber_kolom", "tindakan", "baris_terdampak"]]
```

### Pembahasan D

- **Skema bintang.** Fakta berbutir baris pesanan (24.000 baris, kunci `id_pesanan` dan `baris_ke`),
  dengan tiga dimensi pada lingkup terbimbing: `dim_waktu` (547 baris), `dim_wilayah` (10), dan
  `dim_produk` (926). SQLite menagih kunci asingnya: nol pelanggaran. Kueri bintang omzet per kategori
  dan provinsi memberi 79 baris yang sama persis di SQLite dan di pandas, dan jumlahnya sama dengan
  omzet. Rupiah disimpan sebagai bilangan bulat, sehingga penjumlahannya eksak.
- **Satu definisi omzet, empat angka.** *Mart* memakai definisi berbutir **pesanan**: status selesai
  dan waktu pesanan (paling awal di antara barisnya) sah. Hasilnya Rp 8.024.250.000 dari 12.985
  pesanan. Definisi Modul 4 (berbutir baris) Rp 2.018.100 lebih kecil: 9 baris berwaktu tidak sah milik
  pesanan yang baris lainnya berwaktu. Basis data Modul 8 berangka Rp 8.010.787.975: ia memuat 7
  pesanan selesai tanpa waktu (Rp 4.814.575) dan tidak memuat 60 baris selesai yang ditolak
  *constraint* (Rp 18.276.600). Kedua rekonsiliasi itu ditulis sebagai `assert` sampai rupiah terakhir.
- **Produk di luar katalog.** 76 baris fakta (Rp 23,2 juta; 59 di antaranya masuk omzet, Rp 18,2 juta)
  merujuk 76 kode yang tidak ada di katalog. Modul 8 menolaknya lewat kunci asing, dan itu benar untuk
  basis data operasional: katalog adalah sumber kebenaran produk. Untuk *mart* analitik, menolaknya
  berarti omzet tidak cocok dengan tabel pesanan dan 39 pesanan kehilangan seluruh barisnya. Maka
  `dim_produk` memuat 76 **anggota tersirat** berkategori "Tidak dikenal" dan `produk_dikenal = False`:
  kunci asing tetap utuh, barisnya tetap terhitung, dan aturan `B-18` serta `P-13` menandainya.
- **Tidak semua "tidak diketahui" diberi anggota.** Pesanan tanpa waktu sah merujuk `id_tanggal` 0:
  hanya 8 baris (8 pesanan, Rp 6,7 juta) dari 18 baris berwaktu tidak sah, karena waktu adalah atribut
  pesanan. Pembeli tamu (411 baris, 268 pesanan, omzet Rp 147,2 juta) **tidak** diberi anggota dimensi:
  kode produk yang tidak dikenal masih sebuah identitas, sedangkan "tamu" bukan satu orang, dan satu
  anggota "tamu" menjadi pelanggan fiktif berpesanan terbanyak (K-02-008).
- **Atribut yang salah alamat.** Di katalog, `provinsi_toko` berbeda antarproduk pada 166 dari 177
  toko dan `rating_toko` pada 161, sehingga keduanya atribut baris produk dan dinamai `provinsi_asal`
  dan `rating_katalog`. Atribut toko yang sebenarnya (`toko_kota`, `toko_provinsi`, `toko_rating`,
  `toko_status`) hanya berasal dari profil toko Modul 7. Bila `toko_m07.parquet` tersedia, 545 dari 850
  produk ber-`provinsi_asal` berbeda dari provinsi tokonya; bila tidak ada, kolom `toko_*` kosong dan
  `toko_sumber_profil` bernilai `katalog` pada semua produk. Kosong itu jujur; modus katalog tidak.
- **Periode.** `dim_waktu` menghitung kelengkapan dari 546 tanggal berurutan: minggu `2024-12-30` dan
  `2026-06-29` tidak lengkap, semua bulan lengkap. Bendera itu dihitung ulang pada setiap run.
- **Kinerja.** Satu run sekitar satu sampai dua detik; langkah terlama adalah `muat` (menulis SQLite baris
  demi baris), bukan pembersihan, dan validasi mengambil sebagian kecil waktu. Menjadikan enam kolom
  berulang bertipe `category` menghemat sekitar 40% memori fakta tanpa mengubah sidik isinya. Parquet
  fakta sekitar seperlima ukuran CSV-nya, dan membaca tiga kolom lebih cepat daripada membaca semuanya.
- **Log.** Sepuluh baris `K-09-001` sampai `K-09-010`, semuanya dengan bukti dari variabel.

## Latihan 9.1 — Dari sel monolitik ke fungsi murni dan uji unit

**Dinilai.** Kerjakan di laboratorium; jawabannya ditulis pada **`dw-module-09/latihan-refactor.md`** dan
diunggah ke tugas *Latihan Mandiri di Lab — Modul 09*.

Sel di bawah adalah potongan notebook lama seorang rekan: satu sel yang membaca, membersihkan, dan
menyimpan pelanggan web. Ia berjalan tanpa galat.

1. Jalankan sel itu, lalu daftar setiap hal yang membuatnya sulit diuji dan sulit dijalankan ulang
   (masukan dan keluaran tersembunyi, konstanta, urutan, penanganan galat).
2. Pecah menjadi **fungsi murni**, satu tanggung jawab per fungsi (nomor HP, tanggal daftar, tahun
   lahir, kota), tanpa membaca atau menulis berkas di dalamnya. Fungsi yang sudah ada di paket boleh dipakai.
3. Tulis **sekurang-kurangnya delapan uji unit** kecil dengan masukan buatan tangan, termasuk kasus
   tepi dan sekurang-kurangnya satu uji bahwa masukan yang tidak sah **menimbulkan galat**. Simpan
   hasilnya ke `keluaran/uji_unit_m09.csv` (kolom `uji`, `fungsi`, `masukan`, `harapan`, `hasil`, `lulus`).
4. Bandingkan keluaran fungsi Anda dengan keluaran sel monolitik pada data sebenarnya, kolom demi
   kolom. Berapa baris yang berbeda per kolom, siapa yang benar, dan uji mana yang menangkapnya?

```python
# TODO Latihan 9.1: sel monolitik milik rekan Anda. Jalankan apa adanya, lalu kerjakan butir 1-4 di sel berikutnya.
warnings.filterwarnings("ignore", message="Parsing dates")
web_mono = pd.read_csv(ROOT / "data" / "raw" / "pelanggan_web.csv", dtype=str)
web_mono = web_mono.drop_duplicates()
web_mono["no_hp"] = "+62" + web_mono["no_hp"].str.replace(r"\D", "", regex=True).str.lstrip("0").str.replace(r"^62", "", regex=True)
web_mono["tgl_daftar"] = pd.to_datetime(web_mono["tgl_daftar"], format="mixed", dayfirst=True, errors="coerce")
web_mono["tahun_lahir"] = pd.to_datetime(web_mono["tgl_lahir"]).dt.year
web_mono["kota"] = web_mono["kota"].str.replace("Kota ", "").str.strip().str.title()
# web_mono.to_csv(OUT / "pelanggan_web_bersih.csv")      # baris asli rekan Anda; dimatikan agar tidak menulis berkas
print(web_mono.shape, "| tgl_daftar kosong:", int(web_mono.tgl_daftar.isna().sum()))
```

```python
# TODO 1: daftar masalah sel monolitik (tulis di latihan-refactor.md)
def sel_monolitik(df: pd.DataFrame) -> pd.DataFrame:
    w = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w["no_hp"] = "+62" + w["no_hp"].str.replace(r"\D", "", regex=True).str.lstrip("0").str.replace(r"^62", "", regex=True)
        w["tgl_daftar"] = pd.to_datetime(w["tgl_daftar"], format="mixed", dayfirst=True, errors="coerce")
        w["tahun_lahir"] = pd.to_datetime(w["tgl_lahir"]).dt.year
        w["kota"] = w["kota"].str.replace("Kota ", "").str.strip().str.title()
    return w


probe = pd.DataFrame({
    "no_hp":      ["0812-3456-7890", "+62 812 3456 7890", "+62 (0)812 3456 7890", "abc"],
    "tgl_daftar": ["2025-03-04", "04/03/2025", "31/02/2025", "bukan tanggal"],
    "tgl_lahir":  ["1999-05-17", "1900-01-01", "2000-12-31", "1985-07-04"],
    "kota":       ["Kota Medan", "KOTA PADANG", "Plg", "B. Lampung"],
})
hasil_probe = sel_monolitik(probe)
bukti = pd.concat({"masukan": probe[["no_hp", "tgl_daftar", "tgl_lahir", "kota"]],
                   "monolitik": hasil_probe[["no_hp", "tgl_daftar", "tahun_lahir", "kota"]]}, axis=1)
print(bukti.to_string())
print("\nTanggal gagal terbaca diam-diam (NaT):", int(hasil_probe.tgl_daftar.isna().sum()), "dari", len(probe), "baris")
```

```python
# TODO 2: fungsi murni: normal_hp, urai_tanggal_daftar, tahun_lahir, kota_kanonik (tanpa membaca/menulis berkas)
import re

# Semua konstanta ada di satu tempat; tidak ada yang tersembunyi di dalam fungsi.
POLA_E164 = r"\+628\d{7,11}"
FORMAT_TGL_DAFTAR = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d",
                     "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y")   # hari-bulan-tahun (Indonesia)
FORMAT_TGL_LAHIR = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")
PENANDA_TGL_LAHIR = "1900-01-01"          # sama dengan config.penanda.tanggal_lahir


def _teks(x: pd.Series) -> pd.Series:
    """Teks bersih: tipe string, spasi tepi dibuang; sel kosong tetap <NA>."""
    return x.astype("string").str.strip()


def normal_hp(teks: pd.Series, ketat: bool = True) -> pd.Series:
    """Nomor HP Indonesia -> E.164 (+628...). Kosong -> NA; nomor di luar pola -> ValueError (ketat) atau NA."""
    t = _teks(teks)
    kosong = t.fillna("").eq("")
    digit = (t.fillna("").str.replace(r"\D", "", regex=True)
              .str.replace(r"^0062", "62", regex=True)        # awalan internasional 00 62
              .str.replace(r"^620", "62", regex=True)         # "+62 (0)812": nol dalam kurung dibuang
              .str.replace(r"^0", "62", regex=True)           # 0812 -> 62812
              .str.replace(r"^(?=8)", "62", regex=True))      # 812 -> 62812
    e164 = "+" + digit
    salah = ~e164.str.fullmatch(POLA_E164).fillna(False).astype(bool) & ~kosong
    if salah.any() and ketat:
        raise ValueError(f"no_hp: {int(salah.sum())} nomor tidak sah, misalnya {t[salah].unique()[:5].tolist()}")
    return e164.mask(salah | kosong)


def _urai(t: pd.Series, formats: tuple, ketat: bool, nama: str) -> pd.Series:
    """Coba format satu per satu (eksplisit, tanpa tebakan hari/bulan). Yang tak cocok: ValueError atau NaT."""
    kosong = t.fillna("").eq("")
    hasil = pd.Series(pd.NaT, index=t.index, dtype="datetime64[us]")
    for pola in formats:
        w = pd.to_datetime(t, format=pola, errors="coerce")
        isi = w.notna() & hasil.isna()
        hasil[isi] = w[isi]
    gagal = hasil.isna() & ~kosong
    if gagal.any() and ketat:
        raise ValueError(f"{nama}: {int(gagal.sum())} nilai tidak cocok format mana pun, misalnya {t[gagal].unique()[:5].tolist()}")
    return hasil


def urai_tanggal_daftar(teks: pd.Series, ketat: bool = True) -> pd.Series:
    """Teks -> datetime (WIB, naif). Kosong -> NaT; tidak terbaca atau mustahil (31/02) -> ValueError (ketat) atau NaT."""
    return _urai(_teks(teks), FORMAT_TGL_DAFTAR, ketat, "tgl_daftar")


def tahun_lahir(teks: pd.Series, penanda: str = PENANDA_TGL_LAHIR, ketat: bool = True) -> pd.Series:
    """Teks tanggal lahir -> tahun (Int64). Penanda 1900-01-01 berarti 'tidak diketahui' -> NA, bukan tahun 1900."""
    w = _urai(_teks(teks), FORMAT_TGL_LAHIR, ketat, "tgl_lahir")
    w = w.mask(w.eq(pd.Timestamp(penanda)))
    return w.dt.year.astype("Int64")


def kota_kanonik(teks: pd.Series, cfg: dict, ketat: bool = True) -> pd.Series:
    """Penulisan kota -> nama kanonik dari cfg['kota_layanan'] (+ cfg['peta_khusus']['kota']). Di luar daftar: ValueError."""
    t = _teks(teks)
    acuan = {bersihkan.kunci_wilayah(k): k for k in cfg["kota_layanan"]}
    khusus = {bersihkan.kunci_wilayah(k): v for k, v in cfg["peta_khusus"]["kota"].items()}
    peta = acuan | khusus                                   # peta khusus menang atas pencocokan otomatis
    kosong = t.fillna("").eq("")
    hasil = t.fillna("").map(bersihkan.kunci_wilayah).map(peta)
    salah = hasil.isna() & ~kosong
    if salah.any() and ketat:
        raise ValueError(f"kota: {int(salah.sum())} nilai belum terpetakan, misalnya {t[salah].unique()[:5].tolist()}")
    return hasil.mask(kosong)


cfg9 = konfigurasi.muat(CONFIG)          # dibaca di LUAR fungsi; fungsi hanya menerima cfg sebagai argumen
print("fungsi siap:", [f.__name__ for f in (normal_hp, urai_tanggal_daftar, tahun_lahir, kota_kanonik)])
```

```python
# TODO 3: >= 8 uji unit, termasuk satu yang mengharapkan galat -> OUT / "uji_unit_m09.csv"

def _t(v) -> str:
    return "NA" if pd.isna(v) else str(v)


def jalankan_uji(kode, nama_fungsi, fungsi, masukan, harapan) -> dict:
    """Satu uji = satu masukan buatan tangan. ``harapan``: nilai yang diharapkan, atau kelas galat (mis. ValueError)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hasil = _t(fungsi(pd.Series([masukan], dtype="object")).iloc[0])
        except Exception as galat:                          # galat juga merupakan hasil yang dapat diuji
            hasil = type(galat).__name__
    harapan_t = harapan.__name__ if isinstance(harapan, type) else _t(harapan)
    return {"uji": kode, "fungsi": nama_fungsi, "masukan": _t(masukan), "harapan": harapan_t,
            "hasil": hasil, "lulus": hasil == harapan_t}


FUNGSI = {"normal_hp": normal_hp,
          "urai_tanggal_daftar": urai_tanggal_daftar,
          "tahun_lahir": tahun_lahir,
          "kota_kanonik": lambda s: kota_kanonik(s, cfg9)}

# (kode, fungsi, masukan, harapan)
KASUS = [
    # --- nomor HP
    ("U01", "normal_hp", "0812-3456-7890",        "+6281234567890"),
    ("U02", "normal_hp", "+62 812 3456 7890",      "+6281234567890"),
    ("U03", "normal_hp", "6281234567890",          "+6281234567890"),
    ("U04", "normal_hp", "+62 (0)812 3456 7890",   "+6281234567890"),      # tepi: nol dalam kurung
    ("U05", "normal_hp", "abc",                    ValueError),            # tak sah -> galat
    ("U06", "normal_hp", "0812",                   ValueError),            # terlalu pendek -> galat
    ("U07", "normal_hp", None,                     None),                  # kosong tetap kosong
    # --- tanggal daftar
    ("U08", "urai_tanggal_daftar", "2025-03-04 10:15:00", "2025-03-04 10:15:00"),
    ("U09", "urai_tanggal_daftar", "04/03/2025 10:15",    "2025-03-04 10:15:00"),   # hari-bulan-tahun
    ("U10", "urai_tanggal_daftar", "29/02/2024",          "2024-02-29 00:00:00"),   # tepi: tahun kabisat
    ("U11", "urai_tanggal_daftar", "29/02/2025",          ValueError),              # bukan kabisat -> galat
    ("U12", "urai_tanggal_daftar", "31/02/2025",          ValueError),              # mustahil -> galat
    ("U13", "urai_tanggal_daftar", "",                    None),                    # kosong -> NaT
    # --- tahun lahir
    ("U14", "tahun_lahir", "1999-05-17",  1999),
    ("U15", "tahun_lahir", "1900-01-01",  None),                                    # penanda bukan tahun 1900
    ("U16", "tahun_lahir", "31/12/2000",  2000),
    ("U17", "tahun_lahir", "1985-02-29",  ValueError),
    # --- kota
    ("U18", "kota_kanonik", "Kota Medan",           "Medan"),
    ("U19", "kota_kanonik", "KOTA PADANG",          "Padang"),                      # tepi: huruf besar
    ("U20", "kota_kanonik", "Plg",                  "Palembang"),                   # singkatan dari peta_khusus
    ("U21", "kota_kanonik", "B. Lampung",           "Bandar Lampung"),
    ("U22", "kota_kanonik", "  bandar  lampung ",   "Bandar Lampung"),              # tepi: spasi ganda
    ("U23", "kota_kanonik", "Jakarta",              ValueError),                    # di luar kota layanan -> galat
]

uji = pd.DataFrame([jalankan_uji(k, f, FUNGSI[f], m, h) for k, f, m, h in KASUS])
assert len(uji) >= 8 and any(h is ValueError for *_, h in KASUS), "butuh >= 8 uji dan minimal satu uji galat"
uji.to_csv(OUT / "uji_unit_m09.csv", index=False)
print(f"{int(uji.lulus.sum())} lulus dari {len(uji)} uji; disimpan ke {OUT.name}/uji_unit_m09.csv")
print(uji[~uji.lulus].to_string(index=False) if (~uji.lulus).any() else "semua uji lulus")

# Tambahan (tidak disimpan): masukan uji yang SAMA dijalankan pada versi monolitik -> uji mana yang menangkap kesalahannya.
MONO = {"normal_hp": lambda s: "+62" + s.str.replace(r"\D", "", regex=True).str.lstrip("0").str.replace(r"^62", "", regex=True),
        "urai_tanggal_daftar": lambda s: pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce"),
        "tahun_lahir": lambda s: pd.to_datetime(s).dt.year,
        "kota_kanonik": lambda s: s.str.replace("Kota ", "").str.strip().str.title()}
uji_vs_mono = pd.DataFrame([jalankan_uji(k, f, MONO[f], m, h) for k, f, m, h in KASUS]).rename(
    columns={"hasil": "hasil_mono", "lulus": "lulus_mono"})
uji_vs_mono["lulus_fungsi_baru"] = uji.lulus
print("\nUji yang GAGAL pada sel monolitik (menangkap kesalahannya):")
print(uji_vs_mono.loc[~uji_vs_mono.lulus_mono, ["uji", "fungsi", "masukan", "harapan", "hasil_mono"]].to_string(index=False))
```

```python
# TODO 4: bandingkan dengan web_mono kolom demi kolom

# Masukan yang sama dengan sel monolitik: baca mentah sebagai teks, buang baris salinan eksak.
mentah = pd.read_csv(ROOT / "data" / "raw" / "pelanggan_web.csv", dtype=str).drop_duplicates()
assert mentah.index.equals(web_mono.index), "jalankan ulang sel monolitik (sekali) sebelum sel ini"


def aman(fungsi, seri, nama, **kw):
    """Coba mode ketat; bila ada nilai tak sah, laporkan lalu lanjut dengan ketat=False (nilai tak sah -> NA)."""
    try:
        return fungsi(seri, **kw)
    except ValueError as galat:
        print(f"[{nama}] mode ketat gagal: {galat}\n    dilanjutkan dengan ketat=False (nilai tak sah menjadi NA)")
        return fungsi(seri, ketat=False, **kw)


baru = pd.DataFrame({
    "no_hp": aman(normal_hp, mentah.no_hp, "no_hp"),
    "tgl_daftar": aman(urai_tanggal_daftar, mentah.tgl_daftar, "tgl_daftar"),
    "tahun_lahir": aman(tahun_lahir, mentah.tgl_lahir, "tahun_lahir"),
    "kota": aman(kota_kanonik, mentah.kota, "kota", cfg=cfg9),
})
mono = web_mono[["no_hp", "tgl_daftar", "tahun_lahir", "kota"]]


def beda(a: pd.Series, b: pd.Series) -> pd.Series:
    """True pada baris yang berbeda; NA/NaT di kedua sisi dianggap sama."""
    if pd.api.types.is_datetime64_any_dtype(a) and pd.api.types.is_datetime64_any_dtype(b):
        return ~((a == b) | (a.isna() & b.isna()))
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        a, b = a.astype("float64"), b.astype("float64")
        return ~((a == b) | (a.isna() & b.isna()))
    a = a.astype("object").where(a.notna(), "<NA>")
    b = b.astype("object").where(b.notna(), "<NA>")
    return a != b


selisih = {k: beda(mono[k], baru[k]) for k in mono.columns}
ringkasan = pd.DataFrame({"baris_berbeda": {k: int(m.sum()) for k, m in selisih.items()},
                          "persen": {k: round(100 * float(m.mean()), 2) for k, m in selisih.items()}})
ringkasan.index.name = "kolom"
print(f"{len(mentah)} baris dibandingkan\n")
print(ringkasan.to_string())

# Contoh baris berbeda: nilai mentah, hasil monolitik, hasil fungsi baru.
KOLOM_ASAL = {"no_hp": "no_hp", "tgl_daftar": "tgl_daftar", "tahun_lahir": "tgl_lahir", "kota": "kota"}
for k, m in selisih.items():
    if m.any():
        contoh = pd.DataFrame({"mentah": mentah[KOLOM_ASAL[k]], "monolitik": mono[k], "fungsi_baru": baru[k]})[m]
        print(f"\n--- {k}: contoh {min(8, len(contoh))} dari {len(contoh)} baris berbeda")
        print(contoh.head(8).to_string())

# Bukti "siapa yang benar" (hitung pada baris yang berbeda):
POLA = re.compile(POLA_E164)
bukti = {
    "no_hp: nilai monolitik BUKAN E.164 sah": int(sum(not POLA.fullmatch(str(v)) for v in mono.no_hp[selisih["no_hp"]])),
    "no_hp: nilai fungsi baru E.164 sah": int(baru.no_hp[selisih["no_hp"]].astype("string").str.fullmatch(POLA_E164).fillna(False).sum()),
    "tgl_daftar: monolitik NaT, fungsi baru terbaca": int((mono.tgl_daftar.isna() & baru.tgl_daftar.notna()).sum()),
    "tgl_daftar: fungsi baru NaT, monolitik terbaca": int((baru.tgl_daftar.isna() & mono.tgl_daftar.notna()).sum()),
    "tgl_daftar: keduanya terbaca tapi beda (hari/bulan tertukar?)": int((selisih["tgl_daftar"] & mono.tgl_daftar.notna() & baru.tgl_daftar.notna()).sum()),
    "tahun_lahir: monolitik 1900 (penanda dianggap tahun)": int((mono.tahun_lahir == 1900).sum()),
    "kota: nilai monolitik di luar kota layanan": int((~mono.kota[selisih["kota"]].isin(list(cfg9["kota_layanan"])) & mono.kota[selisih["kota"]].notna()).sum()),
}
print("\nBukti siapa yang benar:")
print(pd.Series(bukti).to_string())

# Uji mana yang menangkap kesalahan monolitik tiap kolom (dari tabel uji_vs_mono di TODO 3):
FUNGSI_KOLOM = {"no_hp": "normal_hp", "tgl_daftar": "urai_tanggal_daftar", "tahun_lahir": "tahun_lahir", "kota": "kota_kanonik"}
penangkap = {k: uji_vs_mono.loc[(uji_vs_mono.fungsi == f) & ~uji_vs_mono.lulus_mono, "uji"].tolist() for k, f in FUNGSI_KOLOM.items()}
print("\nUji yang gagal pada monolitik, per kolom:")
print(pd.Series(penangkap).to_string())
```

```python
n_dd_mon = int(mentah.tgl_daftar.str.fullmatch(r"\d{2}-[A-Za-z]{3}-\d{4}").fillna(False).sum())
n_tukar = int((selisih["tgl_daftar"] & mono.tgl_daftar.notna() & baru.tgl_daftar.notna()).sum())
n_nat_baru = int((selisih["tgl_daftar"] & baru.tgl_daftar.isna() & mono.tgl_daftar.notna()).sum())
n_1900 = int((mono.tahun_lahir == 1900).sum())
n_kota_luar = int((~mono.kota.isin(list(cfg9["kota_layanan"])) & mono.kota.notna()).sum())
n_hp = int(selisih["no_hp"].sum())

log_9_1 = [
    {"id": "K-09-011", "modul": 9, "sumber_kolom": "pelanggan_web.tgl_daftar",
     "temuan": "tgl_daftar memuat tiga penulisan: ISO, dd/mm/yyyy, dan dd-Mon-yyyy (mis. 10-Nov-2024)",
     "bukti": f"{n_dd_mon} dari {len(mentah)} baris berformat dd-Mon-yyyy; mode ketat urai_tanggal_daftar gagal sebelum format ini didaftarkan",
     "tindakan": "FORMAT_TGL_DAFTAR memuat tujuh format eksplisit ditambah %d-%b-%Y; nilai yang tidak cocok format mana pun menghentikan fungsi dengan ValueError",
     "alasan": "format ditulis eksplisit agar penulisan baru tidak lolos diam-diam; tebakan otomatis tidak dipakai",
     "baris_terdampak": n_dd_mon, "id_anomali": "-"},
    {"id": "K-09-012", "modul": 9, "sumber_kolom": "pelanggan_web.tgl_daftar",
     "temuan": "sel monolitik menukar hari dan bulan pada tanggal ISO karena dayfirst=True dengan format=mixed",
     "bukti": f"{n_tukar} baris terbaca beda antara sel monolitik dan fungsi baru (uji U08); fungsi baru gagal membaca {n_nat_baru} baris yang terbaca monolitik",
     "tindakan": "urai_tanggal_daftar mencoba format satu per satu, hari-bulan-tahun hanya untuk penulisan dengan garis miring atau strip",
     "alasan": "dayfirst=False akan merusak tanggal dd/mm/yyyy; format eksplisit per pola menghilangkan ambiguitas",
     "baris_terdampak": n_tukar, "id_anomali": "-"},
    {"id": "K-09-013", "modul": 9, "sumber_kolom": "pelanggan_web.tgl_lahir",
     "temuan": "tanggal lahir 1900-01-01 adalah penanda tidak diketahui, bukan tahun lahir",
     "bukti": f"{n_1900} baris bertahun lahir 1900 pada sel monolitik (uji U15)",
     "tindakan": "tahun_lahir mengembalikan NA untuk penanda 1900-01-01 (config.penanda.tanggal_lahir)",
     "alasan": "tahun 1900 palsu akan mengacaukan usia dan segmentasi; NA jujur menyatakan tidak diketahui",
     "baris_terdampak": n_1900, "id_anomali": "-"},
    {"id": "K-09-014", "modul": 9, "sumber_kolom": "pelanggan_web.kota",
     "temuan": "penulisan kota tidak seragam dan sel monolitik tidak memetakan ke kota layanan",
     "bukti": f"{n_kota_luar} baris bernilai monolitik di luar daftar kota_layanan (mis. huruf besar, singkatan); uji U19-U23",
     "tindakan": "kota_kanonik memetakan lewat kunci_wilayah dan peta_khusus.kota; kota di luar daftar memunculkan ValueError",
     "alasan": "str.title() tidak mengenal singkatan dan tidak memeriksa kota layanan",
     "baris_terdampak": n_kota_luar, "id_anomali": "-"},
    {"id": "K-09-015", "modul": 9, "sumber_kolom": "pelanggan_web.no_hp",
     "temuan": "normalisasi nomor HP monolitik tidak memvalidasi hasil dan salah pada bentuk +62 (0)812",
     "bukti": f"{n_hp} baris berbeda pada data asli; kasus tepi ditangkap uji U04-U06 pada masukan buatan tangan",
     "tindakan": "normal_hp memvalidasi pola E.164 +628 dengan 7 sampai 11 digit; nomor tidak sah memunculkan ValueError",
     "alasan": "pada data ini sel monolitik kebetulan benar, tetapi tanpa validasi data baru dapat lolos salah",
     "baris_terdampak": n_hp, "id_anomali": "-"},
]

ada = set(pd.read_csv(LOG, dtype=str).id) if LOG.exists() else set()
kurang = [b for b in log_9_1 if b["id"] not in ada]
if kurang:
    catat_keputusan(kurang)
print(f"{len(kurang)} keputusan ditambahkan, {len(log_9_1) - len(kurang)} sudah ada")
log_akhir = pd.read_csv(LOG, dtype=str)
print(log_akhir[log_akhir.id.isin([b["id"] for b in log_9_1])][["id", "sumber_kolom", "baris_terdampak"]].to_string(index=False))
```

**Jawaban Latihan 9.1** — tulis di `latihan-refactor.md`: daftar masalah sel monolitik, fungsi murni
Anda beserta tanggung jawabnya, tabel uji unit (yang lulus dan yang gagal pada sel monolitik), dan
banyak baris yang berbeda per kolom beserta siapa yang benar.

## Latihan 9.2 — Penjadwalan dan pemantauan

**Dinilai.** Jawabannya ditulis pada **`dw-module-09/latihan-penjadwalan.md`** dan diunggah ke tugas
*Latihan Mandiri di Lab — Modul 09*. Yang diminta adalah **rancangan**, bukan kode orkestrator.

1. Dari `fakta_penjualan`, hitung banyak pesanan per jam (WIB) dan per hari dalam minggu, lalu simpan
   `keluaran/beban_per_jam_m09.csv` (kolom `jam`, `pesanan`, `porsi`). Jam berapa pipeline *batch*
   harian sebaiknya dijalankan, dan data sampai pukul berapa yang ia olah?
2. Dari `run_m09.json`, berapa lama satu run, dan berapa kali lipat data yang masih dapat diolah
   dalam jendela 15 menit bila waktunya tumbuh sebanding dengan banyak baris? Apa anggapan di balik hitungan itu?
3. Rancang penjadwalannya: **cron** atau **orkestrator**? Tuliskan baris cron-nya, lalu sebutkan
   sekurang-kurangnya tiga hal yang tidak diberikan cron dan diperlukan pipeline ini (lihat DAG A.4:
   percobaan ulang, ketergantungan, *backfill*, peringatan).
4. Rancang pemantauannya: sekurang-kurangnya lima ukuran yang diperiksa sesudah setiap run, masing-masing
   dengan sumbernya (`run_m09.json`, `mutu_m09.csv`, `sidik_m09.csv`), ambang peringatannya, dan siapa
   yang diberi tahu. Ukuran mana yang menandakan *data* bermasalah, dan mana yang menandakan *pipeline* bermasalah?

```python
# TODO 1: pesanan per jam (WIB) dan per hari dalam minggu -> OUT / "beban_per_jam_m09.csv"

fakta_b = pd.read_parquet(OUT / "mart" / "fakta_penjualan.parquet", columns=["id_pesanan", "waktu_pesanan"])
pesanan_b = fakta_b.drop_duplicates("id_pesanan")                    # fakta berbutir baris; beban dihitung per PESANAN
tanpa_waktu = int(pesanan_b.waktu_pesanan.isna().sum())
sah = pesanan_b.dropna(subset=["waktu_pesanan"]).copy()              # waktu_pesanan sudah WIB (naif)
sah["jam"] = sah.waktu_pesanan.dt.hour
sah["hari"] = sah.waktu_pesanan.dt.dayofweek

per_jam = (sah.groupby("jam").id_pesanan.nunique().reindex(range(24), fill_value=0)
              .rename("pesanan").rename_axis("jam").reset_index())
per_jam["porsi"] = per_jam.pesanan / per_jam.pesanan.sum()
per_jam.to_csv(OUT / "beban_per_jam_m09.csv", index=False)

per_hari = sah.groupby("hari").id_pesanan.nunique().reindex(range(7), fill_value=0).rename("pesanan")
per_hari.index = integrasi.NAMA_HARI
per_hari = per_hari.to_frame().assign(porsi=lambda d: d.pesanan / d.pesanan.sum())

print(f"{len(sah)} pesanan berwaktu sah; {tanpa_waktu} pesanan tanpa waktu dikeluarkan dari hitungan jam")
print("\nPer hari dalam minggu:\n", per_hari.round(4).to_string())
print("\n3 jam tersibuk:", per_jam.nlargest(3, "pesanan")[["jam", "pesanan", "porsi"]].round(4).to_dict("records"))
print("3 jam tersepi :", per_jam.nsmallest(3, "pesanan")[["jam", "pesanan", "porsi"]].round(4).to_dict("records"))

# Jendela tiga jam berurutan (melingkar lewat tengah malam) dengan pesanan paling sedikit.
p = per_jam.set_index("jam").pesanan
tiga_jam = pd.Series({j: sum(p[(j + i) % 24] for i in range(3)) for j in range(24)})
jam_mulai = int(tiga_jam.idxmin())
jam_batch = int(p.idxmin())                                          # jam tersepi tunggal: waktu mulai yang diusulkan
belum_terolah = float(p.loc[jam_batch:].sum() / p.sum())
print(f"Data yang diolah: semua pesanan sampai pukul {jam_batch:02d}:00 WIB hari itu; pesanan pukul {jam_batch:02d}:00-23:59 "
      f"({100 * belum_terolah:.1f}% pesanan sehari) baru masuk pada run berikutnya.")
print(f"Usulan: jalankan batch harian pukul {jam_batch:02d}:00 WIB.")
print(f"Data yang diolah: semua pesanan sampai 23:59:59 hari sebelumnya; pesanan pukul 00:00-{jam_batch:02d}:00 hari ini "
      f"(rata-rata {100 * belum_terolah:.1f}% pesanan sehari) baru masuk pada run berikutnya.")
```

```python
# TODO 2: durasi satu run dari run_m09.json dan ruang tumbuhnya dalam jendela 15 menit

run_j = json.loads((OUT / "run_m09.json").read_text(encoding="utf-8"))
langkah_j = pd.DataFrame(run_j["langkah"])
detik_total = float(langkah_j.detik.sum())                           # jumlah lama tiap langkah
detik_dinding = (pd.Timestamp(run_j["selesai_utc"]) - pd.Timestamp(run_j["mulai_utc"])).total_seconds()  # resolusi 1 detik

riwayat_j = pd.read_csv(OUT / "riwayat_run_m09.csv")
dinding_riwayat = (pd.to_datetime(riwayat_j.selesai_utc, utc=True) - pd.to_datetime(riwayat_j.mulai_utc, utc=True)).dt.total_seconds()
print(f"Satu run: {detik_total:.2f} detik (jumlah langkah), {detik_dinding:.0f} detik (jam dinding mulai-selesai); "
      f"median {len(riwayat_j)} run di riwayat: {dinding_riwayat.median():.0f} detik")
print("Langkah terlama:", langkah_j.loc[langkah_j.detik.idxmax(), "langkah"],
      f"({100 * langkah_j.detik.max() / detik_total:.0f}% waktu)")

JENDELA = 15 * 60                                                    # detik
mentah_j = run_j["baris"]["mentah"]
n_baris = (mentah_j.get("transaksi", sum(mentah_j.values())) if isinstance(mentah_j, dict) else mentah_j)

hasil_tumbuh = []
for eksponen, anggapan in [(1.0, "waktu sebanding dengan baris (anggapan soal)"),
                           (1.2, "sedikit lebih lambat dari linear (join, groupby)"),
                           (1.5, "jauh lebih lambat dari linear (mis. pencocokan pasangan)")]:
    faktor = (JENDELA / detik_total) ** (1 / eksponen)
    hasil_tumbuh.append({"model": f"t ~ n^{eksponen}", "kali_data": round(faktor, 1),
                         "baris_transaksi_maks": int(faktor * n_baris), "anggapan": anggapan})
tumbuh = pd.DataFrame(hasil_tumbuh)
print(f"\nJendela 15 menit = {JENDELA} detik; data sekarang {n_baris} baris transaksi")
print(tumbuh.to_string(index=False))

mb_fakta = float(pd.read_parquet(OUT / "mart" / "fakta_penjualan.parquet").memory_usage(deep=True).sum() / 1e6)
print(f"\nMemori fakta {mb_fakta:.2f} MB sekarang -> sekitar {mb_fakta * tumbuh.kali_data.iloc[0] / 1e3:.1f} GB pada batas linear "
      "(belum menghitung salinan perantara pandas).")

# ANGGAPAN di balik hitungan linear (tulis di latihan-penjadwalan.md):
#  1. Waktu run = a + b*n: bagian tetap (a: membuka berkas, membuat folder, menulis SQLite) diabaikan, padahal pada
#     data kecil bagian tetap menyumbang banyak; hitungan linear murni karenanya cenderung terlalu optimistis atau pesimistis
#     tergantung porsi a.
#  2. Semua langkah ikut tumbuh sebanding; langkah yang kompleksitasnya lebih tinggi dari linear (resolusi entitas
#     antar pasangan, groupby besar) akan mendominasi lebih dulu.
#  3. Memori cukup: data 200x lebih besar harus muat di RAM; kalau tidak, waktu melonjak (paging), bukan sebanding.
#  4. Mesin, versi pustaka, dan sifat data (proporsi duplikat, karantina) tetap sama; run tunggal diukur sekali sehingga
#     ada derau pengukuran (gunakan median riwayat).
#  5. Tidak ada beban lain yang bersaing di mesin yang sama pada jam jalan.
```

```python
# TODO 3-4: rancangan penjadwalan dan pemantauan (tulis di latihan-penjadwalan.md)
# (sel ini menyusun tabel rancangan dan memeriksa run terakhir terhadap ambang; salin hasil cetak ke latihan-penjadwalan.md)


CRON = (f"CRON_TZ=Asia/Jakarta\n"
        f"0 {jam_batch} * * * cd /opt/lapak/dw-module-09 && python -m pipeline_lapak --config config.yaml "
        f">> keluaran/cron.log 2>&1")
print("Baris cron (jam dari TODO 1):\n" + CRON + "\n")

kekurangan_cron = pd.DataFrame([
    {"kebutuhan": "Percobaan ulang otomatis",
     "mengapa diperlukan": "sumber kadang terlambat atau berkas terkunci; kode keluar 1/2 harus diulang beberapa kali dengan jeda sebelum membangunkan manusia",
     "cron": "tidak ada: gagal sekali, selesai"},
    {"kebutuhan": "Ketergantungan antar langkah/tugas (DAG A.4)",
     "mengapa diperlukan": "muat hanya boleh jalan bila validasi_keluar lulus; langkah pelanggan butuh produk dan transaksi; tugas hilir (laporan) menunggu mart",
     "cron": "tidak ada: hanya waktu, bukan 'setelah X berhasil'"},
    {"kebutuhan": "Backfill",
     "mengapa diperlukan": "bila run beberapa hari terlewat atau aturan berubah, hari-hari itu harus diolah ulang (pipeline idempoten, jadi aman)",
     "cron": "tidak ada: hari yang terlewat tidak diketahui"},
    {"kebutuhan": "Peringatan dan riwayat",
     "mengapa diperlukan": "status run, lama, dan pelanggaran mutu harus terlihat dan memberi tahu orang yang tepat",
     "cron": "hanya log teks dan email bawaan sistem"},
    {"kebutuhan": "Cegah run tumpang tindih",
     "mengapa diperlukan": "run yang molor melewati jadwal berikutnya menimpa mart yang sedang ditulis",
     "cron": "tidak ada (perlu kunci buatan sendiri)"},
])
print(kekurangan_cron.to_string(index=False), "\n")

# ------------------------------------------------------------------ TODO 4: pemantauan
# Nilai dasar (baseline) berasal dari run terbimbing di notebook ini; ganti dengan nilai riwayat Anda sendiri.
BASE_RASIO_KARANTINA = 288 / 24288          # Pembahasan B: 288 baris karantina dari 24.288 baris mentah
BASE_ATURAN_DITANDAI = 14                   # Pembahasan B: 14 aturan ditandai
AMBANG_DURASI = 0.5 * JENDELA               # 450 detik: separuh jendela 15 menit


def konteks(keluaran: Path) -> dict:
    return {"run": json.loads((keluaran / "run_m09.json").read_text(encoding="utf-8")),
            "mutu": pd.read_csv(keluaran / "mutu_m09.csv"),
            "sidik": pd.read_csv(keluaran / "sidik_m09.csv"),
            "riwayat": pd.read_csv(keluaran / "riwayat_run_m09.csv")}


def _baris(c: dict, lapisan: str, tabel: str = "transaksi") -> int:
    isi = c["run"].get("baris", {}).get(lapisan, {})
    return int(next((v for k, v in isi.items() if k.startswith(tabel)), 0) if isinstance(isi, dict) else isi)


PEMANTAUAN = [
    dict(ukuran="Status run", sumber="run_m09.json: status", jenis="pipeline",
         ambang="status bukan 'berhasil' (atau kode keluar != 0)", penerima="Engineer data on-call (segera)",
         nilai=lambda c: c["run"]["status"], buruk=lambda v: v != "berhasil"),
    dict(ukuran="Durasi total (detik)", sumber="run_m09.json: jumlah langkah[].detik", jenis="pipeline",
         ambang=f"> {AMBANG_DURASI:.0f} detik (separuh jendela 15 menit) atau > 3x median riwayat", penerima="Engineer data",
         nilai=lambda c: round(sum(x["detik"] for x in c["run"]["langkah"]), 2), buruk=lambda v: v > AMBANG_DURASI),
    dict(ukuran="Rekonsiliasi baris transaksi (mentah - antara - karantina)", sumber="run_m09.json: baris", jenis="pipeline",
         ambang="selisih != 0 (ada baris hilang diam-diam)", penerima="Engineer data (segera)",
         nilai=lambda c: _baris(c, "mentah") - _baris(c, "antara") - _baris(c, "karantina"), buruk=lambda v: v != 0),
    dict(ukuran="Rasio karantina transaksi", sumber="run_m09.json: baris (karantina / mentah)", jenis="data",
         ambang=f"> {100 * 2.5 * BASE_RASIO_KARANTINA:.1f}% (2,5x baseline {100 * BASE_RASIO_KARANTINA:.2f}%)",
         penerima="Pemilik sistem sumber (tim aplikasi/web) + analis data",
         nilai=lambda c: round(_baris(c, "karantina") / max(_baris(c, "mentah"), 1), 4),
         buruk=lambda v: v > 2.5 * BASE_RASIO_KARANTINA),
    dict(ukuran="Aturan mutu ditandai", sumber="mutu_m09.csv: status == 'ditandai'", jenis="data",
         ambang=f"> {BASE_ATURAN_DITANDAI} aturan (baseline) atau ada aturan baru yang gagal", penerima="Analis data",
         nilai=lambda c: int((c["mutu"].status == "ditandai").sum()), buruk=lambda v: v > BASE_ATURAN_DITANDAI),
    dict(ukuran="Masukan tidak berubah dari run sebelumnya", sumber="run_m09.json: sidik_masukan vs riwayat_run_m09.csv", jenis="data",
         ambang="sidik_masukan sama dengan run sebelumnya pada hari kerja (sumber tidak memperbarui berkas)",
         penerima="Pemilik sistem sumber",
         nilai=lambda c: bool(len(c["riwayat"]) > 1 and c["riwayat"].sidik_masukan.iloc[-1] == c["riwayat"].sidik_masukan.iloc[-2]),
         buruk=lambda v: v is True),
    dict(ukuran="Idempotensi: masukan sama, keluaran beda", sumber="riwayat_run_m09.csv: sidik_masukan -> sidik_keluaran", jenis="pipeline",
         ambang="> 0 pasangan sidik_masukan dengan lebih dari satu sidik_keluaran (kode tidak deterministik)", penerima="Engineer data (segera)",
         nilai=lambda c: int((c["riwayat"][c["riwayat"].status == "berhasil"].groupby("sidik_masukan").sidik_keluaran.nunique() > 1).sum()),
         buruk=lambda v: v > 0),
    dict(ukuran="Tabel keluaran kosong", sumber="sidik_m09.csv: kolom baris (bila ada)", jenis="pipeline",
         ambang="tabel mart dengan 0 baris", penerima="Engineer data",
         nilai=lambda c: int((c["sidik"]["baris"] == 0).sum()) if "baris" in c["sidik"].columns else 0, buruk=lambda v: v > 0),
]

tabel_pemantauan = pd.DataFrame([{k: s[k] for k in ("ukuran", "sumber", "ambang", "penerima", "jenis")} for s in PEMANTAUAN])
tabel_pemantauan["menandakan"] = tabel_pemantauan.pop("jenis").map({"data": "DATA bermasalah", "pipeline": "PIPELINE bermasalah"})
print(tabel_pemantauan.to_string(index=False), "\n")

# Periksa run terakhir terhadap ambang.
c = konteks(OUT)
periksa = []
for s in PEMANTAUAN:
    try:
        v = s["nilai"](c)
        periksa.append({"ukuran": s["ukuran"], "nilai": v, "status": "PERINGATAN" if s["buruk"](v) else "ok"})
    except Exception as galat:                                       # ukuran yang tak terhitung adalah temuan juga
        periksa.append({"ukuran": s["ukuran"], "nilai": f"tak terhitung ({type(galat).__name__})", "status": "PERIKSA"})
print(pd.DataFrame(periksa).to_string(index=False))
```

```python
run_j = json.loads((OUT / "run_m09.json").read_text(encoding="utf-8"))
print(json.dumps(run_j["baris"], indent=1, ensure_ascii=False))
for nama in ["mutu_m09.csv", "sidik_m09.csv", "riwayat_run_m09.csv"]:
    d = pd.read_csv(OUT / nama)
    print(nama, d.shape, d.columns.tolist())
print(pd.read_csv(OUT / "mutu_m09.csv").tahap.unique())
print(OUT)
```

```python
n_data = sum(s["jenis"] == "data" for s in PEMANTAUAN)
n_pipe = len(PEMANTAUAN) - n_data
kali_linear, kali_berat = float(tumbuh.kali_data.iloc[0]), float(tumbuh.kali_data.iloc[-1])
belum = int(p.loc[jam_batch:].sum())

log_9_2 = [
    {"id": "K-09-016", "modul": 9, "sumber_kolom": "fakta_penjualan.waktu_pesanan;keluaran/beban_per_jam_m09.csv",
     "temuan": "beban pesanan hampir merata sepanjang hari, sehingga jam batch dipilih dari jam tersepi dan dekat akhir hari",
     "bukti": f"pesanan per jam {int(p.min())} sampai {int(p.max())}; jam {jam_batch:02d}:00 tersepi ({100 * p[jam_batch] / p.sum():.1f}%); jendela 3 jam tersepi {jam_mulai:02d}:00-{(jam_mulai + 3) % 24:02d}:00 ({100 * tiga_jam.min() / p.sum():.1f}%)",
     "tindakan": f"batch harian dijadwalkan pukul {jam_batch:02d}:00 WIB dan mengolah semua pesanan sampai jam itu",
     "alasan": f"hanya {100 * belum_terolah:.1f}% pesanan sehari (jam {jam_batch:02d}) menunggu run berikutnya; mart dibangun ulang utuh sehingga kekurangan itu hilang pada run berikutnya",
     "baris_terdampak": belum, "id_anomali": "-"},
    {"id": "K-09-017", "modul": 9, "sumber_kolom": "pipeline_lapak.alur;config.yaml",
     "temuan": "cron hanya memicu perintah pada jam tertentu dan tidak menjawab kebutuhan pipeline",
     "bukti": f"{len(kekurangan_cron)} kebutuhan tidak dijawab cron: " + "; ".join(kekurangan_cron.kebutuhan.str.lower()),
     "tindakan": "orkestrator memanggil python -m pipeline_lapak --config config.yaml; kode keluar 0 berhasil, 2 pelanggaran mutu, lainnya galat",
     "alasan": "DAG A.4 sudah memuat ketergantungan antar langkah; untuk satu pekerjaan beberapa detik cron dengan skrip pembungkus masih mungkin, tetapi percobaan ulang, backfill, dan peringatan harus dibangun sendiri",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-09-018", "modul": 9, "sumber_kolom": "run_m09.json;riwayat_run_m09.csv",
     "temuan": "satu run jauh lebih singkat daripada jendela 15 menit",
     "bukti": f"run {detik_total:.2f} detik; jendela {JENDELA} detik muat {kali_linear:.0f}x data bila linear (sekitar {int(tumbuh.baris_transaksi_maks.iloc[0])} baris transaksi) dan {kali_berat:.0f}x bila t ~ n^1.5; memori fakta {mb_fakta:.2f} MB",
     "tindakan": f"ambang peringatan durasi {AMBANG_DURASI:.0f} detik (separuh jendela)",
     "alasan": "hitungan linear mengabaikan bagian tetap, langkah yang lebih lambat dari linear, dan batas memori; separuh jendela menyisakan ruang sebelum run berikutnya",
     "baris_terdampak": n_baris, "id_anomali": "-"},
    {"id": "K-09-019", "modul": 9, "sumber_kolom": "run_m09.json;mutu_m09.csv;sidik_m09.csv;riwayat_run_m09.csv",
     "temuan": "pemantauan harus membedakan data bermasalah dari pipeline bermasalah",
     "bukti": f"{len(PEMANTAUAN)} ukuran diperiksa setelah setiap run: {n_data} menandakan data, {n_pipe} menandakan pipeline",
     "tindakan": "ukuran data diteruskan ke pemilik sistem sumber atau analis data; ukuran pipeline ke engineer data",
     "alasan": "sumber masalah menentukan siapa yang dapat memperbaikinya; pelanggaran struktur adalah data, sedangkan rekonsiliasi, idempotensi, dan durasi adalah kode",
     "baris_terdampak": 0, "id_anomali": "-"},
]

ada = set(pd.read_csv(LOG, dtype=str).id) if LOG.exists() else set()
kurang = [b for b in log_9_2 if b["id"] not in ada]
if kurang:
    catat_keputusan(kurang)
print(f"{len(kurang)} keputusan ditambahkan, {len(log_9_2) - len(kurang)} sudah ada")
log_akhir = pd.read_csv(LOG, dtype=str)
print(log_akhir[log_akhir.id.isin([b["id"] for b in log_9_2])][["id", "sumber_kolom", "baris_terdampak"]].to_string(index=False))
```

**Jawaban Latihan 9.2** — tulis di `latihan-penjadwalan.md`: jam jalan yang Anda pilih beserta
angkanya, ruang tumbuh pipeline, pilihan cron atau orkestrator beserta alasannya, dan tabel pemantauan
(ukuran, sumber, ambang, penerima).

```python
for nama in ["pelanggan_web", "pelanggan_app"]:
    d = pd.read_csv(ROOT / "data" / "raw" / f"{nama}.csv", dtype=str, keep_default_na=False)
    pribadi = [k for k in d.columns if any(s in k.lower() for s in ("nama", "name", "email", "phone", "hp"))]
    mask = {k: d[k].str.replace(r"[A-Za-z]", "x", regex=True).str.replace(r"\d", "9", regex=True) for k in pribadi}
    print(nama, d.shape)
    print(d.head(4).assign(**mask).to_string())
    print("kosong:", {k: int((d[k] == "").sum()) for k in d.columns if (d[k] == "").any()})
    print("unik  :", {k: int(d[k].nunique()) for k in d.columns})
    print(d.drop(columns=pribadi).apply(lambda s: s.value_counts().head(6).to_dict() if s.nunique() < 40 else "...").to_string())
acuan = ROOT / "data" / "acuan"
print(sorted(p.name for p in acuan.iterdir()))
for nama in ["pelanggan_m04", "ringkasan_bulanan_m06"]:
    p = acuan / f"{nama}.parquet"
    if p.exists():
        a = pd.read_parquet(p)
        print(nama, a.shape, a.dtypes.astype(str).to_dict())
```

## Tugas Individu

**Dinilai.** Dikumpulkan sebagai `dw-module-09.zip` beserta empat jawaban pertanyaan analisis pada formulir.
Pekerjaan utamanya ada di **paket**, bukan di notebook: lengkapi fungsi bertanda `TODO (Tugas Individu)`
di `pipeline_lapak/`, aktifkan langkahnya di `config.yaml`, lalu pakai sel di bawah untuk menjalankan
dan membuktikan hasilnya. Rincian setiap butir ada pada naskah, bagian Tugas Individu.

1. **Pelanggan.** `deduplikasi.satukan_pelanggan`, langkah `pelanggan` pada `alur.py`, dan
   `integrasi.dim_pelanggan`; aktifkan `pelanggan`.
2. **Ringkasan bulanan** dari *mart*: `integrasi.ringkasan_bulanan`; aktifkan `ringkasan`.
3. **Aturan mutu** untuk tabel baru: `alur.aturan_masuk_pelanggan` dan aturan di langkah `pelanggan`.
4. **Uji regresi penuh**: tambahkan `akun` dan `ringkasan_bulanan` pada `regresi` di `config.yaml`.
5. **Idempotensi dan ketahanan** pipeline lengkap: `keluaran/ketahanan_m09.csv`.
6. **Diagram alur** `keluaran/04_alur_pipeline.png`, log keputusan, dan `laporan.md`.

```python
# TODO Tugas 1-4: sesudah fungsi Tugas di paket Anda tulis dan langkah `pelanggan` serta `ringkasan` aktif di
#                 config.yaml, jalankan pipeline lengkap, lalu baca hasilnya:
# muat_ulang(); cfg = konfigurasi.muat(CONFIG)
# assert pipeline().returncode == 0
# akun = pd.read_parquet(OUT / "antara" / "akun_m09.parquet"); d_pelanggan = pd.read_parquet(OUT / "mart" / "dim_pelanggan.parquet")
# Buktikan: rekonsiliasi akun (masuk = keluar + karantina), banyak entitas, tidak ada nama/email/no_hp di mart,
# omzet ringkasan = omzet fakta, dan uji regresi penuh (regresi.regresi(cfg)) tanpa "BELUM DIJELASKAN".

muat_ulang()
cfg = konfigurasi.muat(CONFIG)
assert {"pelanggan", "ringkasan"} <= set(cfg["langkah"]), "aktifkan langkah pelanggan dan ringkasan di config.yaml"
assert pipeline().returncode == 0
akun = pd.read_parquet(OUT / "antara" / "akun_m09.parquet")
d_pelanggan = pd.read_parquet(OUT / "mart" / "dim_pelanggan.parquet")
fakta = pd.read_parquet(OUT / "mart" / "fakta_penjualan.parquet")
ring = pd.read_parquet(OUT / "mart" / "ringkasan_bulanan.parquet")
q_web = pd.read_parquet(OUT / "karantina" / "pelanggan_web.parquet")
run_p = json.loads((OUT / "run_m09.json").read_text(encoding="utf-8"))

n_web, n_app = run_p["baris"]["mentah"]["pelanggan_web"], run_p["baris"]["mentah"]["pelanggan_app"]
rek_akun = pd.DataFrame({"langkah": ["web mentah", "aplikasi mentah", "karantina salinan eksak web", "akun"],
                         "baris": [n_web, n_app, len(q_web), len(akun)]})
assert n_web + n_app == len(akun) + len(q_web)
print(f"akun: {n_web} web + {n_app} aplikasi = {len(akun)} akun + {len(q_web)} karantina")

per_entitas = akun.groupby("id_entitas").size()
assert d_pelanggan.id_entitas.is_unique and set(d_pelanggan.id_entitas) == set(akun.id_entitas)
assert d_pelanggan.n_akun.sum() == len(akun) and (d_pelanggan.set_index("id_entitas").n_akun == per_entitas).all()
print(f"entitas: {len(akun)} akun -> {akun.id_entitas.nunique()} entitas | akun per entitas {per_entitas.value_counts().sort_index().to_dict()} "
      f"| pendaftaran ulang (duplikat) {int(akun.duplikat.sum())} | salinan eksak dibuang {int(akun.salinan_eksak_dibuang.sum())}")

pribadi = {"nama", "email", "no_hp", "nama_asli", "no_hp_asli"}
ada_parquet = {p.stem: sorted(pribadi & set(pd.read_parquet(p).columns)) for p in (OUT / "mart").glob("*.parquet")}
con = sqlite3.connect(OUT / "mart" / "mart_lapak_m09.sqlite")
ada_sqlite = {t: sorted(pribadi & {r[1] for r in con.execute(f"PRAGMA table_info({t})")})
              for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
con.close()
assert not any(ada_parquet.values()) and not any(ada_sqlite.values())
print("data pribadi di mart:", "tidak ada", f"({len(ada_parquet)} berkas Parquet, {len(ada_sqlite)} tabel SQLite diperiksa)")

omzet_fakta = float(fakta.loc[fakta.masuk_omzet, "total_bayar"].sum())
omzet_ring = float(ring.loc[ring.metrik.eq("omzet"), "nilai"].sum())
assert ring.nilai.notna().all() and not ring.duplicated(["bulan", "provinsi", "kategori", "metrik"]).any()
assert abs(omzet_fakta - omzet_ring) <= cfg["ambang"]["toleransi_rupiah"]
print(f"ringkasan: {len(ring)} baris tanpa NaN ({int(ring.nilai.eq(0).sum())} sel bernilai 0) | omzet ringkasan {rp(omzet_ring)} = omzet fakta {rp(omzet_fakta)}")

TMP = Path(tempfile.mkdtemp(prefix="m09-regresi-"))
assert pipeline("--urutan", "imputasi_ongkir,koreksi_nilai,format,total_bayar", "--keluaran", str(TMP / "modul_2_3_4"), diam=True).returncode == 0
reg = pd.concat([uji_regresi(OUT, "konfigurasi"), uji_regresi(TMP / "modul_2_3_4", "modul_2_3_4")], ignore_index=True)
reg.to_csv(OUT / "regresi_m09.csv", index=False)
shutil.rmtree(TMP, ignore_errors=True)
print(pd.crosstab([reg.urutan, reg.tabel], reg.status).to_string())
belum = reg[reg.keterangan.eq("BELUM DIJELASKAN")]
print("BELUM DIJELASKAN:", len(belum))
belum[["urutan", "tabel", "kolom", "beda"]]
```

```python
acuan = pd.read_parquet(ROOT / "data" / "acuan" / "pelanggan_m04.parquet")
a = acuan.set_index("id_pelanggan")
h = akun.set_index("id_pelanggan").reindex(a.index)
print(f"acuan {len(a)} baris | akun {len(akun)} baris | id sama: {set(a.index) == set(akun.id_pelanggan)}")


def selisih(x: pd.Series, y: pd.Series) -> int:
    return int((~(((x == y).fillna(False).astype(bool)) | (x.isna() & y.isna()))).sum())


print("\n== id_entitas")
pasangan = pd.DataFrame({"acuan": a.id_entitas, "hasil": h.id_entitas}).drop_duplicates()
print("contoh acuan:", a.id_entitas.drop_duplicates().head(5).tolist(), "| bentuk:", a.id_entitas.str.replace(r"\d", "9", regex=True).value_counts().head(3).to_dict())
print("entitas acuan:", a.id_entitas.nunique(), "| entitas hasil:", h.id_entitas.nunique(), "| pemetaan satu-ke-satu:", bool(pasangan.acuan.is_unique and pasangan.hasil.is_unique))
nomor_acuan = pd.to_numeric(a.id_entitas.str.extract(r"(\d+)")[0], errors="coerce")
print("sama dengan id terkecil:", 100 - 100 * selisih(a.id_entitas, h.id_entitas) / len(a), "% | nomor_acuan = peringkat id terkecil:",
      round(100 * float((nomor_acuan == h.id_entitas.rank(method="dense")).mean()), 1), "% | nomor_acuan = urutan kemunculan di acuan:",
      round(100 * float((nomor_acuan == pd.Series(pd.factorize(acuan.merge(akun[["id_pelanggan", "id_entitas"]], on="id_pelanggan", suffixes=("_a", ""))["id_entitas"])[0] + 1, index=a.index)).mean()), 1), "%")

print("\n== jenis_kelamin (baris = acuan, kolom = hasil)")
print(pd.crosstab(a.jenis_kelamin.fillna("<NA>"), h.jenis_kelamin.fillna("<NA>")).to_string())

print("\n== nama (jumlah baris berbeda terhadap acuan.nama)")
asli = a.nama_asli
calon = {"hasil akun": h.nama, "nama_asli": asli, "nama_asli strip": asli.str.strip(),
         "nama_asli rapikan": asli.str.split().str.join(" "), "nama_asli title": asli.str.title(),
         "nama_asli rapikan title": asli.str.split().str.join(" ").str.title(),
         "hasil akun title": h.nama.str.title(), "nama_asli casefold": asli.str.casefold(),
         "nama_asli upper": asli.str.upper()}
print(pd.Series({k: selisih(a.nama, v) for k, v in calon.items()}).to_string())
tidak_sama = ~((a.nama == h.nama).fillna(False).astype(bool))
print("contoh (acuan.nama | nama_asli | hasil.nama):")
print(pd.DataFrame({"acuan": a.nama, "asli": asli, "hasil": h.nama})[tidak_sama].head(6).to_string())
for kolom in a.columns.difference(["nama", "jenis_kelamin", "id_entitas"]):
    n = selisih(a[kolom], h[kolom])
    if n:
        print(f"\n{kolom}: {n} baris berbeda")
        print(pd.DataFrame({"acuan": a[kolom], "hasil": h[kolom]})[~((a[kolom] == h[kolom]).fillna(False).astype(bool) | (a[kolom].isna() & h[kolom].isna()))].head(4).to_string())
```

```python
# TODO Tugas 5: idempotensi pipeline lengkap (ulangi C.1) dan uji ketahanan: sekurang-kurangnya tiga gangguan
#               (misalnya penulisan metode bayar baru, kode produk ganda di katalog, satu berkas sumber hilang) pada
#               SALINAN data di folder sementara. Untuk setiap gangguan catat kode keluar, pesan, dan apakah isi
#               keluaran/mart/ berubah -> OUT / "ketahanan_m09.csv" (gangguan, kode_keluar, pesan, mart_berubah).

def potret() -> pd.DataFrame:
    s = pd.read_csv(OUT / "sidik_m09.csv")
    s["sidik_berkas"] = [ekstrak.sidik_berkas(OUT / l_ / f"{t_}.parquet") for l_, t_ in zip(s.lapisan, s.tabel)]
    return s


assert pipeline(diam=True).returncode == 0
jalan_1 = potret()
time.sleep(1.1)
assert pipeline(diam=True).returncode == 0
jalan_2 = potret()
idem = jalan_1.merge(jalan_2, on=["lapisan", "tabel", "baris", "kolom", "kunci"], how="outer", suffixes=("_1", "_2"))
idem = idem.rename(columns={"sidik_isi_1": "sidik_jalan_1", "sidik_isi_2": "sidik_jalan_2"})
idem["sama"] = idem.sidik_jalan_1.eq(idem.sidik_jalan_2)
idem["berkas_sama"] = idem.sidik_berkas_1.eq(idem.sidik_berkas_2)
idem.drop(columns=["sidik_berkas_1", "sidik_berkas_2"]).to_csv(OUT / "idempotensi_m09.csv", index=False)
print("semua sidik isi sama:", bool(idem.sama.all()), "| tabel:", len(idem))


def potret_mart(keluaran: Path) -> dict:
    return {p.stem: sidik.sidik_tabel(pd.read_parquet(p), alur.KUNCI[p.stem]) for p in sorted((keluaran / "mart").glob("*.parquet"))}


def ubah_csv(raw: Path, nama: str, fungsi) -> None:
    fungsi(pd.read_csv(raw / nama, dtype=str, keep_default_na=False)).to_csv(raw / nama, index=False)


GANGGUAN = {
    "metode bayar baru (QRIS) pada transaksi":
        lambda raw: ubah_csv(raw, "transaksi.csv", lambda d: d.assign(metode_bayar=d.metode_bayar.mask(d.index == 0, "QRIS"))),
    "kode produk ganda di katalog":
        lambda raw: ubah_csv(raw, "produk.csv", lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True)),
    "berkas sumber hilang (pelanggan_app.csv)":
        lambda raw: (raw / "pelanggan_app.csv").unlink(),
    "id pelanggan web ganda dengan isi berbeda":
        lambda raw: ubah_csv(raw, "pelanggan_web.csv", lambda d: pd.concat([d, d.iloc[[0]].assign(nama="Nama Berbeda")], ignore_index=True)),
    "tanggal daftar web mustahil (31/02/2025)":
        lambda raw: ubah_csv(raw, "pelanggan_web.csv", lambda d: d.assign(tgl_daftar=d.tgl_daftar.mask(d.index == 0, "31/02/2025"))),
    "nomor HP aplikasi tidak sah":
        lambda raw: ubah_csv(raw, "pelanggan_app.csv", lambda d: d.assign(phone=d.phone.mask(d.index == 0, "12345"))),
}


def jalankan_di(akar: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pipeline_lapak", "--config", str(akar / "dw-module-09" / "config.yaml")],
                          cwd=MODUL, capture_output=True, text=True)


def pesan_ringkas(r: subprocess.CompletedProcess) -> str:
    baris = (r.stderr if r.returncode else r.stdout).strip().splitlines()
    return next((x for x in baris if x.startswith("GAGAL")), baris[-1] if baris else "")[:200]


ruang = Path(tempfile.mkdtemp(prefix="m09-ketahanan-"))
dasar = ruang / "dasar"
(dasar / "data" / "raw").mkdir(parents=True)
(dasar / "dw-module-09").mkdir()
for berkas in (ROOT / "data" / "raw").glob("*.csv"):
    shutil.copyfile(berkas, dasar / "data" / "raw" / berkas.name)
toko = ROOT / "data" / "acuan" / "toko_m07.parquet"
if toko.exists():
    (dasar / "data" / "acuan").mkdir(parents=True)
    shutil.copyfile(toko, dasar / "data" / "acuan" / toko.name)
shutil.copyfile(CONFIG, dasar / "dw-module-09" / "config.yaml")
r_dasar = jalankan_di(dasar)
assert r_dasar.returncode == 0
kode_dasar = r_dasar.returncode
sidik_dasar = potret_mart(dasar / "dw-module-09" / "keluaran")

hasil_gangguan = []
for nama, ganggu in GANGGUAN.items():
    akar = ruang / "percobaan"
    shutil.rmtree(akar, ignore_errors=True)
    shutil.copytree(dasar, akar)
    ganggu(akar / "data" / "raw")
    r = jalankan_di(akar)
    hasil_gangguan.append({"gangguan": nama, "kode_keluar": r.returncode, "pesan": pesan_ringkas(r),
                           "mart_berubah": potret_mart(akar / "dw-module-09" / "keluaran") != sidik_dasar})
shutil.rmtree(ruang, ignore_errors=True)
ket = pd.DataFrame(hasil_gangguan)
ket.to_csv(OUT / "ketahanan_m09.csv", index=False)
ket
```

```python
ruang = Path(tempfile.mkdtemp(prefix="m09-kolom-baru-"))
dasar = ruang / "dasar"
(dasar / "data" / "raw").mkdir(parents=True)
(dasar / "dw-module-09").mkdir()
for berkas in (ROOT / "data" / "raw").glob("*.csv"):
    shutil.copyfile(berkas, dasar / "data" / "raw" / berkas.name)
toko = ROOT / "data" / "acuan" / "toko_m07.parquet"
if toko.exists():
    (dasar / "data" / "acuan").mkdir(parents=True)
    shutil.copyfile(toko, dasar / "data" / "acuan" / toko.name)
shutil.copyfile(CONFIG, dasar / "dw-module-09" / "config.yaml")
keluaran_uji = dasar / "dw-module-09" / "keluaran"
assert jalankan_di(dasar).returncode == 0
sidik_dasar = pd.read_csv(keluaran_uji / "sidik_m09.csv")
ubah_csv(dasar / "data" / "raw", "transaksi.csv", lambda d: d.assign(kolom_baru="x"))
r = jalankan_di(dasar)
sidik_baru = pd.read_csv(keluaran_uji / "sidik_m09.csv")
banding = sidik_dasar.merge(sidik_baru, on=["lapisan", "tabel"], suffixes=("_dasar", "_baru"))
banding["isi_sama"] = banding.sidik_isi_dasar.eq(banding.sidik_isi_baru)
kolom_baru_m09 = banding[["lapisan", "tabel", "kolom_dasar", "kolom_baru", "isi_sama"]]
kolom_baru_m09.to_csv(OUT / "ketahanan_kolom_baru_m09.csv", index=False)
shutil.rmtree(ruang, ignore_errors=True)
print("kode keluar:", r.returncode, "|", r.stdout.strip().splitlines()[0])
kolom_baru_m09
```

```python
# TODO Tugas 6: diagram alur (sumber -> langkah -> tabel, dengan banyak baris) -> OUT / "04_alur_pipeline.png";
#               tambahkan keputusan Anda sendiri ke log (K-09-011 dan seterusnya) dengan catat_keputusan().

run_j = json.loads((OUT / "run_m09.json").read_text(encoding="utf-8"))
jejak = pd.read_csv(OUT / "lineage_m09.csv")
aktif = alur.urutan_jalan(list(cfg["langkah"]))
tepi_langkah = [(b, n) for n in aktif for b in alur.LANGKAH[n].butuh if b in aktif]
dalam = {}
for n in aktif:
    dalam[n] = 1 + max([dalam[b] for b, m in tepi_langkah if m == n], default=-1)
tahap_unik = list(dict.fromkeys(alur.LANGKAH[n].tahap for n in aktif))
detik = {x["langkah"]: x["detik"] for x in run_j["langkah"]}

sumber = {f"{n}.csv": b for n, b in run_j["baris"]["mentah"].items()}
tabel = [(("antara", t), b) for t, b in run_j["baris"]["antara"].items()] \
      + [(("mart", t), b) for t, b in run_j["baris"]["mart"].items()] \
      + [(("karantina", t), b) for t, b in run_j["baris"]["karantina"].items()]
langkah_pembuat = {(r.lapisan, r.tabel + "_m09" if r.lapisan == "antara" else r.tabel): r.langkah for r in jejak.itertuples()}
langkah_pembuat |= {("karantina", "transaksi"): "deduplikasi", ("karantina", "pelanggan_web"): "pelanggan"}

posisi = {}
for i, s in enumerate(sumber):
    posisi[("sumber", s)] = (0, (len(sumber) - 1) / 2 - i)
for d in range(max(dalam.values()) + 1):
    isi = [n for n in aktif if dalam[n] == d]
    for i, n in enumerate(isi):
        posisi[("langkah", n)] = (1 + d, ((len(isi) - 1) / 2 - i) * 1.35)
tabel.sort(key=lambda t: -posisi[("langkah", langkah_pembuat[t[0]])][1])
x_tabel = max(dalam.values()) + 2
tinggi = max(len(tabel) - 1, 1) / 2
for i, (kunci, _) in enumerate(tabel):
    posisi[("tabel", *kunci)] = (x_tabel, tinggi - i)

warna_lapisan = {"antara": "#9ecae1", "mart": "#a1d99b", "karantina": "#fdae6b"}
fig, ax = plt.subplots(figsize=(17, 10))
panah = dict(arrowstyle="->", color="gray", lw=.8, shrinkA=22, shrinkB=22, connectionstyle="arc3,rad=0.06")


def pucat(warna, a=.35):
    r, g, b = matplotlib.colors.to_rgb(warna)
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))

for s in sumber:
    ax.annotate("", xy=posisi[("langkah", "ekstrak")], xytext=posisi[("sumber", s)], arrowprops=panah)
for b, n in tepi_langkah:
    ax.annotate("", xy=posisi[("langkah", n)], xytext=posisi[("langkah", b)], arrowprops=panah)
for kunci, _ in tabel:
    ax.annotate("", xy=posisi[("tabel", *kunci)], xytext=posisi[("langkah", langkah_pembuat[kunci])], arrowprops=panah)
for s, b in sumber.items():
    x, y = posisi[("sumber", s)]
    ax.text(x, y, f"{s}\n{angka(b, 0)} baris", ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc="#d9d9d9"), zorder=3)
for n in aktif:
    x, y = posisi[("langkah", n)]
    ax.text(x, y, f"{n}\n{detik[n]:.2f} dtk", ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc=pucat(f"C{tahap_unik.index(alur.LANGKAH[n].tahap)}")), zorder=3)
for (lapisan, t), b in tabel:
    x, y = posisi[("tabel", lapisan, t)]
    ax.text(x, y, f"{lapisan}/{t}\n{angka(b, 0)} baris", ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc=warna_lapisan[lapisan]), zorder=3)
ax.set_xlim(-.7, x_tabel + .7)
ax.set_ylim(-tinggi - 1, tinggi + 1)
ax.axis("off")
ax.set_title("Alur pipeline: sumber -> langkah (warna = tahap, angka = detik) -> tabel (warna = lapisan, angka = baris)")
fig.tight_layout()
fig.savefig(OUT / "04_alur_pipeline.png", dpi=110)
plt.show()

mutu_p = pd.read_csv(OUT / "mutu_m09.csv")
aturan_p = mutu_p[mutu_p.aturan.str.startswith(("PM-", "A-"))]
per_entitas = akun.groupby("id_entitas").size()
n_henti = int(ket.kode_keluar.ne(0).sum())
log_tugas = [
    {"id": "K-09-020", "modul": 9, "sumber_kolom": "akun.id_entitas;pelanggan_web;pelanggan_app",
     "temuan": "akun web dan aplikasi milik orang yang sama perlu satu id_entitas",
     "bukti": f"{len(akun)} akun menjadi {akun.id_entitas.nunique()} entitas; {int(per_entitas.eq(2).sum())} entitas beranggota dua akun dan {int(per_entitas.gt(2).sum())} lebih dari dua; {int(akun.duplikat.sum())} akun web ditandai pendaftaran ulang",
     "tindakan": "tautan web-web (HP sama dan nama cocok), web-aplikasi bertingkat (HP, email lokal, nama sekota) dengan syarat tanggal daftar WIB sama dan tahun lahir tidak bertentangan; id_entitas = E-nnnnn menurut urutan akar komponen (id terkecil) pada daftar id aplikasi lalu id web",
     "alasan": "mengikuti K-04-010 sampai K-04-012 dan penamaan id_entitas Modul 4 (E-nnnnn); urutan berdasar id, bukan urutan baris, sehingga sidik isi sama di setiap run",
     "baris_terdampak": len(akun) - akun.id_entitas.nunique(), "id_anomali": "-"},
    {"id": "K-09-021", "modul": 9, "sumber_kolom": "pelanggan_web (salinan eksak)",
     "temuan": "sebagian baris pelanggan web identik pada semua kolom",
     "bukti": f"{len(q_web)} baris salinan eksak dari {q_web.id_pelanggan.nunique()} id pelanggan; rekonsiliasi {n_web} web + {n_app} aplikasi = {len(akun)} akun + {len(q_web)} karantina",
     "tindakan": "salinan eksak dipindahkan ke karantina/pelanggan_web.parquet dengan nomor salinan_ke; baris pertama dipertahankan dan banyak salinannya dicatat pada akun.salinan_eksak_dibuang",
     "alasan": "karantina menyimpan muatan baris sehingga masuk = keluar + karantina dapat diperiksa (A-03)",
     "baris_terdampak": len(q_web), "id_anomali": "-"},
    {"id": "K-09-022", "modul": 9, "sumber_kolom": "dim_pelanggan",
     "temuan": "pelanggan memerlukan dimensi berbutir orang tanpa data pribadi langsung",
     "bukti": f"{len(d_pelanggan)} baris dengan kolom {', '.join(d_pelanggan.columns)}; jenis kelamin kosong menjadi NULL pada {int(d_pelanggan.jenis_kelamin.isna().sum())} entitas; nama, email, dan no_hp tidak ada di {len(ada_parquet)} berkas mart",
     "tindakan": "kota, provinsi, jenis kelamin, dan tahun lahir diambil dari nilai tidak kosong pertama menurut id_pelanggan; kanal dan tanggal daftar pertama dari akun yang mendaftar paling awal",
     "alasan": "atribut orang tinggal di dimensi, atribut akun (nama, email, HP) tinggal di tabel antara akun",
     "baris_terdampak": len(d_pelanggan), "id_anomali": "-"},
    {"id": "K-09-023", "modul": 9, "sumber_kolom": "ringkasan_bulanan",
     "temuan": "ringkasan bulanan harus dibangun dari mart pada kisi lengkap",
     "bukti": f"{len(ring)} baris = {ring.bulan.nunique()} bulan x {ring.provinsi.nunique()} provinsi x {ring.kategori.nunique()} kategori x {ring.metrik.nunique()} metrik; {int(ring.nilai.eq(0).sum())} sel bernilai 0 dan tidak ada NaN; omzet ringkasan {rp(omzet_ring)} = omzet fakta {rp(omzet_fakta)}",
     "tindakan": "fakta masuk_omzet digabung ke dimensi waktu, produk, dan wilayah lalu dijumlahkan, kemudian disusun ulang pada kisi lengkap dengan nilai 0",
     "alasan": "kombinasi tanpa transaksi bernilai nol, bukan baris yang hilang; membangun dari mart menjaga ringkasan sejalan dengan fakta",
     "baris_terdampak": len(ring), "id_anomali": "-"},
    {"id": "K-09-024", "modul": 9, "sumber_kolom": "mutu_m09.csv (PM-01 sampai PM-13, A-01 sampai A-12)",
     "temuan": "tabel pelanggan dan akun memerlukan aturan mutu sendiri",
     "bukti": f"{len(aturan_p)} aturan pada {aturan_p.jenis.nunique()} jenis ({', '.join(sorted(aturan_p.jenis.unique()))}); tindakan {aturan_p.tindakan.value_counts().to_dict()}; {int(aturan_p.n_melanggar.sum())} pelanggaran tercatat",
     "tindakan": "skema, kelengkapan, himpunan, keunikan, dan keterbacaan format menghentikan; salinan eksak dikarantina; penanda 1900-01-01, birth_year kosong, atribut entitas yang bentrok, dan tahun lahir di luar rentang hanya ditandai",
     "alasan": "yang merusak identitas atau bentuk tabel tidak boleh lolos; yang hanya mengurangi kelengkapan tetap dapat dianalisis dan dilaporkan",
     "baris_terdampak": int(aturan_p.n_melanggar.sum()), "id_anomali": "-"},
    {"id": "K-09-025", "modul": 9, "sumber_kolom": "ketahanan_m09.csv",
     "temuan": "pipeline harus gagal dengan keras dan mart lama tetap utuh saat data bermasalah",
     "bukti": f"{n_henti} dari {len(ket)} gangguan pada salinan data menghentikan run (kode keluar {sorted(ket.kode_keluar.unique().tolist())}); mart berubah pada {int(ket.mart_berubah.sum())} percobaan; run dasar tanpa gangguan berkode {kode_dasar}",
     "tindakan": "pelanggaran mutu berkode 2, galat tak terduga berkode 1, dan mart tidak diterbitkan bila run gagal",
     "alasan": "gagal dengan keras lebih aman daripada menerbitkan mart yang diam-diam salah",
     "baris_terdampak": 0, "id_anomali": "-"},
    {"id": "K-09-026", "modul": 9, "sumber_kolom": "idempotensi_m09.csv",
     "temuan": "pipeline lengkap harus idempoten",
     "bukti": f"sidik isi sama pada {int(idem.sama.sum())} dari {len(idem)} tabel pada dua run berurutan; sidik berkas sama pada {int(idem.berkas_sama.sum())}",
     "tindakan": "mart dibangun ulang utuh setiap run dan sidik isi dihitung dari bentuk kanonik urut kunci",
     "alasan": "sidik isi tidak bergantung pada urutan baris atau kompresi berkas",
     "baris_terdampak": 0, "id_anomali": "-"},
]
log_akhir = catat_keputusan(log_tugas)
print(f"{len(log_akhir)} baris log; K-09-*: {int(log_akhir.id.str.startswith('K-09-').sum())}")
log_akhir[log_akhir.id.isin([b["id"] for b in log_tugas])][["id", "sumber_kolom", "baris_terdampak"]]
```

```python
import gc
import sqlite3

for objek in gc.get_objects():
    if isinstance(objek, sqlite3.Connection):
        try:
            objek.close()
        except Exception:
            pass
gc.collect()
print("koneksi SQLite ditutup")
```
