"""
MODUL 7 - BACKUP & RECOVERY SYSTEM
Lanjutan Studi Kasus: Pengambilan KRS (Kartu Rencana Studi)
Mata Kuliah : Teknologi Basis Data
Dosen       : Yoga Aji Sukma, S.Mat., M.Stat.
Tools       : Python (sqlite3), dijalankan di Google Colab atau Python biasa

Isi file:
  A. Konfigurasi dan fungsi bantu
  B. Setup database produksi (krs_prod.db)
  C. Full backup fisik dengan conn.backup()
  D. Logical backup dengan conn.iterdump()
  E. Skenario human error dan restore dari full backup
  F. Restore dari logical backup (.sql) ke database baru
  G. Log-based recovery: WAL mode
  H. Checkpointing
  I. Crash recovery otomatis
  J. Soal latihan mandiri (kerangka, belum diisi)
  K. Tutup koneksi

Catatan: semua operasi memakai file on-disk supaya basis data bisa
di-backup, dihapus, lalu dipulihkan.
"""

import os
import sqlite3

import pandas as pd

try:
    from IPython.display import display
except ImportError:  # di luar notebook
    def display(df):
        print(df.to_string(index=False))


# ============================================================
# A. KONFIGURASI DAN FUNGSI BANTU
# ============================================================

DB_PROD = "krs_prod.db"
DB_BACKUP = "krs_backup.db"
FILE_SQL = "krs_backup.sql"
DB_CRASH = "krs_crash.db"


def tampilkan(sql, koneksi, params=()):
    """Menjalankan SELECT dan mengembalikan hasilnya sebagai DataFrame."""
    return pd.read_sql_query(sql, koneksi, params=params)


def hapus_jika_ada(*berkas):
    """Menghapus file lama (termasuk berkas WAL) agar setiap run bersih."""
    for f in berkas:
        if os.path.exists(f):
            os.remove(f)


# Bersihkan sisa run sebelumnya
hapus_jika_ada(
    DB_PROD, DB_PROD + "-wal", DB_PROD + "-shm",
    DB_BACKUP, FILE_SQL, DB_CRASH, DB_CRASH + "-journal",
)


# ============================================================
# B. SETUP DATABASE PRODUKSI (Langkah 1)
# ============================================================
# Anggap krs_prod.db adalah database produksi.

prod = sqlite3.connect(DB_PROD)

prod.execute("""
CREATE TABLE kelas (
    id_kelas INTEGER PRIMARY KEY,
    nama_matkul TEXT,
    kuota INTEGER,
    terisi INTEGER
)
""")
prod.execute("""
CREATE TABLE krs (
    id_krs INTEGER PRIMARY KEY AUTOINCREMENT,
    nim TEXT,
    id_kelas INTEGER,
    status TEXT
)
""")
prod.execute(
    "INSERT INTO kelas VALUES "
    "(1,'Teknologi Basis Data',40,25),(2,'Struktur Data',35,30)"
)
prod.executemany(
    "INSERT INTO krs (nim, id_kelas, status) VALUES (?, ?, ?)",
    [
        ("121140001", 1, "diambil"),
        ("121140002", 1, "diambil"),
        ("121140003", 2, "diambil"),
    ],
)
prod.commit()

display(tampilkan("SELECT * FROM krs", prod))
# Hasil yang diharapkan: 3 baris krs


# ============================================================
# C. FULL BACKUP FISIK DENGAN conn.backup() (Langkah 2)
# ============================================================
# conn.backup() menyalin seluruh basis data, bahkan saat sedang dipakai
# (backup dinamis).

backup = sqlite3.connect(DB_BACKUP)
prod.backup(backup)  # salin seluruh isi prod -> backup
backup.commit()

display(tampilkan("SELECT * FROM krs", backup))
# Hasil yang diharapkan: identik dengan krs asli (3 baris)

backup.close()


# ============================================================
# D. LOGICAL BACKUP DENGAN conn.iterdump() (Langkah 3)
# ============================================================
# iterdump() menghasilkan skrip SQL (CREATE TABLE + INSERT) untuk
# membangun ulang seluruh database, mirip Export di phpMyAdmin.

with open(FILE_SQL, "w") as f:
    for baris in prod.iterdump():
        f.write(baris + "\n")

print(open(FILE_SQL).read())
# Hasil yang diharapkan: BEGIN TRANSACTION; ... COMMIT;


# ============================================================
# E. SKENARIO HUMAN ERROR DAN RESTORE DARI FULL BACKUP (Langkah 4)
# ============================================================
# Staf TU lupa menulis WHERE sehingga seluruh tabel krs terhapus.

# HUMAN ERROR: lupa WHERE
prod.execute("DELETE FROM krs")
prod.commit()
print(prod.execute("SELECT COUNT(*) FROM krs").fetchone()[0])
# Hasil yang diharapkan: 0

# Pulihkan data dengan restore dari full backup
sumber = sqlite3.connect(DB_BACKUP)
sumber.backup(prod)  # salin backup -> prod, menimpa kondisi rusak
sumber.close()

display(tampilkan("SELECT * FROM krs", prod))
# Hasil yang diharapkan: 3 baris krs kembali

# Pelajaran: backup rutin adalah satu-satunya penyelamat dari human error
# dan disk failure. Teknik lain tidak bisa menolong jika data sudah
# dihapus dan di-commit.


# ============================================================
# F. RESTORE DARI LOGICAL BACKUP KE DATABASE BARU (Langkah 5)
# ============================================================
# Backup logis (.sql) dapat membangun database baru dari nol dengan
# executescript(). Berguna saat memindahkan data ke server/perangkat lain.

baru = sqlite3.connect(":memory:")
with open(FILE_SQL) as f:
    baru.executescript(f.read())

display(tampilkan("SELECT * FROM krs", baru))
# Hasil yang diharapkan: 3 baris krs identik dengan aslinya

baru.close()


# ============================================================
# G. LOG-BASED RECOVERY: WAL MODE (Langkah 6)
# ============================================================
# WAL (Write-Ahead Logging): setiap perubahan ditulis dulu ke berkas log
# krs_prod.db-wal sebelum masuk ke database utama.

mode = prod.execute("PRAGMA journal_mode = WAL").fetchone()[0]
print(mode)  # -> wal

prod.execute("UPDATE kelas SET terisi = terisi + 1 WHERE id_kelas = 1")
prod.commit()

print(os.path.exists(DB_PROD + "-wal"))  # -> True


# ============================================================
# H. CHECKPOINTING (Langkah 7)
# ============================================================
# PRAGMA wal_checkpoint(FULL) memindahkan perubahan dari berkas log (WAL)
# ke database utama. Hasilnya tiga angka:
#   (busy, jumlah_halaman_log, jumlah_yang_dipindahkan)

hasil = prod.execute("PRAGMA wal_checkpoint(FULL)").fetchone()
print(hasil)  # contoh hasil modul: (0, 1, 1)

prod.close()


# ============================================================
# I. CRASH RECOVERY OTOMATIS (Langkah 8)
# ============================================================
# Transaksi yang belum di-commit saat sistem 'mati' otomatis dibatalkan
# ketika database dibuka kembali (UNDO), tanpa intervensi kita.

c = sqlite3.connect(DB_CRASH)
c.execute(
    "CREATE TABLE kelas (id_kelas INTEGER PRIMARY KEY, "
    "nama_matkul TEXT, terisi INTEGER)"
)
c.execute("INSERT INTO kelas VALUES (1, 'Teknologi Basis Data', 25)")
c.commit()  # terisi = 25 (sudah commit)

c.execute("BEGIN")
c.execute("UPDATE kelas SET terisi = 99 WHERE id_kelas = 1")
c.close()  # 'crash' tanpa commit

c2 = sqlite3.connect(DB_CRASH)
print(c2.execute("SELECT terisi FROM kelas WHERE id_kelas = 1").fetchone()[0])
# Hasil yang diharapkan: 25 (bukan 99)
c2.close()


# ============================================================
# J. SOAL LATIHAN MANDIRI (kerangka, belum diisi)
# ============================================================
# Kerjakan pada bagian TODO berikut.

# --- Soal 1 ---
# Buat database KRS baru (kelas + krs) berisi beberapa data, lalu buat full
# backup memakai conn.backup(). Buktikan dengan SELECT bahwa isi backup
# identik dengan aslinya.
#
# TODO:


# --- Soal 2 ---
# Buat logical backup dengan iterdump() ke file .sql, lalu restore ke
# database baru yang kosong memakai executescript(). Bandingkan jumlah
# barisnya dengan aslinya.
#
# TODO:


# --- Soal 3 ---
# Simulasikan human error: jalankan UPDATE kelas SET terisi = 0 (tanpa WHERE)
# sehingga semua kuota kelas ter-reset keliru, lalu pulihkan dari backup
# yang dibuat pada soal 1.
#
# TODO:


# --- Soal 4 ---
# Aktifkan WAL mode, lakukan beberapa INSERT, jalankan
# PRAGMA wal_checkpoint(FULL), lalu jelaskan arti ketiga angka hasilnya.
#
# TODO:


# ============================================================
# K. TUTUP KONEKSI
# ============================================================

print("Selesai. Semua koneksi ditutup.")

# Hapus berkas hasil praktikum jika tidak ingin disimpan:
# hapus_jika_ada(DB_PROD, DB_PROD + "-wal", DB_PROD + "-shm",
#                DB_BACKUP, FILE_SQL, DB_CRASH)


# ============================================================
# CATATAN TERPISAH (KESALAHAN ATAU KEKURANGAN MODUL)
# ============================================================
# 1. Modul tidak menangani berkas lama. Jika krs_prod.db sudah ada dari run
#    sebelumnya, langkah CREATE TABLE gagal. File ini menghapus berkas lama
#    di awal (bagian A) agar setiap run bersih.
# 2. Modul memakai pandas dan IPython.display. Fallback ke print() disediakan.
# 3. Langkah 8 (crash recovery) hanya meniru 'crash' dengan close() tanpa
#    commit. Ini bukan kegagalan sistem sungguhan (listrik putus, dll.),
#    tetapi cukup untuk mendemonstrasikan UNDO.
# 4. Pada langkah 6, koneksi 'backup' dan 'sumber' sudah ditutup sebelum WAL
#    diaktifkan. Mengaktifkan WAL memerlukan tidak adanya koneksi lain yang
#    sedang menulis ke file yang sama.
# 5. Modul menyebut "bagian dari checkpoint" dan tiga angka hasil, tetapi
#    tidak menjelaskan arti tiap angka secara formal. Penjelasan di bagian H
#    mengikuti pengertian umum PRAGMA wal_checkpoint.
# 6. Modul tidak menyertakan solusi soal latihan. Bagian J hanya kerangka.
