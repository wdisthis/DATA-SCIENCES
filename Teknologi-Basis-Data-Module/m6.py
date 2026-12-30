"""
MODUL 6 - CONCURRENCY CONTROL (KONTROL KONKURENSI)
Lanjutan Studi Kasus: Pengambilan KRS (Kartu Rencana Studi)
Mata Kuliah : Teknologi Basis Data
Dosen       : Yoga Aji Sukma, S.Mat., M.Stat.
Tools       : Python (sqlite3), dijalankan di Google Colab atau Python biasa

Isi file:
  A. Konfigurasi dan fungsi bantu
  B. Setup database file dan data awal
  C. Skenario 1: Lost Update (dua staf TU, baca-hitung-tulis manual)
  D. Skenario 2: Dirty Read (shared cache + read_uncommitted)
  E. Catatan Non-Repeatable Read dan Phantom Read (tidak dipraktikkan)
  F. Soal latihan mandiri (kerangka, belum diisi)
  G. Tutup koneksi dan bersihkan file

Catatan: dua staf dan dua pembaca disimulasikan dengan beberapa koneksi
sqlite3 ke FILE database yang sama. Database in-memory tidak bisa dipakai
karena setiap koneksi :memory: memiliki database sendiri.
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

DB_FILE = "krs_concurrency.db"


def tampilkan(sql, koneksi, params=()):
    """Menjalankan SELECT dan mengembalikan hasilnya sebagai DataFrame."""
    return pd.read_sql_query(sql, koneksi, params=params)


# ============================================================
# B. SETUP DATABASE FILE DAN DATA AWAL (Langkah 1)
# ============================================================

if os.path.exists(DB_FILE):
    os.remove(DB_FILE)

conn_setup = sqlite3.connect(DB_FILE)
conn_setup.execute("""
CREATE TABLE kelas (
    id_kelas INTEGER PRIMARY KEY,
    nama_matkul TEXT,
    kuota INTEGER,
    terisi INTEGER
)
""")
conn_setup.execute(
    "INSERT INTO kelas VALUES (1, 'Teknologi Basis Data', 40, 25)"
)
conn_setup.commit()
conn_setup.close()


# ============================================================
# C. SKENARIO 1: LOST UPDATE (Langkah 2 sampai 5)
# ============================================================
# Setelah migrasi dari sistem akademik lama, terisi pada kelas Teknologi
# Basis Data dikoreksi manual oleh dua staf TU.

# Langkah 2: dua koneksi terpisah ke file yang sama
akademik = sqlite3.connect(DB_FILE)
keuangan = sqlite3.connect(DB_FILE)

# Langkah 3: kedua staf membaca nilai lama SEBELUM siapa pun menulis
terisi_akademik = akademik.execute(
    "SELECT terisi FROM kelas WHERE id_kelas = 1"
).fetchone()[0]
terisi_keuangan = keuangan.execute(
    "SELECT terisi FROM kelas WHERE id_kelas = 1"
).fetchone()[0]

print("Staf TU Akademik membaca terisi =", terisi_akademik)
print("Staf TU Keuangan membaca terisi =", terisi_keuangan)
# Hasil yang diharapkan: keduanya 25

# Langkah 4: Staf TU Akademik menghitung sendiri (+3) lalu commit
nilai_baru_akademik = terisi_akademik + 3
akademik.execute(
    "UPDATE kelas SET terisi = ? WHERE id_kelas = 1",
    (nilai_baru_akademik,),
)
akademik.commit()
display(tampilkan("SELECT * FROM kelas WHERE id_kelas = 1", akademik))
# Hasil yang diharapkan: terisi = 28

# Langkah 5: Staf TU Keuangan menghitung dari nilai LAMA (25) +5, lalu commit
nilai_baru_keuangan = terisi_keuangan + 5
keuangan.execute(
    "UPDATE kelas SET terisi = ? WHERE id_kelas = 1",
    (nilai_baru_keuangan,),
)
keuangan.commit()
display(tampilkan("SELECT * FROM kelas WHERE id_kelas = 1", keuangan))
# Hasil yang diharapkan: terisi = 30 (seharusnya 33)
# Koreksi Staf TU Akademik (28) hilang: inilah Lost Update.

akademik.close()
keuangan.close()

# Solusi yang benar (pola atomic, Pertemuan 9):
#   UPDATE kelas SET terisi = terisi + 3 WHERE id_kelas = 1
# Pola ini dibuktikan pada soal latihan nomor 3.


# ============================================================
# D. SKENARIO 2: DIRTY READ (Langkah 6 sampai 8)
# ============================================================
# Staf TU menguji nama mata kuliah baru 'Teknologi Basis Data Lanjut'
# tetapi belum commit. Dashboard akademik membaca di saat yang sama.

# Langkah 6: buktikan bahwa secara default SQLite TIDAK mengizinkan dirty read
staf_tu = sqlite3.connect(DB_FILE)
dashboard_default = sqlite3.connect(DB_FILE)

staf_tu.execute("BEGIN")
staf_tu.execute(
    "UPDATE kelas SET nama_matkul = "
    "'Teknologi Basis Data Lanjut' WHERE id_kelas = 1"
)
display(tampilkan(
    "SELECT nama_matkul FROM kelas WHERE id_kelas = 1",
    dashboard_default,
))
# Hasil yang diharapkan: 'Teknologi Basis Data' (data lama, committed)

staf_tu.rollback()
staf_tu.close()
dashboard_default.close()

# Langkah 7: reproduksi dirty read dengan shared cache dan read_uncommitted
staf_tu = sqlite3.connect(f"file:{DB_FILE}?cache=shared", uri=True)
dashboard = sqlite3.connect(f"file:{DB_FILE}?cache=shared", uri=True)
dashboard.execute("PRAGMA read_uncommitted = 1")

staf_tu.execute("BEGIN")
staf_tu.execute(
    "UPDATE kelas SET nama_matkul = "
    "'Teknologi Basis Data Lanjut' WHERE id_kelas = 1"
)

nama_terbaca = dashboard.execute(
    "SELECT nama_matkul FROM kelas WHERE id_kelas = 1"
).fetchone()[0]
print("Dashboard membaca:", nama_terbaca)
# Hasil yang diharapkan: 'Teknologi Basis Data Lanjut' (data belum commit)

# Langkah 8: Staf TU membatalkan perubahan, lalu periksa hasil akhir
staf_tu.rollback()

nama_final = dashboard.execute(
    "SELECT nama_matkul FROM kelas WHERE id_kelas = 1"
).fetchone()[0]
print("Nama matkul final di database :", nama_final)
print("Nama yang sempat dibaca dashboard:", nama_terbaca)
# Hasil yang diharapkan:
#   final  : 'Teknologi Basis Data'
#   dibaca : 'Teknologi Basis Data Lanjut'
# Dashboard sempat menampilkan data yang tidak pernah berlaku: Dirty Read.


# ============================================================
# E. CATATAN NON-REPEATABLE READ DAN PHANTOM READ (tidak dipraktikkan)
# ============================================================
# Kedua anomali ini sengaja tidak dipraktikkan karena SQLite mencegahnya
# secara arsitektur:
#
#   - Mode rollback-journal (default): penulis diblokir ("database is
#     locked") selama transaksi pembaca masih terbuka.
#   - Mode WAL (journal_mode=WAL): penulis tetap bisa commit, tetapi
#     pembaca tetap melihat snapshot stabil sampai transaksinya selesai.
#
# Pada kedua mode, pembacaan kedua dalam satu transaksi konsisten dengan
# pembacaan pertama. Berbeda dengan MySQL (InnoDB), yang mengizinkan
# anomali ini jika isolation level diatur ke Read Committed atau lebih rendah.


# ============================================================
# F. SOAL LATIHAN MANDIRI (kerangka, belum diisi)
# ============================================================
# Kerjakan pada bagian TODO berikut.

# --- Soal 1 ---
# Ulangi simulasi Lost Update untuk kelas baru 'Pemrograman Web'
# (kuota 30, terisi 10). Staf TU Akademik menambah 2 mahasiswa, Staf TU
# Keuangan menambah 4 mahasiswa pada saat hampir bersamaan.
# Buktikan update siapa yang hilang.
#
# TODO:


# --- Soal 2 ---
# Ulangi simulasi Lost Update, tetapi kali ini Staf TU Akademik melakukan
# commit() SETELAH Staf TU Keuangan. Apakah yang hilang berubah menjadi
# koreksi Staf TU Keuangan? Jelaskan mengapa.
#
# TODO:


# --- Soal 3 ---
# Perbaiki skenario Lost Update pada soal 1 dengan memakai pola atomic
# UPDATE kelas SET terisi = terisi + 2 (atau + 4), alih-alih baca-hitung-tulis
# manual. Buktikan bahwa kedua koreksi staf tetap tersimpan.
#
# TODO:


# --- Soal 4 (jawaban tertulis) ---
# Jelaskan dengan kata-kata sendiri: mengapa SQLite tidak membutuhkan
# SET TRANSACTION ISOLATION LEVEL seperti MySQL untuk mencegah Non-Repeatable
# Read, padahal MySQL (Repeatable Read) secara default sudah mencegahnya?
#
# Jawaban:
#   TODO


# ============================================================
# G. TUTUP KONEKSI DAN BERSIHKAN FILE
# ============================================================

staf_tu.close()
dashboard.close()
print("Semua koneksi ditutup.")

# Hapus file database jika tidak ingin disimpan:
# os.remove(DB_FILE)


# ============================================================
# CATATAN TERPISAH (KESALAHAN ATAU KEKURANGAN MODUL)
# ============================================================
# 1. Modul menyebut "dua koneksi" untuk Lost Update dan "shared cache" untuk
#    Dirty Read. Kode di sini mengikuti keduanya.
# 2. Modul menggunakan pandas dan IPython.display. Fallback ke print() disediakan
#    agar file dapat dijalankan sebagai Python biasa.
# 3. Langkah 6 dan 7 sama-sama memakai nama variabel staf_tu dan dashboard.
#    Koneksi dari langkah 6 ditutup dulu sesuai instruksi modul ("tutup kedua
#    koneksi sebelum lanjut") agar tidak bertabrakan dengan langkah 7.
# 4. Modul tidak menyertakan solusi soal latihan. Bagian F hanya kerangka.
# 5. Modul menyebut Non-Repeatable Read dan Phantom Read tidak dipraktikkan.
#    Bagian E hanya berisi penjelasan.
