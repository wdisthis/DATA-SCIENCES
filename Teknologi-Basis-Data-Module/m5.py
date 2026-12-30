"""
MODUL 5 - TRANSAKSI BASIS DATA
Studi Kasus: Pengambilan KRS (Kartu Rencana Studi)
Mata Kuliah : Teknologi Basis Data
Dosen       : Yoga Aji Sukma, S.Mat., M.Stat.
Tools       : Python (sqlite3), dijalankan di Google Colab atau Python biasa

Isi file:
  A. Konfigurasi dan fungsi bantu
  B. Setup database (kelas dan krs)
  C. Data awal kelas
  D. Transaksi sukses (COMMIT)
  E. Transaksi gagal, kuota penuh (ROLLBACK)
  F. SAVEPOINT, rollback sebagian
  G. AUTOCOMMIT vs mode manual
  H. Soal latihan mandiri (kerangka, belum diisi)
  I. Tutup koneksi

Catatan: file ini menggunakan pandas untuk menampilkan tabel. Jika
IPython tidak tersedia, tampilan dialihkan ke print() biasa.
"""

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

def tampilkan(conn, sql, params=()):
    """Menjalankan SELECT dan mengembalikan hasilnya sebagai DataFrame."""
    return pd.read_sql_query(sql, conn, params=params)


def ambil_kelas(conn, nim, id_kelas, pesan_sukses, pesan_gagal):
    """
    Satu transaksi pengambilan KRS (all or nothing):
      1) INSERT baris baru ke tabel krs
      2) UPDATE terisi = terisi + 1 pada tabel kelas
    Jika salah satu gagal, ROLLBACK membatalkan keduanya.
    Mengembalikan True jika berhasil, False jika dibatalkan.
    """
    try:
        conn.execute(
            "INSERT INTO krs (nim, id_kelas, status) VALUES (?, ?, 'diambil')",
            (nim, id_kelas),
        )
        conn.execute(
            "UPDATE kelas SET terisi = terisi + 1 WHERE id_kelas = ?",
            (id_kelas,),
        )
        conn.commit()
        print(pesan_sukses)
        return True
    except sqlite3.Error as e:
        conn.rollback()
        print(pesan_gagal, e)
        return False


# ============================================================
# B. SETUP DATABASE (Langkah 1)
# ============================================================
# Constraint CHECK (terisi <= kuota) menjaga konsistensi basis data.

conn = sqlite3.connect(":memory:")
cur = conn.cursor()

cur.execute("""
CREATE TABLE kelas (
    id_kelas INTEGER PRIMARY KEY,
    nama_matkul TEXT,
    kuota INTEGER,
    terisi INTEGER DEFAULT 0,
    CHECK (terisi <= kuota)
)
""")

cur.execute("""
CREATE TABLE krs (
    id_krs INTEGER PRIMARY KEY AUTOINCREMENT,
    nim TEXT,
    id_kelas INTEGER,
    status TEXT
)
""")

conn.commit()
print("Tabel kelas dan krs berhasil dibuat.")


# ============================================================
# C. DATA AWAL KELAS (Langkah 2 dan 3)
# ============================================================
# Kuota dibuat kecil agar skenario "kuota penuh" mudah didemonstrasikan.

cur.execute(
    "INSERT INTO kelas (id_kelas, nama_matkul, kuota, terisi) "
    "VALUES (1, 'Teknologi Basis Data', 2, 1)"
)
cur.execute(
    "INSERT INTO kelas (id_kelas, nama_matkul, kuota, terisi) "
    "VALUES (2, 'Struktur Data', 3, 1)"
)
conn.commit()
print("Data kelas awal berhasil ditambahkan.")

# Periksa data awal
display(tampilkan(conn, "SELECT * FROM kelas"))
# Hasil yang diharapkan:
#   1 | Teknologi Basis Data | 2 | 1   (tersisa 1 kursi)
#   2 | Struktur Data        | 3 | 1


# ============================================================
# D. TRANSAKSI SUKSES - COMMIT (Langkah 4 dan 5)
# ============================================================
# Python sqlite3 (mode default) memulai transaksi otomatis pada DML.
# Perubahan tersimpan permanen setelah conn.commit().
#
# Mahasiswa 121140001 mengambil Teknologi Basis Data (id_kelas=1),
# yang masih tersisa 1 kursi.

ambil_kelas(
    conn,
    nim="121140001",
    id_kelas=1,
    pesan_sukses="Transaksi berhasil, KRS tersimpan permanen.",
    pesan_gagal="Transaksi dibatalkan:",
)

display(tampilkan(conn, "SELECT * FROM kelas WHERE id_kelas = 1"))
# Hasil yang diharapkan: terisi = 2 (kuota penuh, terisi == kuota)


# ============================================================
# E. TRANSAKSI GAGAL - KUOTA PENUH - ROLLBACK (Langkah 6)
# ============================================================
# Mahasiswa 121140002 mencoba kelas yang sama. UPDATE melanggar
# CHECK (terisi <= kuota), sehingga INSERT krs ikut dibatalkan.

ambil_kelas(
    conn,
    nim="121140002",
    id_kelas=1,
    pesan_sukses="Transaksi berhasil.",
    pesan_gagal="Transaksi dibatalkan (ROLLBACK):",
)

display(tampilkan(conn, "SELECT * FROM kelas WHERE id_kelas = 1"))
# Hasil yang diharapkan: terisi tetap 2

display(tampilkan(conn, "SELECT * FROM krs WHERE nim = '121140002'"))
# Hasil yang diharapkan: kosong (tidak ada baris untuk NIM 121140002)


# ============================================================
# F. SAVEPOINT - ROLLBACK SEBAGIAN (Langkah 7)
# ============================================================
# Mahasiswa 121140003 mengambil 2 kelas dalam satu transaksi:
#   - Struktur Data (id_kelas=2), masih ada kuota -> tetap disimpan
#   - Teknologi Basis Data (id_kelas=1), kuota penuh -> dibatalkan

# Operasi 1: ambil Struktur Data (akan tetap disimpan)
cur.execute(
    "INSERT INTO krs (nim, id_kelas, status) VALUES ('121140003', 2, 'diambil')"
)
cur.execute("UPDATE kelas SET terisi = terisi + 1 WHERE id_kelas = 2")
cur.execute("SAVEPOINT setelah_ambil_struktur_data")

# Operasi 2: coba ambil Teknologi Basis Data (akan dibatalkan)
try:
    cur.execute(
        "INSERT INTO krs (nim, id_kelas, status) VALUES ('121140003', 1, 'diambil')"
    )
    cur.execute("UPDATE kelas SET terisi = terisi + 1 WHERE id_kelas = 1")
except sqlite3.Error as e:
    cur.execute("ROLLBACK TO SAVEPOINT setelah_ambil_struktur_data")
    print("Operasi 2 dibatalkan (rollback ke savepoint):", e)

conn.commit()

display(tampilkan(conn, "SELECT * FROM krs WHERE nim = '121140003'"))
# Hasil yang diharapkan: hanya 1 baris (id_kelas=2, Struktur Data)

display(tampilkan(conn, "SELECT * FROM kelas"))
# Hasil yang diharapkan:
#   1 | Teknologi Basis Data | 2 | 2
#   2 | Struktur Data        | 3 | 2


# ============================================================
# G. AUTOCOMMIT vs MODE MANUAL (Langkah 8)
# ============================================================
# isolation_level=None  -> AUTOCOMMIT: setiap statement langsung permanen,
#                          rollback() tidak berefek.
# isolation_level=''    -> mode manual (default): perubahan permanen
#                          setelah commit().

# --- Mode AUTOCOMMIT ---
conn_auto = sqlite3.connect(":memory:", isolation_level=None)
cur_auto = conn_auto.cursor()
cur_auto.execute("CREATE TABLE contoh (nilai INTEGER)")
cur_auto.execute("INSERT INTO contoh VALUES (100)")
conn_auto.rollback()  # tidak berefek karena sudah autocommit
display(tampilkan(conn_auto, "SELECT * FROM contoh"))
# Hasil yang diharapkan: nilai = 100 (data tetap ada)

# --- Mode manual (default) ---
conn_manual = sqlite3.connect(":memory:")
cur_manual = conn_manual.cursor()
cur_manual.execute("CREATE TABLE contoh (nilai INTEGER)")
conn_manual.commit()
cur_manual.execute("INSERT INTO contoh VALUES (100)")
conn_manual.rollback()  # berefek karena belum di-commit
display(tampilkan(conn_manual, "SELECT * FROM contoh"))
# Hasil yang diharapkan: kosong (data hilang setelah rollback)


# ============================================================
# H. SOAL LATIHAN MANDIRI (kerangka, belum diisi)
# ============================================================
# Lanjutan dari kondisi akhir skenario di atas.
# Kerjakan pada bagian TODO berikut.

# --- Soal 1 ---
# Tambahkan kelas baru 'Pemrograman Web' dengan kuota 1, terisi 0.
# Buat transaksi yang menambahkan 1 mahasiswa ke kelas tersebut,
# lalu buktikan dengan SELECT bahwa kuota sekarang penuh.
#
# TODO:


# --- Soal 2 ---
# Buat skenario dua mahasiswa mencoba mengambil kelas 'Pemrograman Web'
# yang kuotanya sudah penuh dari soal 1. Tunjukkan bahwa mahasiswa
# kedua gagal dan tidak ada baris krs yang tersisa untuknya.
#
# TODO:


# --- Soal 3 ---
# Buat transaksi yang mencoba mengambil 3 kelas sekaligus untuk satu NIM,
# di mana kelas ke-2 pasti gagal (kuota penuh). Gunakan SAVEPOINT agar
# kelas ke-1 dan ke-3 tetap tersimpan, hanya kelas ke-2 yang dibatalkan.
#
# TODO:


# --- Soal 4 (jawaban tertulis) ---
# Jelaskan dengan kata-kata sendiri: pada soal nomor 2, properti ACID mana
# yang paling berperan, dan mengapa?
#
# Jawaban:
#   TODO


# ============================================================
# I. TUTUP KONEKSI
# ============================================================

conn.close()
conn_auto.close()
conn_manual.close()
print("Semua koneksi ditutup.")


# ============================================================
# CATATAN TERPISAH (KESALAHAN ATAU KEKURANGAN MODUL)
# ============================================================
# 1. Modul menggunakan display() dari IPython. File ini menambahkan
#    fallback ke print() agar dapat dijalankan sebagai Python biasa.
# 2. Modul menggunakan pandas. Pastikan pandas terpasang (sudah ada di Colab).
# 3. Kode pada bagian A (fungsi ambil_kelas) merangkum langkah 5 dan 6 modul
#    yang polanya sama. Pesan sukses dan gagal dibuat parameter agar
#    keluaran tetap sama dengan modul. Nilai NIM dan id_kelas diteruskan
#    lewat parameter ? (bukan string langsung). Hasilnya sama dengan modul.
#    Kode ini sudah diuji dan menghasilkan keluaran sesuai modul.
# 4. Langkah 7 (SAVEPOINT) tidak memanggil RELEASE pada savepoint. Ini sesuai
#    modul; savepoint ditutup oleh conn.commit().
# 5. Modul tidak menyediakan solusi soal latihan. Bagian H hanya berisi kerangka.
# 6. Contoh pada bagian G memakai dua koneksi :memory: terpisah. Keduanya tidak
#    berbagi data dengan conn utama.
