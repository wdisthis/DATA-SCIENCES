"""
MODUL 9 - MENYIMPAN IMAGE PADA DATABASE
Mata Kuliah : Teknologi Basis Data
Tools       : Python, MySQL/MariaDB (XAMPP), library mysql-connector-python,
              h5py, numpy, Pillow

File ini menggabungkan tiga cara menyimpan gambar:
  1. BLOB  : isi file gambar (bytes) disimpan langsung di dalam tabel MySQL.
  2. PATH  : hanya lokasi (path) file gambar yang disimpan di tabel MySQL.
  3. HDF5  : gambar disimpan di dalam file HDF5 (format file ilmiah), dengan
             struktur folder dipertahankan sebagai grup dan subgrup.

Cara menjalankan (ringkas):
  a. Nyalakan MySQL/MariaDB (di XAMPP: klik Start pada MySQL).
  b. Pasang library: pip install mysql-connector-python h5py numpy pillow
  c. Sesuaikan konfigurasi di bagian "KONFIGURASI" (user, password, path gambar).
  d. Jalankan: python m9.py

Daftar isi file:
  A. Konfigurasi
  B. Konsep dasar (baca dulu!)
  C. Koneksi dan pembuatan database
  D. Metode 1: BLOB
  E. Metode 2: PATH
  F. Metode 3: HDF5
  G. Program utama
"""

import io
import os

import h5py
import mysql.connector
import numpy as np
from PIL import Image


# ============================================================
# A. KONFIGURASI
# ============================================================
# Ubah bagian ini sesuai komputer Anda.

DB_HOST = "localhost"          # alamat server MySQL (XAMPP: localhost)
DB_USER = "root"               # user MySQL. Modul memakai "your_username"
DB_PASSWORD = ""               # password MySQL. XAMPP default: kosong
DB_NAME = "database_image"     # nama database (contoh dari modul)

# Path gambar. Modul menulis "/example.jpg" yaitu path dari folder akar
# (root) sistem. Biasanya file tidak ada di sana. Gunakan path ke file
# gambar yang ada di komputer Anda, misalnya "example.jpg" di folder yang
# sama dengan file ini, atau path lengkap seperti "C:/Users/Anda/foto.jpg".
IMAGE_PATH = "example.jpg"

# Folder untuk menyimpan hasil ambil gambar (agar tidak menimpa file lain).
OUTPUT_DIR = "hasil"

# File HDF5 untuk metode 3.
HDF5_PATH = "test.hdf5"

# File HDF5 khusus untuk metode 3c (struktur folder), dipisah agar tidak
# bercampur dengan dataset dari metode 3b.
STRUKTUR_PATH = "struktur.hdf5"

# Folder sumber untuk metode 3c (struktur folder). Lihat bagian F.
# Modul mengharapkan struktur: BASE_DIR/A/a/b.png, BASE_DIR/A/a/c.png, dst.
BASE_DIR = "dataset"

EKSTENSI_GAMBAR = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


# ============================================================
# B. KONSEP DASAR (baca dulu!)
# ============================================================
# Sebuah file gambar (misalnya example.jpg) sebenarnya hanyalah deretan byte.
# Ada tiga cara menyimpannya:
#
#   BLOB (Binary Large OBject)
#     - Seluruh byte file disalin ke dalam kolom tabel.
#     - Kelebihan: data gambar ikut dibackup bersama database.
#     - Kekurangan: database membesar; query terasa lebih berat.
#     - Tipe kolom: LONGBLOB (sampai sekitar 4 GB).
#
#   PATH (hanya lokasi)
#     - Hanya teks "lokasi file" yang disimpan di tabel, misalnya "/example.jpg".
#     - Kelebihan: database kecil dan ringan.
#     - Kekurangan: jika file gambar dipindah atau dihapus, data hilang.
#       Database dan file gambar harus dijaga bersama.
#     - Tipe kolom: VARCHAR (teks).
#
#   HDF5 (file terpisah)
#     - Gambar disimpan dalam satu file HDF5, bukan di database MySQL.
#     - HDF5 menyusun data seperti folder: "grup" (folder) berisi "dataset"
#       (data). Struktur folder gambar bisa dipertahankan.
#     - Kelebihan: cocok untuk banyak data numerik/ilmiah.
#     - Kekurangan: menyimpan array NumPy memakan ruang jauh lebih besar
#       daripada file JPG asli (lihat bagian F).
#
# Istilah penting pada kode:
#   - connection (koneksi): jalur ke database. Harus ditutup setelah dipakai.
#   - cursor: alat untuk menjalankan perintah SQL lewat koneksi.
#   - commit(): menyimpan perubahan secara permanen. Tanpa commit, INSERT
#     tidak tersimpan.
#   - %s: penanda parameter pada query. Nilai asli dikirim terpisah, aman
#     dari SQL injection.
#   - 'rb' / 'wb': buka file dalam mode biner (byte mentah, bukan teks).
#   - fetchone(): mengambil satu baris hasil query. Hasilnya tuple, sehingga
#     nilai pertama diambil dengan [0].


# ============================================================
# C. KONEKSI DAN PEMBUATAN DATABASE
# ============================================================

def koneksi_db(database=DB_NAME):
    """Membuka koneksi ke database MySQL.

    Parameter 'passwd' dan 'password' sama-sama diterima oleh
    mysql-connector. Modul memakai 'passwd'.
    """
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        passwd=DB_PASSWORD,
        database=database,
    )


def buat_database():
    """Membuat database DB_NAME jika belum ada.

    Modul meminta membuat database (lewat phpMyAdmin). Fungsi ini adalah
    alternatif dengan Python. Jika database sudah dibuat di phpMyAdmin,
    fungsi ini tidak melakukan apa-apa.
    """
    conn = mysql.connector.connect(
        host=DB_HOST, user=DB_USER, passwd=DB_PASSWORD
    )
    try:
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
        conn.commit()
        cur.close()
    finally:
        conn.close()


def buat_tabel(create_sql):
    """Membuat ulang tabel image_store dengan struktur yang diberikan.

    Tabel dihapus dulu (DROP) lalu dibuat lagi. Ini perlu karena metode BLOB
    dan PATH memakai nama tabel yang sama (image_store) tetapi tipe kolom
    image_data berbeda. Akibatnya, data dari metode sebelumnya hilang.
    Jalankan metode satu per satu dan sadari bahwa isi tabel akan ditimpa.
    """
    conn = koneksi_db()
    try:
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS image_store")
        cur.execute(create_sql)
        conn.commit()
        cur.close()
    finally:
        conn.close()


# ============================================================
# D. METODE 1: BLOB
# ============================================================
# Kode pembuatan tabel dari modul (image_data LONGBLOB).

CREATE_TABLE_BLOB = """
CREATE TABLE image_store (
    id INT AUTO_INCREMENT PRIMARY KEY,
    image_name VARCHAR(255) NOT NULL,
    image_data LONGBLOB NOT NULL
)
"""


def simpan_blob(path=IMAGE_PATH):
    """Menyimpan seluruh isi file gambar ke kolom image_data (LONGBLOB).

    Alur:
      1. Buka file dalam mode 'rb' dan baca semua byte-nya.
      2. Ambil nama file saja (contoh: 'example.jpg' dari '/example.jpg').
      3. INSERT nama dan byte tersebut ke tabel.
      4. commit() agar tersimpan permanen.
    """
    nama = os.path.basename(path)
    with open(path, "rb") as f:
        binary_data = f.read()

    conn = koneksi_db()
    try:
        cur = conn.cursor()
        query = "INSERT INTO image_store (image_name, image_data) VALUES (%s, %s)"
        cur.execute(query, (nama, binary_data))
        conn.commit()
        print("Image uploaded successfully.")
        cur.close()
    finally:
        conn.close()


def ambil_blob(nama, output_path):
    """Mengambil byte gambar dari database lalu menulisnya ke file baru.

    Alur:
      1. SELECT kolom image_data untuk nama file tertentu.
      2. fetchone()[0] mengambil byte-nya.
      3. Tulis byte tersebut ke output_path dengan mode 'wb'.
    """
    conn = koneksi_db()
    try:
        cur = conn.cursor()
        query = "SELECT image_data FROM image_store WHERE image_name = %s"
        cur.execute(query, (nama,))
        baris = cur.fetchone()
        cur.close()
    finally:
        conn.close()

    if baris is None:
        raise ValueError(f"Nama '{nama}' tidak ditemukan di tabel image_store.")

    image_data = baris[0]
    with open(output_path, "wb") as f:
        f.write(image_data)
    print("Image retrieved and written to file:", output_path)
    return output_path


# ============================================================
# E. METODE 2: PATH
# ============================================================
# Pada metode ini kolom image_data hanya berisi TEKS lokasi file.

CREATE_TABLE_PATH = """
CREATE TABLE image_store (
    id INT AUTO_INCREMENT PRIMARY KEY,
    image_name VARCHAR(255) NOT NULL,
    image_data VARCHAR(255) NOT NULL
)
"""


def simpan_path(path=IMAGE_PATH):
    """Menyimpan lokasi file (bukan isinya) ke kolom image_data.

    Catatan: file gambar tidak disalin ke database. Database hanya mencatat
    di mana file itu berada.
    """
    nama = os.path.basename(path)
    conn = koneksi_db()
    try:
        cur = conn.cursor()
        query = "INSERT INTO image_store (image_name, image_data) VALUES (%s, %s)"
        cur.execute(query, (nama, path))
        conn.commit()
        print("Image path uploaded successfully.")
        cur.close()
    finally:
        conn.close()


def ambil_path(nama):
    """Mengambil path dari database lalu memeriksa apakah file masih ada.

    Modul hanya mencetak path. Fungsi ini menambahkan pemeriksaan
    os.path.exists() agar terlihat apakah file masih ada di lokasi tersebut.
    """
    conn = koneksi_db()
    try:
        cur = conn.cursor()
        query = "SELECT image_data FROM image_store WHERE image_name = %s"
        cur.execute(query, (nama,))
        baris = cur.fetchone()
        cur.close()
    finally:
        conn.close()

    if baris is None:
        raise ValueError(f"Nama '{nama}' tidak ditemukan di tabel image_store.")

    path = baris[0]
    print("Image path retrieved:", path)
    if os.path.exists(path):
        print("File masih ada. Ukuran gambar:", Image.open(path).size)
    else:
        print("PERINGATAN: file tidak ditemukan. Path mungkin sudah berubah.")
    return path


# ============================================================
# F. METODE 3: HDF5
# ============================================================

def hdf5_cara_numpy(path=IMAGE_PATH, save_path="numpy.hdf5"):
    """Cara 1 dari modul: gambar dibaca sebagai array piksel NumPy.

    Hasilnya berupa nilai RGB setiap piksel (bukan file JPG). Ukuran HDF5
    menjadi jauh lebih besar daripada file aslinya. Modul memberi contoh:
    file gambar 23986 byte, file HDF5 434270 byte.
    """
    print("Ukuran gambar asli   :", os.path.getsize(path), "bytes")

    img_np = np.array(Image.open(path))  # array piksel, misalnya (tinggi, lebar, 3)
    with h5py.File(save_path, "a") as hf:
        if "default" in hf:  # hindari error saat dijalankan ulang
            del hf["default"]
        hf.create_dataset("default", data=img_np)

    print("Ukuran file HDF5     :", os.path.getsize(save_path), "bytes")


def hdf5_simpan_biner(path=IMAGE_PATH, save_path=HDF5_PATH, nama="default"):
    """Cara 2 dari modul: gambar disimpan sebagai byte mentah (kompak).

    Byte file dibaca lalu disimpan sebagai dataset. Hasilnya ukuran HDF5
    hampir sama dengan file gambar asli (modul: 26034 byte vs 23986 byte).

    Catatan: np.asarray(bytes) menghasilkan array bertipe fixed-length
    string (dtype |S...). Ini sudah cukup untuk menyimpan dan membaca ulang
    gambar. Alternatif yang lebih eksplisit: np.frombuffer(data, np.uint8).
    """
    print("Ukuran gambar asli   :", os.path.getsize(path), "bytes")

    with open(path, "rb") as img_f:
        binary_data = img_f.read()  # byte mentah file gambar
    binary_data_np = np.asarray(binary_data)

    with h5py.File(save_path, "a") as hf:
        if nama in hf:
            del hf[nama]
        hf.create_dataset(nama, data=binary_data_np)

    print("Ukuran file HDF5     :", os.path.getsize(save_path), "bytes")


def hdf5_baca_biner(save_path=HDF5_PATH, nama="default"):
    """Membaca dataset biner kembali menjadi gambar (Pillow).

    h5py mengembalikan dataset sebagai array NumPy. Dengan io.BytesIO(...),
    byte tersebut dibungkus seperti file, lalu Pillow membukanya.
    """
    with h5py.File(save_path, "r") as hf:
        data = np.array(hf[nama])

    img = Image.open(io.BytesIO(data))
    print("Keys         :", nama)
    print("image size   :", img.size)
    return img


# ----- Struktur folder ke grup dan subgrup -----

def daftar_isi_hdf5(save_path=HDF5_PATH):
    """Mengambil nama semua grup dan dataset dengan visititems().

    visititems(func) memanggil func(nama, obj) untuk setiap objek di dalam
    file, secara rekursif. nama berupa path relatif, misalnya 'A/a/b.png'.
    """
    datasets = []
    groups = []

    def func(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets.append(name)
        elif isinstance(obj, h5py.Group):
            groups.append(name)

    with h5py.File(save_path, "r") as hf:
        hf.visititems(func)
    return groups, datasets


def simpan_struktur(base_dir=BASE_DIR, save_path=HDF5_PATH):
    """Menyimpan semua gambar dari folder berlapis ke HDF5.

    Struktur folder dipertahankan:
      folder 'A'      -> grup 'A'
      folder 'A/a'    -> subgrup 'A/a'
      file 'b.png'    -> dataset 'A/a/b.png'

    Kode modul memakai os.listdir() dan hanya menangani dua tingkat. Versi
    ini memakai os.walk(), sehingga lebih aman dan bisa lebih dalam. Hanya
    file dengan ekstensi gambar yang disimpan. Ini mencegah file .hdf5 atau
    .py ikut masuk.
    """
    jumlah = 0
    with h5py.File(save_path, "a") as hf:
        for root, _dirs, files in os.walk(base_dir):
            rel = os.path.relpath(root, base_dir)
            # Grup untuk folder ini. Folder akar (".") adalah root file.
            if rel == ".":
                grp = hf
            else:
                grp = hf.require_group(rel.replace(os.sep, "/"))

            for nama_file in files:
                if not nama_file.lower().endswith(EKSTENSI_GAMBAR):
                    continue
                img_path = os.path.join(root, nama_file)
                with open(img_path, "rb") as img_f:
                    binary_data = img_f.read()
                binary_data_np = np.asarray(binary_data)
                if nama_file in grp:
                    del grp[nama_file]
                grp.create_dataset(nama_file, data=binary_data_np)
                jumlah += 1

    print(f"{jumlah} gambar disimpan ke {save_path}")
    return jumlah


def ambil_semua_gambar(save_path=HDF5_PATH, output_dir=OUTPUT_DIR):
    """Mengambil semua gambar dari HDF5 lalu menulisnya ke folder output.

    Langkah:
      1. visititems untuk mendapatkan semua path dataset.
      2. Untuk setiap dataset, baca byte-nya.
      3. Pillow membuka byte tersebut untuk memastikan gambar valid.
      4. Byte disimpan ke output_dir. Garis miring '/' di nama diganti '_'
         agar menjadi nama file yang valid.
    """
    os.makedirs(output_dir, exist_ok=True)
    _groups, datasets = daftar_isi_hdf5(save_path)

    hasil = []
    with h5py.File(save_path, "r") as hf:
        for nama in datasets:
            data = np.array(hf[nama])
            img = Image.open(io.BytesIO(data))
            print("image size:", nama, img.size)

            out_name = nama.replace("/", "_")
            out_path = os.path.join(output_dir, out_name)
            with open(out_path, "wb") as f:
                f.write(data.tobytes())
            hasil.append(out_path)
    return hasil


# ============================================================
# G. PROGRAM UTAMA
# ============================================================

def main():
    print("=== Persiapan database ===")
    buat_database()

    print("\n=== METODE 1: BLOB ===")
    buat_tabel(CREATE_TABLE_BLOB)
    simpan_blob(IMAGE_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ambil_blob(os.path.basename(IMAGE_PATH),
               os.path.join(OUTPUT_DIR, "retrieved_" + os.path.basename(IMAGE_PATH)))

    print("\n=== METODE 2: PATH ===")
    buat_tabel(CREATE_TABLE_PATH)
    simpan_path(IMAGE_PATH)
    ambil_path(os.path.basename(IMAGE_PATH))

    print("\n=== METODE 3: HDF5 ===")
    print("-- 3a. Cara numpy (ukuran besar) --")
    hdf5_cara_numpy(IMAGE_PATH, save_path="numpy.hdf5")
    print("-- 3b. Cara biner (ukuran kecil) --")
    hdf5_simpan_biner(IMAGE_PATH, save_path=HDF5_PATH)
    hdf5_baca_biner(HDF5_PATH)
    print("-- 3c. Struktur folder --")
    if os.path.isdir(BASE_DIR):
        simpan_struktur(BASE_DIR, save_path=STRUKTUR_PATH)
        groups, datasets = daftar_isi_hdf5(STRUKTUR_PATH)
        print("Grup     :", groups)
        print("Dataset  :", datasets)
        ambil_semua_gambar(STRUKTUR_PATH, os.path.join(OUTPUT_DIR, "struktur"))
    else:
        print(f"Folder '{BASE_DIR}' tidak ada. Lewati langkah 3c.")


if __name__ == "__main__":
    main()


# ============================================================
# CATATAN UNTUK MAHASISWA
# ============================================================
# 1. Jika muncul error "Access denied": periksa DB_USER dan DB_PASSWORD.
#    Di XAMPP, user default 'root' dengan password kosong.
# 2. Jika muncul error "Table already exists" atau kolom tidak cocok: pastikan
#    metode dijalankan lewat main(). Tabel akan di-DROP sebelum dibuat ulang.
# 3. Jika muncul error "Unknown database": buat database database_image lewat
#    phpMyAdmin, atau biarkan buat_database() membuatnya.
# 4. Jika muncul error "name already exists" pada HDF5: dataset dengan nama
#    yang sama sudah ada. Kode sudah menghapusnya dulu (del) sebelum dibuat.
# 5. Jika Image.open gagal pada HDF5: pastikan file yang disimpan benar-benar
#    gambar (bukan teks). Cek ekstensi dan isi file.
# 6. Tipe kolom LONGBLOB dapat menampung gambar sangat besar. Jika menggunakan
#    tipe BLOB biasa, batas ukurannya lebih kecil (sekitar 64 KB).
# 7. Ukuran file HDF5 metode 3a (numpy) bisa jauh lebih besar daripada file
#    asli. Ini normal karena array piksel tidak dikompresi. Perbedaan ini yang
#    membuat metode 3b (byte mentah) lebih hemat ruang.
# 8. Metode PATH menyimpan lokasi file. Jika file dipindah, PATH tidak lagi
#    menunjuk ke gambar yang benar.
