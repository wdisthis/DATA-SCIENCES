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
