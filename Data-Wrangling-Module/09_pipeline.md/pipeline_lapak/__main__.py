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
