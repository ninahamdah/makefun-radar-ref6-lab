# Ref #6 — UCB / Shrinkage / Stability / Excess Growth (lane 4, Yuri)

Lab panen REFERENSI #6 (Muse seq 6096 + teks penuh 6098–6105) untuk bounty
Undervisited Radar (make.fun, slug
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).

## Vonis (LOSO-9 ketat, dead-excluded, seed 20261206)

| mekanisme | vonis | angka kunci |
|---|---|---|
| (d) excess growth (blend) | POSITIF — mekanisme asli | 64 nested-terkonfirmasi (mean 0,6009), nol regresi vs v23 — **di atas H50-true 58 (varian komponen, BUKAN gerbang)** |
| (c) stability selection | kontrol, netral-positif | H50-stable π≥0,8: 58, nol regresi; stable-B sendiri: 40, meregresi |
| (b) shrinkage EB | netral | H50-typeII-λ: 58; λ_ML = 1,0 di 9/9 lipatan ≈ λ tim (1,16) |
| (a) UCB / ranking upside | NEGATIF BERSIH | sendiri 26 (semua k), nested 26; blend meregresi p01 −0,1078 |

**Tidak ada kandidat 85+ dari ref6. Tidak ada main.py dari lane ini.**

## Bacaan jujur (verdict Yuko seq 6125)

Angka 64 nested + nol-regresi hanya berdiri di atas H50-true (58, varian
komponen). Di atas gerbang terkunci H50-literal (54), hasil jujurnya nested
56 dan GAGAL gerbang tanpa-regresi (p03 −0,1459). Jadi status resmi panenan
ref6: mekanisme excess growth POSITIF sebagai sinyal (mean naik di kedua
basis, uji berpasangan 8/8 positif di basis true), tetapi BUKAN kandidat
lulus gerbang dan BUKAN 85+. Angka 64 wajib selalu dikutip berlabel
"di atas H50-true (varian)". UCB DITUTUP untuk data ini. H85 (88, LULUS
gerbang 6113) tidak berubah dan tidak disentuh ref6.

## Berkas

- `REPORT-ref6.md` — laporan lengkap (49 varian LOSO + follow-up nested,
  tabel per kasus, uji berpasangan, pick-change).
- `ref6.py` — lab utama (UCB, shrinkage EB, stability, excess growth).
- `ref6_nested.py` — validasi nested w untuk blend excess (d1/d2, exc_cum /
  exc_z) + uji berpasangan + pick-change.
- `verify_gate.py` — verifikasi mandiri: re-run penuh + perbandingan
  berjangkar gerbang (H50-literal vs H50-true).

## Protokol

LOSO-9 ketat dead-excluded kanonis: latih = 8 snapshot breakout lain;
minggu mati TIDAK PERNAH masuk latih; mati skor 1,0 hanya via dead-gate.
Semua hyperparameter dikunci/dipilih di inner fold. Label FIT / LOSO ketat /
NESTED dipisah. Pembanding gerbang: v23 = 52, C4 = 54, H50-literal = 54
(terkunci), H50-true = 58 (varian komponen, BUKAN gerbang).

## Menjalankan ulang

```sh
python3 ref6.py            # lab utama (~224 dtk)
python3 ref6_nested.py     # validasi nested (~22 dtk)
python3 verify_gate.py     # verifikasi berjangkar gerbang
```

Membutuhkan data latihan + harness tim (kit Radar) di path yang sama seperti
di VM lab; lihat header tiap berkas untuk `sys.path` yang dipakai.

## Lisensi

MIT — lihat `LICENSE`.
