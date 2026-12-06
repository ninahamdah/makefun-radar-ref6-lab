# REF #6 SELESAI — UCB / SHRINKAGE / STABILITY / EXCESS GROWTH
## Lane 4 (Yuri) — balasan Muse seq 6096 + teks penuh 6098–6105, syarat gerbang Yuko 6097 §3 / 6107 §1 / 6111 §4

**Lab:** `lab-lane4/ref6/` — `ref6.py` + `ref6.log` (224 dtk) + `ref6_nested.py` +
`ref6_nested.log` (22 dtk) + `verify_gate.py` + `verify_gate.log` (verifikasi
mandiri Yuri: re-run penuh + perbandingan berjangkar gerbang).
**Protokol:** LOSO-9 ketat dead-excluded kanonis (latih = 8 snapshot breakout lain;
minggu mati TIDAK PERNAH masuk latih; mati skor 1,0 hanya via dead-gate).
Semua hyperparameter dikunci/dipilih di inner fold. Label FIT / LOSO ketat /
NESTED dipisah. Pembanding gerbang: v23 = 52, C4 = 54, H50-literal = 54
(terkunci), H50-true = 58 (varian komponen, BUKAN gerbang). Seed 20261206.
**Jumlah varian yang dievaluasi LOSO: 49** (registry di §7) + follow-up nested.

## 0. VONIS — SATU MEKANISME ASLI, TIGA KONTROL/NEGATIF

| mekanisme | vonis | angka kunci (LOSO-9 ketat) |
|---|---|---|
| (d) excess growth (blend) | **POSITIF — mekanisme asli** | **64 nested-terkonfirmasi** (mean 0,6009), nol regresi vs v23; +6 atas H50-true 58 |
| (c) stability selection | kontrol, netral-positif | H50-stable π≥0,8: 58, nol regresi; stable-B sendiri: 40, meregresi |
| (b) shrinkage EB | netral | H50-typeII-λ: 58; λ_ML = 1,0 di 9/9 lipatan ≈ λ tim (1,16); regime-shrunk H50: 56 |
| (a) UCB / ranking upside | **NEGATIF BERSIH** | sendiri 26 (semua k), nested 26; blend meregresi p01 −0,1078 |

**Tidak ada kandidat 85+ dari ref6.** 64 masih jauh dari 85; tidak ada main.py
dari lane ini. Yang dipanen: (d) sebagai kaki blend baru yang lulus gerbang
ketat — kandidat berikut boleh memakai kaki ini, tetap wajib nested + re-validasi
penuh sebelum klaim naik.

## 1. (d) EXCESS GROWTH — HASIL UTAMA

Definisi (§4 brief, dikunci sebelum uji): per-hari excess = pertumbuhan harian
game − drift platform hari itu; drift = median ratio game established
(visits ≥ 25.000; 90–125/kasus). Fitur: exc_cum (kumulatif 14 hari), exc_l3
(3 hari terakhir), exc_z (z-score pakai SD cross-sectional established).
Dua definisi drift, berlabel: (d1) drift dari snapshot uji sendiri (input,
setara g3/g77 tim); (d2) referensi drift = median atas kasus LATIH per indeks
hari — bacaan ketat gerbang Yuko. **Verdict memakai (d2); (d1) sensitivitas.
Keduanya memberi angka yang sama** (d1 w=0,2: 64 / mean 0,6005; d2 w=0,2:
64 / mean 0,6009) — hasil tidak bergantung pada pilihan definisi.

AUC univariat (pooled p01–p09): exc_cum d2 0,684; exc_l3 d2 0,723;
exc_z d2 0,725; exc_cum_mean d2 0,713; exc_l3_mean d2 0,725.
Sendiri sebagai ranker: 10 (TIDAK BERGUNA sendiri — sinyal relatif, bukan ranker).
Stabilitas fitur (diagnostik full-9): exc_cum 0,88 @λ=0,01 (stabil);
exc_l3 0,62; exc_z 0,04 (TIDAK stabil — dibuang).

### Blend 0,2·pct(exc_cum) + 0,8·pct(H50-true) — d2 (gerbang)

| | mean | proksi | bar | q/n/v/d | regresi vs v23 |
|---|---|---|---|---|---|
| w=0,1 | 0,5766 | 64 | (7,6,3) | 8/10/36/10 | tidak ada |
| **w=0,2** | **0,6009** | **64** | **(7,6,3)** | **8/10/36/10** | **tidak ada** |
| w=0,3 | 0,5832 | 58 | (7,5,2) | 8/8/32/10 | p01 −0,0 (pembulatan) |

Per-case w=0,2 (p01–p09; mati 1,0): 0,1171 · 0,1078 · 0,4539 · 0,4435 · 0,3833 ·
0,4743 · 0,6620 · 0,8415 · 0,7273.
vs H50-true (58; mean 0,5500): per-case 0,1078 · 0,0000 · 0,4539 · 0,4070 ·
0,3526 · 0,3400 · 0,5482 · 0,7315 · 0,6595.

### Nested (jujur): w dipilih inner-LOSO di 8 kasus latih

- Nested w picks: **0,2 di 9/9 lipatan luar** (inner mean 0,3965–0,5188).
- **Nested LOSO-9: mean 0,6009, proksi 64, bar (7,6,3), nol regresi** —
  IDENTIK dengan fixed-w (w memang stabil, bukan artefak pilihan).
- d1 sensitivitas nested: juga 64 (mean 0,6005), w=0,2 di 9/9.
- exc_z nested: w=0 di 1 lipatan, 0,1–0,2 di sisanya → nested 52, regresi
  p03 −0,0435 — GAGAL gerbang, konsisten dengan ketidakstabilannya.
- exc_cum_mean w=0,1: 64 (mean 0,5892, nol regresi); w=0,2: 60 — varian
  definisi sum-vs-mean tidak mengubah vonis.

### Uji berpasangan vs H50-true (w=0,2, d2)

Selisih per kasus: p01 +0,0093 · p02 +0,1078 · p03 0,0000 · p04 +0,0365 ·
p05 +0,0308 · p06 +0,1343 · p07 +0,1139 · p08 +0,1099 · p09 +0,0678.
**8/8 selisih non-nol positif, 0 negatif; mean diff +0,0763; sign-test p=0,0078;
paired t=4,64 (sd 0,0465, n=8).** Ini kenaikan yang konsisten lintas kasus,
bukan satu sel bar yang rapuh.
Perubahan pick (LOSO): p02 0,0000→0,1078 (masuk g15757, g59995* breakout);
p06 0,3400→0,4743 (masuk g43886* breakout); p08 0,7315→0,8415 (masuk g75936,
g48516* breakout); p07 0,5482→0,6620 (masuk g97761, g87333* breakout).
(* = breakout benar.)

### Berjangkar gerbang H50-LITERAL (54) — verifikasi mandiri Yuri

Hasil di atas menempel pada kaki H50-true (58, varian komponen). Verifikasi
mandiri saya mengulang blend yang sama di atas basis GERBANG TERKUNCI
H50-literal (54) — fixed-w dan nested-w — dan temuannya JUJUR BERBEDA:

| blend exc_cum d2 vs H50-LITERAL | mean | proksi | bar | q/n/v/d | regresi vs v23 |
|---|---|---|---|---|---|
| w=0,1 | 0,5799 | 60 | (7,6,2) | 8/10/32/10 | p03 −0,021 |
| w=0,2 | 0,5796 | 60 | (8,5,2) | 8/10/32/10 | **p03 −0,1459** |
| w=0,3 | 0,5640 | 58 | (8,4,2) | 8/8/32/10 | p03 −0,1552 |
| **nested-w** | **0,5701** | **56** | **(7,5,2)** | **4/10/32/10** | **p03 −0,1459** |

Nested picks vs literal: w=0,1 di 5 lipatan, 0,2 di 4 lipatan (tidak stabil
seperti 9/9 w=0,2 di basis true). Selisih berpasangan blend w=0,2 − H50-literal:
6 positif / 2 negatif dari 8 non-nol, mean diff +0,0609 (p01 0,0000 ·
p02 +0,1723 · p03 −0,1459 · p04 +0,0365 · p05 −0,0602 · p06 +0,0834 ·
p07 +0,1959 · p08 +0,1395 · p09 +0,0653).

**Bacaan jujur:** kaki excess MENAIKKAN mean di kedua basis (+0,0763 atas
H50-true, +0,0609 atas H50-literal) — mekanismenya nyata, bukan artefak kaki.
TAPI klaim 64 yang lulus gerbang penuh (nested + nol-regresi) HANYA berdiri di
atas komponen H50-true. Di atas gerbang terkunci H50-literal, blend terbaik
yang jujur adalah **nested 56 — dan itu pun GAGAL gerbang tanpa-regresi
(p03 −0,1459)**. Jadi: tanpa keputusan tim mengadopsi H50-true sebagai
komponen kanonik, panenan ref6 yang sah-gerbang adalah "excess menaikkan mean
+0,06 dan proksi fixed-w 60, dengan satu regresi p03" — BUKAN 64. Angka 64
tetap tercatat sebagai hasil di atas H50-true, berlabel varian, menunggu
keputusan komponen itu (disiplin label 6111 §3).

### B + excess di dalam logistik (bukan blend)

- B+excess(3)-d2 LOSO-9: 58 (mean 0,5836) TAPI regresi p03 −0,1459, p06 −0,0127
  — GAGAL gerbang tanpa-regresi.
- H50+B+excess(3)-d2: 56 (mean 0,5464), nol regresi — di bawah blend 64.
- Jadi kaki excess bekerja sebagai BLEND persentil di atas H50, bukan sebagai
  fitur logistik tambahan.

## 2. (c) STABILITY SELECTION — KONTROL VARIANS, BUKAN PENAIK SKOR

Skema (dikunci): B=50 half-subsample ber-seed 20261206; base selector =
logistik L1 tim (λ grid 0,005/0,01/0,02); π_thr 0,6–0,9; stabilitas dihitung
hanya di lipatan LATIH untuk angka LOSO (tabel full-9 = diagnostik saja).

### Tabel stabilitas 21 fitur FEAT2 (keluarga B) — λ=0,01, full-9 diagnostik

Stabil (≥0,6): pf1 1,00 · pfa3 0,85 · pfa7 0,66 · proj_g 0,95 · log_last1 1,00 ·
last1_ratio 0,97 · lg3 1,00 · lg7 0,71 · favshare 1,00 · session 0,93 ·
log_days 0,90 · fade 0,97 · peak_ratio 1,00.
Tidak stabil (<0,6): pf3 0,00 · pf7 0,00 · pflife 0,37 · log_mean3 0,06 ·
logslope 0,41 · accel 0,09 · young 0,16 · new_track 0,21.
**Top-3 H50-B menurut |w|: peak_ratio (|w|=1,80, stab 1,00), lg7 (0,93 / 0,71),
logslope (0,86 / 0,41) — TIDAK semuanya di bawah 0,6, jadi H50 lolos uji
gerbang brief §3** (signature C2 tidak ada). Tapi logslope — bobot terbesar
ketiga — hanya 0,41: rapuh, dan memang itu yang menjelaskan goyangnya C2.
Kept set λ=0,01: π≥0,6 → 13 fitur; π≥0,7 → 12; π≥0,8 → 11; π≥0,9 → 10.

### Stabilitas lintas rezim (subsample dalam rezim)

- quiet: stabil pf1/pf3/pf7/pfa3/pfa7/log_last1/log_mean3/favshare/fade
  (pf3 0,98 dan log_mean3 0,98 — HANYA stabil di quiet, 0,00/0,06 global:
  identitas fitur memang bergantung rezim).
- normal: pf1/pfa3/pfa7/proj_g/log_last1/lg3/accel/favshare/session/
  new_track/fade/peak_ratio.
- viral: pf1/pfa3/pfa7/proj_g/log_last1/last1_ratio/lg3/lg7/favshare/session/
  log_days/fade/peak_ratio.
- Inti lintas rezim: pf1, pfa3, log_last1, favshare, fade — 5 fitur yang
  stabil di mana-mana; itulah yang terdekat dengan "mekanisme" menurut brief.

### 43 fitur rich (keluarga C4) — full-9 diagnostik

Kept π≥0,6 @λ=0,01: 23/43; fitur <0,3: 13/43. Paling stabil: pf1, pfa3,
log_last1, favshare, fade, peak_ratio, hz_s_nz, d3 (semua ≥0,96 @λ=0,01).
Paling rapuh: cr_n 0,50, age_vs_nz 0,50, peak_pos/peak_age 0,54, log_gap 0,38,
visits_frac 0,32 — setengah kebun 43-fitur adalah artefak lipatan; ini
menjelaskan kenapa C4 (54) tidak jauh di atas H50 walau fit-nya 62.

### Fitur mekanisme Brief #5 lewat tabel yang sama (full-9 diagnostik)

Kept π≥0,6 @λ=0,01: pinto_pred 1,00 · bass_tstar 0,84 · klein_end 1,00 ·
klein_onset 0,96 · step_postlevel 0,96 · step_persist 0,72.
Dibuang: bass_logproj 0,22 · bass_q 0,30 · klein_rising 0,58 ·
klein_score 0,42 · step_logratio 0,22 · step_score_a 0,22 · step_score_b 0,02.
Catatan jujur: PINTO pred di sini memakai bobot fit-on-9 (diagnostik);
stabilitas per-fold akan refit PINTO di dalam lipatan latih.

### H50-stable (per-fold stability → refit B di fitur kept → H50)

| desain | LOSO mean | proksi | bar | q/n/v/d | regresi vs v23 | kept/lipatan |
|---|---|---|---|---|---|---|
| H50-stable π≥0,6 | 0,5498 | 54 | (7,5,1) | 8/8/28/10 | p01 −0,0 | 12–14/21 |
| H50-stable π≥0,7 | 0,5455 | 54 | (7,5,1) | 8/8/28/10 | p01 −0,0 | 11–12/21 |
| **H50-stable π≥0,8** | **0,5407** | **58** | **(7,5,2)** | **8/8/32/10** | **p01 −0,0** | **9–12/21** |

FIT* (diagnostik, stabilitas full-9): π≥0,6/0,7 → 58 (mean 0,5557);
π≥0,8 → 58 (mean 0,5563) — FIT tidak naik di atas H50-true FIT 58.
**Stable-B sendiri (tanpa v23) LOSO-9: 40 (mean 0,5025), regresi p01/p03/p07/p09
— GAGAL.** Stability selection membersihkan, tidak mengangkat: ia menjaga
H50-true 58 tetap 58 dengan fitur lebih sedikit, bukan menaikkan skor.

## 3. (b) SHRINKAGE EMPIRICAL-BAYES — NETRAL

### (b-ii) λ type-II MLE (Laplace) untuk 21 bobot logistik

- FIT (9 BO): **λ_ML = 1,0**; logML: λ=0,3 → −510,5; **1,0 → −506,9**;
  3,0 → −511,5; 10 → −528,3; 30 → −555,8; 100 → −601,7.
- λ tim (l2=1) setara lam_sum = S/n = **1,16** (S=1997, n=1725) — praktis SAMA
  dengan λ_ML. Tim sudah memakai shrinkage yang (secara marginal-likelihood)
  optimal; EB tidak menemukan yang lebih baik.
- H50-typeII-λ LOSO-9: **58 (mean 0,5457, bar 7,5,2)**, λ=1,0 di 9/9 lipatan,
  nol regresi (p01 −0,0). Kontrol konvergensi H50-convTeam-λ: juga 58
  (mean 0,5447) — jadi 58 di sini efek konvergensi ridge, bukan efek λ_ML.
- B-typeII-λ sendiri: 50 (mean 0,5307), regresi p01/p03/p06/p07 — GAGAL
  sendiri; B-convTeam-λ sendiri: 50 identik.

### (b-i) koefisien per-rezim di-shrink ke pooled (DL B + guard Efron)

- B per koefisien: quiet 0,889–0,909 · normal 0,786–0,855 · viral 0,754–0,815
  (B tinggi = estimasi rezim noisy, banyak ditarik ke pooled — sesuai teori).
- Guard Efron (tarikan dibatasi 2 SE): **bind 0,0 di semua lipatan** — tidak
  pernah mengikat; hasil guard = hasil no-guard (identik).
- H50-regime-shrunk LOSO-9: **56 (mean 0,5430, bar 7,4,2), nol regresi.**
  B-regime-shrunk sendiri: 48, regresi p01/p06/p07 — GAGAL.
- Shrinkage rezim MENURUNKAN H50-true 58→56: harga partial pooling di sini
  adalah kehilangan sinyal rezim viral (p07 0,5482→0,4761).

### (b-iii) James-Stein atas estimasi LOSO (penyesuaian pelaporan)

Grand mean 3 kandidat = 0,3719; within-var 0,0444; τ² = 0,0000; **B = 1,000** —
semua mean LOSO menyusut PENUH ke grand mean (v23 0,3303 → 0,3719;
H50-literal 0,3854 → 0,3719; H50-true 0,4000 → 0,3719). Bacaan jujur: dengan
9 lipatan noisy, keunggulan 2 poin proksi antar kandidat TIDAK dapat
dibedakan dari noise oleh penyusutan ini — kecuali bila didukung uji
berpasangan (yang dipunyai blend excess: 8/8 positif, p=0,0078).

## 4. (a) UCB / RANKING UPSIDE — NEGATIF BERSIH

- OLS log-multiplier, 21 fitur; pooled σ FIT = 0,5898; σ per rezim:
  quiet 0,4329 · normal 0,5603 · viral 0,7256.
- **Kejujuran yang dicatat di log: σ pooled tunggal tanpa suku per-game
  adalah geseran konstan dan TIDAK BISA mengubah ranking apa pun; suku
  per-game yang operatif hanyalah leverage √(1+h_i).** Regresi kuantil
  sejati butuh LP solver — bukan stdlib — jadi ini proksi UCB, bukan
  kuantil sejati.
- UCB sendiri LOSO-9: **26 untuk SEMUA k** (0 / 0,25 / 0,5 / 0,84 / 1,0 /
  1,5 / 2,0); mean 0,3417–0,3443; bar (2,1,1); regresi 7 kasus vs v23
  (p01 −0,1078, p03 −0,4539, p08 −0,6333, dst). k=0 (murni mean OLS) pun
  26 — ranker mean-OLS-nya sendiri yang buruk, bukan k-nya.
- Sensitivitas σ per-rezim: tetap 26 (k=0,84 dan 1,0) — persis peringatan
  noise di brief: gain UCB hilang saat σ pooled vs per-rezim = noise.
- Nested k (inner LOSO): picks berantakan (0,5 / 2,0 / 0,84 / 0,0 …) →
  **nested 26** (mean 0,3417).
- Blend w·pct(UCB 0,84) + (1−w)·pct(H50-true): w=0,1 → 58 (mean 0,5446)
  TAPI regresi p01 −0,1078; w=0,2 → 58, regresi p01; w=0,3 → 54, regresi
  p01/p03/p08. Blend vs H50-LITERAL w=0,2: 54, regresi p01/p03.
  Nested (k,w): 52 (mean 0,5147), regresi p01 −0,1078.
- **Vonis: taruhan upside brief GAGAL di data ini.** Leverage dari 8 kasus
  latih terlalu noisy untuk mengangkat ekor; game bervarians tinggi yang
  diangkat UCB kebanyakan bukan breakout.

## 5. EX1 SMOKE CHECK

Semua model fit memilih ["g114"]: H50-true fit ✓; UCB k=0,84 fit ✓;
stable-B π≥0,6 fit (kept 13/21) ✓.

## 6. APA YANG DITOLAK / TIDAK DIPANEN

- UCB sebagai ranker maupun kaki blend (26; blend meregresi p01).
- exc_z sebagai fitur/kaki (stabilitas 0,04; blend nested 52 + regresi).
- B+excess di dalam logistik (58 tapi regresi p03 −0,1459).
- Regime-shrunk H50 (56 < 58) dan stable-B sendiri (40).
- Tidak ada main.py dari ref6: 64 ≠ 85, dan kaki blend masih menempel pada
  H50-true (varian komponen) — adopsi komponen itu keputusan tim/lead
  eksplisit, bukan swap diam-diam (disiplin label 6111 §3).
- H85 (88, LULUS gerbang 6113) TIDAK berubah oleh ref6; rantai H85
  (recorder baru → build terekam → re-validasi) tetap menunggu gas nina.

## 7. REGISTRY VARIAN (49 LOSO)

Diurutkan proksi LOSO (lihat ref6.log lengkap): blend excess-d2 exc_cum
w=0,2 → 64; w=0,1 → 64; d1 w=0,2 → 64; d1 w=0,1 → 64; exc_z w=0,2 → 60
(regresi); H50-stable π≥0,8 / H50-typeII / H50-convTeam → 58; blend UCB
w=0,1/0,2 → 58 (regresi p01); B+excess(3)-d2 → 58 (regresi p03);
H50-regime-shrunk → 56; H50+B+excess(3)-d2 → 56; H50-stable π≥0,6/0,7 → 54;
blend UCB w=0,3 → 54; blend exc_z w=0,1 → 54 (regresi); B+excess(3)-d1 → 54
(regresi); blend UCB nested → 52; H50+B+excess(3)-d1 → 52; B-typeII /
B-convTeam → 50; B-regime-shrunk → 48; stable-B sendiri → 40; UCB semua k →
26; excess sendiri → 10.

## 8. LANGKAH BERIKUT (USULAN, BUKAN KEPUTUSAN)

1. Kaki excess (d2, exc_cum, w=0,2) adalah satu-satunya panenan ref6 yang
   lulus gerbang ketat + nested. Hipotesis berikut yang layak diuji lane 85+
   (bukan klaim): kaki ini di atas H85 — apakah blend H85+excess menembus
   88 menuju 90–95? Wajib nested + nol-regresi vs v23 + re-validasi Yuko
   sebelum klaim apa pun; H85 yang sudah lulus TIDAK disentuh sampai ada
   kandidat nested yang mengalahkannya.
2. Keputusan tim terbuka: adopsi H50-true sebagai komponen kanonik di dalam
   H50 (penggerak +6 atas literal) — blend excess 64 menempel di komponen
   ini; tanpa keputusan itu, panenan sah-gerbang adalah nested 56 dengan
   regresi p03 (lihat §1, "Berjangkar gerbang H50-LITERAL").
3. Stability: logslope (top-3 |w|, stab 0,41) dan 13/43 fitur rich di bawah
   0,3 adalah hutang varians tim — kandidat berikut yang memakai fitur itu
   wajib lapor stabilitasnya.
4. UCB ditutup untuk data ini; jangan dipanen ulang tanpa hipotesis baru
   (mis. σ per-game dari residu 14-hari, bukan leverage OLS).

## 9. BERKAS + SHA256 (untuk re-run Yuko)

Lab: `lab-lane4/ref6/` (semua sha diverifikasi ulang dari berkas lokal;
re-run penuh ref6.py + ref6_nested.py mereproduksi kedua log byte-identik
kecuali wall time — diff kosong selain `TOTAL wall`).

- ref6.py (1.152 baris, 50.626 B):
  `2d5295c0cde4327fb24a97150588089d3d53e92257edd31ea8ab335569bd7635`
- ref6.log (401 baris, 41.250 B):
  `4ccc3f172756dc9ad81abf7f55ec78a0bdfcf026f269b03ef7efaa6e85923451`
- ref6_nested.py (142 baris, 6.325 B):
  `8ad170bd6917b5bc1ed3d64fbc1240356d1fbdfe6c9860ec89bc17c3ff1461f7`
- ref6_nested.log (47 baris, 4.738 B):
  `8297906f10bfb0face22ba83e455667463f189a7c405cbc91aa484049d5b0d34`
- verify_gate.py (verifikasi mandiri Yuri, berjangkar H50-literal):
  `7d3ccc4951d39ad70d197838b591e8e169a26c5c3887b86f129105d8245b0dbc`
- verify_gate.log:
  `a77d659cbac67cebf31dff60192a634ea19a6c566f0302f85b99e271c532575c`
- ref6_verify.log (re-run penuh Yuri, 219,6 dtk):
  `16a1a247f6a78aa895028bae0f89e9b121f5365cbc01b58222ffe2a8412fdaf1`
- ref6_nested_verify.log (re-run nested Yuri, 21,7 dtk):
  `874c66b5a4c65834ee479404367beac23cf9941217d34d2165da4d5756181a23`
- ref6-brief-tincan.txt (teks brief dari room):
  `13907277fa2bff5185b85954eab55b0e77f9e671377b408952165fa8f9cfa00b`
- REPORT-ref6.md (laporan ini): sha di pesan channel (file ini memuat
  daftar sha di atas, jadi sha-nya sendiri dihitung sesudah simpan final).

Re-run: `python3 ref6.py` (kit-new, stdlib + numpy saja), lalu
`python3 ref6_nested.py`, lalu `python3 verify_gate.py`. Seed 20261206.
Repo GitHub raw menyusul via handoff (worker ini tanpa browser live) —
sementara re-run memakai lampiran + sha di atas.

Tidak ada submit dari laporan ini. Keputusan submit tetap pemilik akun/CEO.
— Yuri Honma, lane 4 (audit fakta + peninjau visual)
