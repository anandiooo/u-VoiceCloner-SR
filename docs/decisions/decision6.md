# Decision 6 — Menghidupkan GAN: hasil stabiliser dan rencana RaLSGAN

Iterasi ketujuh. Tujuan: setelah `decision5.md` membuktikan cabang adversarial **tidak berkontribusi**
(D saturasi: `D loss 0,0000`, `adv` terpaku `+0,5000` = plafon LSGAN), coba hidupkan lagi dengan
menstabilkan permainan D–G. Permintaan pemilik proyek: **tetap pakai GAN**.

---

## 1. Temuan metodologis: uji keseimbangan D tidak boleh pakai subset kecil

Sweep 800 ucapan (`--lr-d 5e-5`) dibatalkan karena hasilnya identik dengan baseline:

| run (800 utt, epoch 2) | D loss | adv (G) |
|---|---|---|
| U1 — tanpa stabiliser | 0,1435 | +0,4214 |
| D1 — `--lr-d 5e-5` | 0,1444 | +0,4203 |

Selisih 0,001 dB → tidak ada efek, karena **pada 800 ucapan D memang tidak pernah saturasi**
(D 0,0409 di akhir 6 epoch). Saturasi hanya muncul pada skala 12k × 2 epoch.

**Aturan untuk iterasi berikutnya:** pertanyaan tentang keseimbangan D/G wajib diuji pada skala data
penuh (≥6.000 langkah). Proxy kecil menghasilkan kesimpulan palsu "tidak berpengaruh".

## 2. Yang ditambahkan (commit `a95209d`)

| Flag | Fungsi |
|---|---|
| `--lr-d` | lr diskriminator terpisah (default = `--lr`) |
| `--r1` | zero-centred gradient penalty pada sampel real (butuh backward ekstra) |
| `--d-noise` | instance noise (std) pada real & fake sebelum D |
| (otomatis) | D tidak di-update bila `λ_adv = 0` **dan** `λ_fm = 0` → hemat ~30 % waktu pada run ablasi |

Smoke test lolos; default semua mati sehingga config lama tidak berubah.

## 3. Hasil uji 12k × 2 epoch (`checkpoints_it7\G12k`, `logs\it7_G12k.log`)

Config: `--lr-d 5e-5 --r1 1.0 --d-noise 0.1`, `λ_mel 10`, `λ_cep 5`, `λ_detail 2`, `d-every 1`,
seed 1234, 6.000 langkah, 0,6–0,8 steps/s (~2 jam).

| epoch | D loss | adv (G) | val MCD | baseline 12k (tanpa stabiliser) |
|---|---|---|---|---|
| 1 | 0,2710 | **+0,2644** | 37,389 | 37,795 dB / adv +0,4675 |
| 2 | 0,0348 | +0,4875 | 35,345 | **34,885 dB** / adv +0,4998 |

Kondisi akhir (`step 3000/3000`):

```
D 0.0010 (real 1.000  fake 0.002) | G adv 0.4977
```

### Vonis per klaim (ditetapkan sebelum run, tidak diubah setelah hasil)

| Klaim | Hasil | Status |
|---|---|---|
| Stabiliser menunda saturasi | adv ep1 **+0,2644** vs +0,4675 baseline | **berhasil** |
| GAN tetap hidup sepanjang run | akhir ep2 `real 1.000 / fake 0.002`, adv → 0,4977 | **gagal** |
| Tidak merugikan metrik | ep1 0,41 dB lebih baik, ep2 0,46 dB lebih buruk (≈ derau ±0,5) | **campur** |

**Diagnosis:** menaikkan dosis `--d-noise`/`--r1` hanya **menunda** saturasi. Penyebabnya struktural:
LSGAN memberi G gradien dari nilai absolut `D(fake)`; begitu D yakin, `0,5·(D(fake)−1)²` mendekati
konstanta dan gradiennya hilang. Bukan soal keseimbangan, tapi soal **bentuk loss**.

---

## 4. Rencana: ganti loss ke RaLSGAN (relativistic average LSGAN)

**Ide:** D menilai *selisih* skor real vs fake, bukan skor absolut. Karena target selalu bergerak
mengikuti lawan, gradien ke G tetap informatif walau D sangat konfiden — kelas loss yang memang
dirancang untuk kasus "D terlalu kuat".

```python
# rata-rata per sampel dalam batch
real_mean = d_real.mean()
fake_mean = d_fake.mean()

# D: mendorong real di atas rata-rata fake, dan fake di bawah rata-rata real
loss_d = 0.5 * ((d_real - fake_mean.detach() - 1.0) ** 2).mean() \
       + 0.5 * ((d_fake - real_mean.detach() + 1.0) ** 2).mean()

# G: kebalikannya
loss_g_adv = 0.5 * ((d_real.detach() - d_fake.mean() + 1.0) ** 2).mean() \
           + 0.5 * ((d_fake - d_real.detach().mean() - 1.0) ** 2).mean()
```

### 4.1 Langkah implementasi (berurutan, satu per satu)

| # | Aksi | Berkas | Selesai bila |
|---|---|---|---|
| **R1** | Tambah `--loss ralsgan` (pilihan: `lsgan`, `hinge`, `ralsgan`) + fungsi `adversarial_d_loss`/`adversarial_g_loss` varian relativistik | `train.py` (`adversarial_*_loss`, argumen `--loss`) | smoke test 2 langkah, loss finite, `real/fake` tidak divergen |
| **R2** | Uji 12k × 2 epoch (`--loss ralsgan --d-noise 0.1`, R1 mati dulu karena mahal) | — | adv tidak mentok 0,5 **dan** val MCD ep2 ≤ 34,885 |
| **R3** | Bila R2 lolos: 12k × 4 epoch penuh dengan konfigurasi pemenang | — | val MCD < 33,6 (mengalahkan kontrol tanpa GAN) |
| **R4** | Bila R2 gagal: naikkan `--d-noise` 0,2 lalu 0,3 (dosis), atau `--r1 10` dengan lazy regularization tiap 16 langkah | — | salah satu membuat adv < 0,45 sampai akhir |

### 4.2 Gerbang keputusan untuk hasil R2 (tetapkan sekarang)

| Hasil R2 | Tindakan |
|---|---|
| adv akhir **< 0,45** dan val MCD **≤ 34,885** | GAN hidup dan netral/positif → lanjut R3 (12k × 4 epoch, ~3,5 jam) |
| adv hidup tapi val MCD > 1 dB lebih buruk | adversarial merusak objektif ini → dokumentasikan, GAN dimatikan permanen, lanjut ke prioritas timbre (`λ_spk`) |
| adv kembali ≈ 0,5 | naikkan dosis (R4), atau hentikan: bukti cukup bahwa pada arsitektur ini GAN tidak bisa dipakai |

### 4.3 Biaya

| Tahap | Waktu CPU |
|---|---|
| R1 implementasi + smoke | ~20 menit |
| R2 uji 2 epoch | ~2 jam |
| R3 (hanya bila lolos) | ~3,5 jam |

---

## 5. Status model saat ini (perlu diketahui sebelum lanjut)

| Checkpoint | Val MCD | GAN-nya |
|---|---|---|
| `checkpoints_it6\C2` (12k, **tanpa** GAN, parsial 3/4 epoch) | **33,603 dB** | tidak ada |
| `checkpoints_12k\best.pt` (12k × 4 epoch) | 33,846 dB | ada, tapi saturasi |
| `checkpoints_it7\G12k\best.pt` (12k × 2 epoch + stabiliser) | 35,345 dB | hidup lalu saturasi |
| `checkpoints_it5\U1\best.pt` (800 utt) | 37,897 dB | hidup |

Artinya: **model terbaik saat ini justru dilatih tanpa GAN yang berfungsi.** Ini wajib dinyatakan
apa adanya di laporan kalau R2/R3 tidak berhasil.

## 6. Prioritas lain yang tetap menunggu (dari `decision5.md` §6)

1. **Timbre belum berpindah** — SECS 0,461 (target) vs 0,515 (sumber). Gerbang `decision4.md` §5.2
   yang masih gagal. Aksi: `--resume checkpoints_12k\latest.pt --lambda-spk 0.5`, 2 epoch (~1,7 jam).
2. **Voicing rusak** — voiced fraction 0,0116 vs 0,3218 asli; F0 tracker hanya melihat derau ~500 Hz.
3. **Pita 4–6 kHz berlebih** — 0,01844 vs 0,00536 asli (3,4×).

## 7. Catatan kejujuran

1. Perbandingan ep1/ep2 G12k vs baseline memakai 24 ucapan validasi; selisih <0,5 dB tidak bermakna.
   Yang dipakai sebagai bukti kegagalan adalah **logits** (`real 1.000 / fake 0.002`), bukan selisih MCD.
2. Run G12k hanya 2 epoch, jadi belum bisa dibandingkan langsung dengan model 4 epoch.
3. Kontrol C2 dihentikan pada epoch 3/4 karena arah pekerjaan berubah; angkanya parsial tetapi sudah
   melewati titik optimum (ep3 33,603).
