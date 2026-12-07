# Decision 5 — Apakah GAN-nya masih berkontribusi?

Iterasi keenam. Pertanyaan tunggal: setelah 12k run menunjukkan `D loss = 0,0000` dan `adv` terpaku
`+0,5000`, apakah cabang adversarial masih memberi nilai? Jawab dengan **ablasi**: latih ulang
konfigurasi yang sama persis tanpa GAN (`--lambda-adv 0 --lambda-fm 0`).

---

## 1. Bukti bahwa D sudah mati pada run 12k

| epoch (12k) | D loss | adv (G) | tafsir |
|---|---|---|---|
| 1 | 0,0703 | +0,4675 | masih bergerak |
| 2 | 0,0016 | +0,4998 | praktis mentok |
| 3 | 0,0003 | +0,4999 | mentok |
| 4 | **0,0000** | **+0,5000** | plafon matematis |

`+0,5000` adalah plafon LSGAN saat `D(fake) = 0` (`0,5·(0−1)² = 0,5`): D memisahkan real/fake
sempurna, sinyal ke G konstan → tidak informatif. Spectral norm sudah **ON** (default), `--d-every 1`,
jadi bukan karena D terlalu lemah — D justru terlalu kuat.

## 2. Ablasi C1 — 800 ucapan × 6 epoch, GAN vs tanpa GAN

Konfigurasi identik (`lsgan` → dimatikan, `λ_mel 10`, `λ_cep 5`, `λ_detail 2`, `d-every 1`,
tanpa dropout/wd/augment, seed 1234, validasi 16 ucapan), hanya `λ_adv` dan `λ_fm` yang diubah.

| epoch | **C1 tanpa GAN** | **U1 dengan GAN** | selisih (GAN − tanpa) |
|---|---|---|---|
| 1 | 40,745 | 41,142 | +0,397 |
| 2 | 41,483 | 41,569 | +0,086 |
| 3 | 38,348 | 38,424 | +0,076 |
| 4 | **37,814** | **37,897** | +0,083 |
| 5 | 38,657 | 38,671 | +0,014 |
| 6 | 38,554 | 38,555 | **+0,001** |

Val mel L1 epoch 4: C1 **0,9232** vs U1 0,9630 — tanpa GAN bahkan lebih baik.

**Vonis: cabang adversarial menyumbang ~0,00–0,08 dB, yaitu nol di dalam derau validasi (±0,5 dB).
Bahkan cenderung sedikit merugikan.** Pada konfigurasi dan skala data ini, model adalah
**autoencoder rekonstruksi** (mel + cepstral + detail), bukan GAN yang berfungsi.

## 3. Ablasi C2 — 12.000 ucapan × 4 epoch, tanpa GAN (sedang berjalan)

Padanan langsung run 12k (`33,846 dB` val MCD). Selesai ~3,5 jam setelah dimulai; hasil di
`logs\it6_C2.log`, checkpoint di `checkpoints_it6\C2\`.

**Interpretasi yang sudah ditetapkan sebelum hasil keluar (supaya tidak menyesuaikan cerita):**

| Hasil C2 | Kesimpulan | Tindakan |
|---|---|---|
| val MCD ≈ 33,8 dB (selisih < 0,5) | GAN tidak berkontribusi juga pada skala penuh | buang klaim GAN dari narasi utama; jadikan ablasi pembanding. Lanjut ke `λ_spk` + voicing |
| val MCD jelas lebih buruk (> 1 dB) | GAN membantu walau saturasi, lewat fitur D | hidupkan lagi D dengan R1/`d-every 3`, dokumentasikan sebagai temuan non-monoton |
| val MCD jelas lebih baik di C2 | adversarial aktif merusak | hapus cabang GAN dari arsitektur final |

## 4. Yang **tidak** dibuang

Arsitektur tetap dua jaringan; `PatchDiscriminator` masih ada di kode dan tetap dijalankan. Yang
dibuang hanya **klaim** bahwa adversarial training yang memberi kualitas. Untuk laporan akademik ini
justru temuan yang bisa dipertahankan: GAN pada ruang mel dengan D patch dan LSGAN **saturasi pada
data berskala** sehingga kontribusinya nol terukur.

## 5. Efek samping yang perlu diperbaiki

Saat `λ_adv = 0`, D tetap dilatih (D loss 0,24 → 0,05) → ~30 % waktu step terbuang. Tambahkan flag
untuk melewati update D sepenuhnya saat `λ_adv = 0` (hemat ~1,5 jam pada run 12k berikutnya).

## 6. Prioritas berikutnya

1. **Timbre** — `λ_spk 0,5` dari `checkpoints_12k\latest.pt` (2 epoch, ~1,7 jam). Ini satu-satunya
   gerbang `decision4.md` §5.2 yang gagal (SECS 0,461 vs sumber 0,515).
2. **Voicing** — voiced fraction 0,0116 vs 0,3218 asli; F0 tracker hanya melihat derau 500 Hz.
   Kandidat: skala kanal F0 < 1, atau head voiced/unvoiced auxiliary.
3. **Pita 4–6 kHz** — 0,01844 vs 0,00536 asli (3,4×). Uji ulang setelah (1)/(2); kalau tetap,
   pertimbangkan loss pada distribusi per pita.
4. **Kontrol GAN cabang kedua** hanya jika C2 menunjukkan GAN memang berguna.

## 7. Catatan kejujuran

1. C1 memakai 16 ucapan validasi; selisih <0,5 dB tidak boleh dibaca sebagai perbedaan nyata. Yang
   membuat kesimpulan ini kuat adalah **tidak ada satu epoch pun** di mana GAN menang > 0,4 dB.
2. C1/C2 tetap menghitung loss adversarial (bobot 0) dan tetap melatih D, jadi waktu step sedikit
   lebih lambat daripada run tanpa D — tidak memengaruhi perbandingan metrik.
3. Semua angka dari `logs\train_12k.log`, `logs\it5_U1.log`, `logs\it6_C1.log`.
