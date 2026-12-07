# STATE — handoff for a new session

Read this first. Current status, verified numbers, and the next action. Reasoning lives in
`docs/decisions/decision1.md` → `docs/decisions/decision2.md` → `docs/decisions/decision3.md` → `docs/decisions/decision4.md` → `docs/decisions/decision5.md` → `docs/decisions/decision6.md`
(decision6 = where you continue).

## What this project is

Zero-shot voice conversion (timbre transfer) as a GAN on LibriTTS, CPU-only, 8 cores. Generator maps
HuBERT content + XTTS speaker embedding + F0 → 80-bin log-mel; a real Coqui HiFi-GAN vocoder renders it.

## Next action (start here)

**Implement `--loss ralsgan` (relativistic average LSGAN).** Full plan, code sketch, cost and
pass/fail gates: `docs/decisions/decision6.md` §4. Short version:

1. `R1` add the variant in `train.py` (`adversarial_d_loss` / `adversarial_g_loss`), smoke test 2 steps.
2. `R2` run 12k × 2 epochs with `--loss ralsgan --d-noise 0.1` (~2 h). Success = adversarial term
   stays below 0.45 **and** val MCD at epoch 2 ≤ 34,885 dB.
3. `R3` only if R2 passes: 12k × 4 epochs with the winner (~3,5 h). Target val MCD < 33,6.

Why: the discriminator keeps saturating, so the GAN contributes nothing measurable today. Raising
noise/penalty only delays it (measured). The loss shape itself is the problem.

## Where the GAN actually stands (important, do not skip)

| Evidence | Number | Meaning |
|---|---|---|
| 12k run: D loss | 0,0000 at epoch 4 | D separates real/fake perfectly |
| 12k run: adversarial term | pinned at **+0,5000** | the LSGAN ceiling when `D(fake)=0` → constant gradient |
| Ablation `λ_adv 0 λ_fm 0` vs GAN, 800 utt, 6 epochs | best 37,814 vs 37,897 dB; final epoch differs by **0,001 dB** | the GAN term contributes ~nothing |
| 12k × 2 epochs with `--lr-d 5e-5 --r1 1.0 --d-noise 0.1` | adv +0,2644 at ep1 (delayed) but `real 1.000 / fake 0.002` and adv 0,4977 at the end of ep2 | stabilisers only postpone saturation |

## Models on disk, ranked by validation MCD

| Checkpoint | val MCD | GAN state |
|---|---|---|
| `checkpoints_it6\C2` (12k, **no** GAN, partial 3/4 epochs) | **33,603 dB** | none |
| `checkpoints_12k\best.pt` (12k × 4 epochs) | 33,846 dB | present but saturated |
| `checkpoints_it7\G12k\best.pt` (12k × 2 epochs + stabilisers) | 35,345 dB | alive early, saturated by ep2 |
| `checkpoints_it5\U1\best.pt` (800 utt, 6 epochs) | 37,897 dB | alive |

Be honest in the report: the best acoustic result so far comes from a run whose discriminator was
inactive. `docs/decisions/decision6.md` §5 says this explicitly.

## Quality of the 12k model (test-clean, 20 unseen-speaker utterances)

| Metric | iter-3 | 12k | Gate (`docs/decisions/decision4.md` §5.2) |
|---|---|---|---|
| eval MCD | 42,705 dB | **37,190 ± 8,025 dB** | < 38 → **pass** |
| mel L1 | 1,0783 | 0,9210 | — |
| SECS vs target | 0,333 | 0,461 (source 0,515) | margin positive → **fail** |
| voiced fraction | 0,061 | 0,0116 (real 0,3218) | > 0,20 → **fail** |
| band 4–6 kHz | 0,00325 | 0,01844 (real 0,00536) | — |
| F0 mean / std | — | 499,8 Hz / 0 st | — |

So: cepstral accuracy is much better, **timbre still does not transfer**, high band too bright,
voicing collapsed.

## Locked configuration (change only with a new decision doc)

```
--loss lsgan  --d-every 1  --lambda-mel 10.0  --lambda-cep 5.0  --lambda-detail 2.0
--lambda-adv 1.0  --lambda-fm 2.0  --lambda-spk 0.0
--dropout 0  --weight-decay 0  --augment 0      (regularisation measurably hurts here)
content hubert layer 9 | speaker xtts 512-d | f0 on | segment 4.0 s | batch 4 | lr 2e-4 cosine
best.pt by validation MCD, --early-stop-patience 3
new: --lr-d, --r1, --d-noise (all off by default)
```

## Priorities after the GAN question

1. **Timbre** — the only failing gate. `--resume checkpoints_12k\latest.pt --lambda-spk 0.5`, 2 epochs
   (~1,7 h), measure cross-speaker SECS.
2. **Voicing/F0** — voiced fraction 0,0116 vs 0,3218 real; F0 tracker sees ~500 Hz noise.
   Candidates: scale the F0 channel below 1, or an explicit voiced/unvoiced head.
3. **Band 4–6 kHz excess** (3,4× real) — recheck after 1 and 2.

## Artefacts

| Path | What |
|---|---|
| `datasets\cache\hubert-L9` | 12,000 cached feature files (~17 GB) — do not rebuild |
| `eval_12k\` | 20 `_gen.wav`/`_ref.wav` pairs + `report.csv` for the 12k model |
| `eval_out\` | same protocol for the iter-3 model |
| `diagnose_out_12k\`, `diagnosis_12k.md` | spectral diagnosis of the 12k model |
| `logs\train_12k.log`, `logs\it6_C1.log`, `logs\it6_C2.log`, `logs\it7_G12k.log` | raw run output |
| `checkpoints*/` | all checkpoints (git-ignored) |

## Commands

```bat
train-12k.bat                      :: cache (resumable) + 12k x 4 epochs
eval.bat --checkpoint checkpoints_12k\best.pt --out-dir eval_12k
```

Continue a trained model instead of restarting (the batch scripts do not pass `--resume`):

```bat
python -m vcgan.train --data libritts --content-source hubert --speaker-source xtts --resume ^
  checkpoints_12k\latest.pt --lambda-cep 5.0 --d-every 1 --lambda-spk 0.5 --epochs 2 ^
  --val-split dev-clean --val-every 1 --val-utterances 24 --save-dir checkpoints_12k_spk
```

## Pitfalls that already cost time

1. `evaluate.py` defaults to `--content-source mel-projection`; every real model here uses `hubert`.
   Without the flag it scores 60,8 dB of garbage instead of 37,2 dB.
2. **Do not test discriminator balance on small data.** 800-utterance runs never saturate D (D loss
   0,04 at the end), so `--lr-d` appeared to do nothing (0,001 dB difference). Saturation only shows up
   at ≥6,000 steps on 12k data.
3. Restarting the session kills background jobs. The feature cache resumes; training does not.
4. `diagnose.py` defaults to `hubert`, so it is safe as-is.

## Environment

- Interpreter: `C:/Users/NP25-1/AppData/Local/miniconda3/envs/speech_recog_aol/python.exe`
- GPU unusable (Quadro K620, ~410 MB free) → CPU, ~0,6–1,2 steps/s depending on flags.
- `earshot` MCP server is registered globally and becomes callable in a fresh session:
  `describe`, `realness`, `compare`, `ab` are the useful ones for judging `eval_12k\*_gen.wav`.
- Helper skill: `iterate-and-improve` (measure first, one variable per run, every iteration ends with a
  decision doc and pre-committed pass/fail gates).
