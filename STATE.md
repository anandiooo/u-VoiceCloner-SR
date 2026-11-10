# STATE — handoff for a new session

Read this first. One page. Verified numbers, current artefacts, next actions.
History and reasoning: `decision.md` → `decision2.md` → `decision3.md` → `decision4.md`.

## Where we are

Zero-shot voice conversion GAN on LibriTTS, CPU-only. Training dynamics are fixed; the model now
improves with data scale. **Best model = `checkpoints_12k\best.pt`** (12,000 utterances, 4 epochs,
12,000 steps).

| Metric | iter-3 ckpt | **12k ckpt** | Gate (`decision4.md` §5.2) |
|---|---|---|---|
| val MCD (dev-clean, 24 utt) | 40,745 dB | **33,846 dB** (epoch 3) | < 34 dB → **pass** |
| eval MCD (test-clean, 20 utt, unseen speakers) | 42,705 dB | **37,190 ± 8,025 dB** | < 38 dB → **pass** |
| mel L1 (eval) | 1,0783 | 0,9210 | — |
| SECS vs target | 0,333 | **0,461** | margin positive → **fail** (0,461 vs source 0,515) |
| voiced fraction | 0,061 | 0,0116 | > 0,20 → **fail** |
| band 4–6 kHz | 0,00325 | 0,01844 (real 0,00536) | — |
| F0 mean / std | — | 499,8 Hz / 0 st | — |

Interpretation: cepstral accuracy improved a lot (MCD −5,5 dB vs iter-3 on the same protocol), but
**timbre still does not transfer** (output closer to the source speaker than to the target), the
high band is now too energetic (hiss), and voicing collapsed.

## Locked configuration (do not change without a new decision doc)

```
--loss lsgan  --d-every 1  --lambda-mel 10.0  --lambda-cep 5.0  --lambda-detail 2.0
--lambda-adv 1.0  --lambda-fm 2.0  --lambda-spk 0.0
--dropout 0  --weight-decay 0  --augment 0        (regularisation measurably hurts here)
content hubert layer 9 | speaker xtts 512-d | f0 on | segment 4.0 s | batch 4 | lr 2e-4 cosine
best.pt by validation MCD, --early-stop-patience 3
```

## Open problems, in priority order

1. **Discriminator is dead again**: 12k run had D loss 0,0000 and adversarial term pinned at +0,5000
   from epoch 3. GAN contributes no signal; all progress came from mel + cepstral + detail terms.
   Fix candidates: R1 gradient penalty, spectral norm on, slow D further, or accept a pure
   reconstruction model and drop the GAN framing.
2. **Timbre transfer**: enable `--lambda-spk 0.5` now that acoustic quality holds, and measure
   cross-speaker SECS. This is `decision2.md` S4, deliberately deferred until now.
3. **Voicing / F0**: voiced fraction 0,0116 vs real 0,3218; F0 tracker sees ~500 Hz noise bursts.
   Candidate fixes: F0 channel scaling < 1, explicit voiced/unvoiced auxiliary head.
4. **High-band excess** (4–6 kHz 3,4× real): likely a consequence of (1). Re-check after D is fixed.

## Pitfall that cost one wasted evaluation

`evaluate.py` defaults to `--content-source mel-projection`, but every real model here is trained on
`hubert`. Running it without the flag scores garbage (MCD 60,8 dB instead of 37,2). Always:

```bat
python evaluate.py --checkpoint checkpoints_12k\best.pt --split test-clean --max-utterances 20 ^
  --require-enrollment --segment-seconds 4.0 --content-source hubert --speaker-source xtts ^
  --out-dir eval_12k
```

`diagnose.py` defaults to `hubert`, so it is safe as-is.

## Artefacts

| Path | What |
|---|---|
| `checkpoints_12k\best.pt` | **current best** (96 MB, val MCD 33,846) |
| `checkpoints_12k\latest.pt` | final epoch (33,879) |
| `checkpoints_it5\U1\best.pt` | previous best (37,897, 800 utt) |
| `checkpoints\best.pt` | iter-3 (40,745) |
| `datasets\cache\hubert-L9` | 12,000 cached feature files (~17 GB) — no need to rebuild |
| `eval_12k\` | 20 `_gen.wav` / `_ref.wav` pairs + `report.csv` / `report.json` for the 12k model |
| `eval_out\` | same protocol for the iter-3 model (42,705 dB) |
| `diagnose_out_12k\`, `diagnosis_12k.md` | spectral diagnosis of the 12k model |
| `logs\train_12k.log`, `logs\eval_12k.log`, `logs\diagnose_12k.log` | raw output |

## Commands

```bat
train-12k.bat              :: cache (resumable) + 4 epochs, ~6,5 h cold, ~3,5 h with cache warm
eval.bat --checkpoint checkpoints_12k\best.pt --out-dir eval_12k
```

Extend a trained model instead of restarting:

```bat
python train.py --data libritts --content-source hubert --speaker-source xtts --resume ^
  checkpoints_12k\latest.pt --lambda-cep 5.0 --d-every 1 --lambda-spk 0.5 --epochs 2 ^
  --val-split dev-clean --val-every 1 --val-utterances 24 --save-dir checkpoints_12k_spk
```

## Environment notes

- Interpreter: `C:/Users/NP25-1/AppData/Local/miniconda3/envs/speech_recog_aol/python.exe`
- GPU unusable (Quadro K620, ~410 MB free) → CPU, ~1 step/s.
- `earshot` MCP server registered globally (config `%APPDATA%\reasonix\config.toml`) and callable
  from a fresh session: `describe`, `realness`, `compare`, `ab` are useful for judging
  `eval_12k\*_gen.wav` without listening.
- Restarting the session kills background jobs. The feature cache is resumable; training is not
  (the batch scripts do not pass `--resume`).

## Priorities now

1. Timbre: `--lambda-spk 0.5` resumed from `checkpoints_12k\latest.pt` (~1,7 h). Only failing
   decision4 gate (SECS 0,461 vs source 0,515).
2. Voicing/F0: voiced fraction 0,0116 vs 0,3218; F0 tracker sees ~500 Hz noise.
3. Band 4-6 kHz excess (3,4x real) — recheck after 1 and 2.

## Update — GAN ablation (decision5.md)

`lambda_adv 0 --lambda-fm 0` vs the identical config with the GAN, 800 utterances:

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| no GAN | 40,745 | 41,483 | 38,348 | **37,814** | 38,657 | 38,554 |
| GAN | 41,142 | 41,569 | 38,424 | 37,897 | 38,671 | 38,555 |

Best 37,814 vs 37,897 dB, final epoch apart by 0,001 dB → **the adversarial branch contributes nothing**
in this configuration. The model is effectively a reconstruction autoencoder (mel + cepstral + detail).

The 12k control (`checkpoints_it6\C2`, `logs\it6_C2.log`, ~3,5 h) was still training at handoff time.
Its pre-committed interpretation is in `decision5.md` §3 — do not refit the story to its outcome.

