# Model card

Models of the study "Atrial fibrillation detectors trained on short ECG recordings fragment long episodes: a plan-frozen external validation on 4,546 hours". Version of 12 December 2026. All numbers come from `results/faz5/ozet.json` and the phase reports in `docs/`.

**These are research models. They are not medical devices and must not be used for diagnosis or patient care.**

## 1. Models

| | State-space model (`mamba`) | Spiking network (`snn`) | Strongest baseline (`rr_lstm`) |
|---|---|---|---|
| Input | One ECG channel, 100 Hz, 0.5 to 40 Hz, divided by its standard deviation in the recording | Three RR-interval features per beat | The same three RR-interval features per beat |
| Architecture | CNN encoder (10 Hz), strided convolution (2.5 Hz), 4 Mamba blocks (width 128, state size 8, expansion 2), upsampling, per-step head; causal, decision delay 2 s | 2 recurrent layers of 128 leaky integrate-and-fire neurons, both directions, one time step per beat, leak 0.8, firing threshold 1.0 | 3-layer bidirectional LSTM, 128 units |
| Parameters | 829,889 | 99,585 | 1,055,489 |
| Output | AF probability every 0.1 s | AF probability per beat, mapped to a 0.1-s trace | AF probability per beat, mapped to a 0.1-s trace |
| Decision threshold (frozen) | 0.30 | 0.30 | 0.15 |
| Training steps (frozen) | 1,200 | 1,800 | 1,800 |
| Seeds | 1, 2, 3 (mean probability) | 1, 2, 3 (mean probability) | 1, 2, 3 (mean probability) |
| Weights | `checkpoints/faz4v2/mamba__seed{1,2,3}.pt` | `checkpoints/faz4b/snn__seed{1,2,3}.pt` | `checkpoints/faz3/rr_lstm__seed{1,2,3}.pt` |
| Code | `src/af_mamba.py`, `src/faz4_train.py` | `src/af_snn.py`, `src/faz4b_train.py` | `src/af_models.py`, `src/af_train.py` |
| Configuration | `configs/faz4_v2.json` | `configs/faz4b.json` | `configs/faz3.json` |

Common post-processing (frozen, identical for all models): threshold; fill non-AF gaps shorter than 3 s; remove AF regions shorter than 3 s.

Inference of the state-space model carries its state through the whole recording in 300-s pieces, so memory use does not grow with recording length.

## 2. Intended use

Research on the detection of the onset and end of atrial fibrillation episodes in long-term ambulatory ECG, and comparison of new methods under the frozen protocol of this study.

Out of scope: clinical decisions; rhythms other than AF; ECG that differs from the training data in lead, sampling or patient group without a new validation; any use of the RR-based models without reliable beat detection.

## 3. Training data

CPSC2021 (PhysioNet): 88 development patients, 1,156 recordings, 401.7 hours, two leads (I and II), recordings with a median length of 9.3 minutes. AF and atrial flutter are positive, following the official definition. Final models were trained on all 88 patients. An internal test set of 17 patients was held out at the patient level.

## 4. Evaluation data

Internal test set: 17 patients, 269 recordings, 78.5 hours, 214 reference episodes. External: SHDB-AF (98 recordings), LTAFDB (84), AFDB (25, of which 23 with signal), NSRDB (18). No external recording was used for tuning.

## 5. Performance

Three-seed mean probability, frozen threshold; 95% bootstrap intervals in brackets.

| Metric | `mamba` | `snn` | `rr_lstm` |
|---|---|---|---|
| Official CPSC2021 score, internal test (ceiling 2.591) | 1.846 [1.027; 2.610] | 1.688 [1.033; 2.231] | 1.878 [1.208; 2.471] |
| Mean episode F1, external (IoU of at least 0.5) | 0.387 [0.305; 0.464] | 0.297 [0.231; 0.359] | 0.437 [0.355; 0.502] |
| Episode F1: SHDB-AF / LTAFDB / AFDB | 0.252 / 0.502 / 0.409 | 0.160 / 0.215 / 0.516 | 0.216 / 0.375 / 0.721 |
| Duration F1: SHDB-AF / LTAFDB / AFDB | 0.908 / 0.971 / 0.939 | 0.905 / 0.979 / 0.970 | 0.906 / 0.981 / 0.978 |
| False AF minutes per hour, NSRDB | 0.28 [0.08; 0.61] | 1.10 [0.05; 3.04] | 1.50 [0.02; 4.33] |
| Predicted episodes per hour, NSRDB | 0.56 | 0.75 | 0.24 |
| Sensitivity for episodes shorter than 30 s, internal test | 0.78 | 0.25 | 0.47 |
| Specificity for recordings without AF, internal test | 0.64 | 0.88 | 0.89 |
| Estimated energy per beat (operation count) | not estimated | 8.9 nJ (firing rate 0.159) | 4,826 nJ (analytic) |

## 6. Known limitations

- **Fragmentation.** In long recordings the models split long AF episodes into many pieces. Episode-level F1 is far below duration-level F1. In SHDB-AF (739 reference episodes) `mamba` predicts 3,530 episodes, `snn` 3,865 and `rr_lstm` 2,638.
- **Neither proposed model exceeds the strongest baseline.** The difference `mamba` minus `rr_lstm` on the mean external episode F1 is -0.050 [-0.141; 0.046]; `snn` minus `rr_lstm` is -0.140 [-0.190; -0.086].
- **Error profiles differ by input.** `mamba` finds short episodes but produces false episodes in recordings without AF; the RR-based models do the opposite.
- **Dependence on beat detection.** `snn` and `rr_lstm` use the beat annotations of each database (automatic in SHDB-AF and AFDB). Their performance with another beat detector is unknown.
- **One channel.** Only the first channel was evaluated.
- **Energy.** The energy values are operation-count estimates for 45 nm CMOS with constants taken from secondary sources; they are not hardware measurements and exclude memory access, beat detection and preprocessing. Single-layer LSTMs with 8 to 32 units reach the accuracy and the estimated energy of the spiking network.
- **Not assessed.** Calibration; performance by age, sex or other patient characteristics; robustness to noise; latency on a target device.
- The internal test set is small (17 patients); intervals on the official score are wide.

## 7. Reproduction

`reproduce.bat` (Windows, conda environment `mlst`, Python 3.11.17, PyTorch 2.7.1+cu128, NVIDIA RTX 5060 Ti). `reproduce.bat analiz` recomputes the statistics, the report, the figures and the manuscript check from the stored predictions without a GPU run. Package versions: `requirements.txt` (written by `pip freeze`).

## 8. Licences and citation

Authors: Hüseyin Yanık (Department of Information Systems and Technologies, Erdemli School of Applied Technology and Management), Ali Akdağlı (Department of Artificial Intelligence and Data Engineering; AURALab) and Ali Yıldız (Department of Electrical and Electronics Engineering; AURALab), Mersin University. Code: https://github.com/seyhuni/mamba_af. The databases keep the licences given on their PhysioNet pages. Corresponding author: Hüseyin Yanık (questions: please open an issue in the repository). Licence of the code and weights: **to be added by the authors.** The weight files are excluded from version control by `.gitignore` (`checkpoints/`, `*.pt`); they are produced by `reproduce.bat`.

The code of this study was written with an AI assistant (Claude, Anthropic) under the direction of the authors; see Section 2.5 of the manuscript.
