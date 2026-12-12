# Episode-level external validation of AF detectors in long-term ECG

Code, configurations, frozen analysis plan and reports of the study

**Atrial fibrillation detectors trained on short ECG recordings fragment long episodes: a plan-frozen external validation on 4,546 hours**

Hüseyin Yanık, Ali Akdağlı, Ali Yıldız (Mersin University). Corresponding author: Hüseyin Yanık. Repository: https://github.com/seyhuni/mamba_af (questions: please open an issue).

These are research models. They are not medical devices and must not be used for diagnosis or patient care.

## What the study does

Twelve model families (ten baselines, a causal selective state-space model built from Mamba blocks, and a spiking neural network) are trained on CPSC2021 with patient-level five-fold cross-validation. Thresholds and stopping steps are fixed on out-of-fold predictions. All models are then evaluated once on an internal test set (17 patients) and on three external long-term databases (SHDB-AF, LTAFDB, AFDB; 4,546 hours), and false alarms are measured on NSRDB. The analysis plan was frozen before any model was trained; later changes are dated amendments.

## Main results

Three-seed mean probability at the frozen threshold; 95% bootstrap intervals in brackets. P1: official CPSC2021 score on the internal test set (a perfect prediction scores 2.591). P2: mean episode-level F1 (IoU of at least 0.5) over the three external databases.

| Model | P1 | P2 |
|---|---|---|
| LSTM on RR intervals | 1.878 [1.208; 2.471] | 0.437 [0.355; 0.502] |
| State-space model (Mamba), full context | 1.846 [1.027; 2.610] | 0.387 [0.305; 0.464] |
| CNN + bidirectional GRU | 1.902 [1.040; 2.804] | 0.335 [0.265; 0.409] |
| Patch Transformer | 1.593 [0.955; 2.159] | 0.323 [0.251; 0.397] |
| Spiking network (RR input) | 1.688 [1.033; 2.231] | 0.297 [0.231; 0.359] |

- Duration-level F1 of these models on the external data is 0.89 to 0.98, but episode-level F1 stays below 0.44, because long episodes are predicted in fragments.
- The full-context state-space model exceeds its 30-second version by 0.249 on P2; the gain saturates at 30 minutes.
- The spiking network is less accurate than the LSTM on RR intervals, and its estimated energy advantage disappears against LSTMs of matched size.

All tables of the article are produced by `src/faz6_tablolar.py`; `docs/faz_5_rapor.md` is the full evaluation report (in Turkish).

## Repository layout

| Path | Content |
|---|---|
| `src/` | Preprocessing, labels, models, training, evaluation, statistics, figures and tables |
| `configs/` | Search grids, selected configurations, seeds and the patient-level split |
| `docs/analiz_plani.md`, `docs/analiz_plani_dondurma.json` | Frozen analysis plan, its dated amendments and file hashes |
| `docs/faz_*_rapor.md` | Report of every phase (Turkish) |
| `results/` | Summaries of every phase (`ozet.json`) and per-record tables |
| `experiments/log.csv` | Log of every run (date, configuration, seed, duration, metrics) |
| `figures/faz6/` | Figures of the article |
| `MODEL_CARD.md` | Model card of the two proposed models and the strongest baseline |
| `reproduce.bat` | Single command for the whole pipeline |
| `KOMUTLAR.md` | Step-by-step commands used during the study (Turkish) |

Raw data, processed data, predictions and model weights are not tracked (see `.gitignore`); they are produced by the pipeline.

## Data

All databases are public and are obtained from PhysioNet: CPSC2021 (Paroxysmal Atrial Fibrillation Events Detection from Dynamic ECG Recordings, version 1.0.0), SHDB-AF (version 1.0.1), Long Term AF Database (version 1.0.0), MIT-BIH Atrial Fibrillation Database (version 1.0.0) and MIT-BIH Normal Sinus Rhythm Database (version 1.0.0). Place the downloaded archives in `VERI\`; `src\faz0_prepare_data.py` verifies the checksums and unpacks them under `data\raw\`. The databases keep the licences stated on their PhysioNet pages.

## Reproducing the results

The study ran on Windows with one NVIDIA RTX 5060 Ti (16 GB), Python 3.11.17 and PyTorch 2.7.1 (CUDA 12.8 build).

```bat
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-min.txt
reproduce.bat
```

`reproduce.bat` runs preprocessing, the baselines, the state-space model, the spiking network, the evaluation on the test data, the statistics, the figures and the check of the numbers in the manuscript. The text of the article is not part of this repository while it is under review, so the last step (`src\faz6_dogrula.py`, which reads `manuscript\manuscript.md` and `manuscript\supplementary.md`) stops with an error until those files are added; all earlier steps, including the tables (`src\faz6_tablolar.py`), do not need them. Every stage resumes, and finished runs are skipped. The complete run takes several days of GPU time. The stages were run one by one during the study; the script chains the same commands and has not yet been run from start to finish in one pass.

```bat
reproduce.bat analiz
```

recomputes the statistics, the evaluation report, the figures and the manuscript check from stored predictions, without training.

`requirements.txt` is the full `pip freeze` of the environment that produced the results (it also lists packages of other projects that shared the environment); `requirements-min.txt` lists only the packages that the code imports.

## Use of AI tools

The analysis plan, the code and the phase reports were drafted with an AI assistant (Claude, Anthropic) under the direction of the authors, who ran all computations on their own workstation and approved the plan and every phase report. See Section 2.5 of the article.

## Licence and citation

Licence: to be added by the authors. If you use this code, please cite the article above (bibliographic details will be added on publication).
