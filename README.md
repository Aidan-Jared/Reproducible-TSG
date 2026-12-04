# A JAX Port of TSGBench

A high-performance JAX and Equinox reimplementation of **TSGBench** (*Time Series Generation Benchmark*, VLDB 2024), extended with **STEB**-style intensity-modulated pseudo-generators, multi-device JAX sharding, Orbax/Grain checkpointing, and expanded sample-level auditing metrics.

---

## Overview

This repository provides a modular, Hydra-configured pipeline for:
1. **Training** deep generative models (GANs, VAEs, VQ-VAEs, and Diffusion models) and sanity-check baselines (`Random`, `JustCopy`) on standardized multivariate time-series datasets.
2. **Generating** synthetic datasets and **STEB** intensity-modulated pseudo-datasets ($k \in [0, 1]$) to stress-test evaluation metrics.
3. **Evaluating** synthetic time series across **model-based**, **feature-based**, **distance-based**, and **visual** diagnostics.

---

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync
```

---

## Running Experiments

All workflows are driven through Hydra via `main.py` across three execution modes: `train`, `evaluate`, and `pseudo`.

### 1. Train & Sample Synthetic Data (`mode=train`)

Trains the specified generative model on the training split, checkpoints progress via Orbax/Grain, generates synthetic sequences matching the training set size, and logs wall-clock training and sampling times:

```bash
uv run main.py mode=train dataset=<dataset_name> model=<model_name> seed=0
```

* **Outputs:**
  * Synthetic samples: `<dataset.root>/syn/<dataset.name>/<model.name>_<seed>.npy`
  * Timing metrics: `<save>_metrics.json`

### 2. Generate STEB Pseudo-Datasets (`mode=pseudo`)

Applies controlled, intensity-modulated transformations ($k \in [0, 1]$) to real data (unary perturbations) and real/synthetic pairs (binary mixtures) to benchmark evaluation metric sensitivity:

```bash
uv run main.py mode=pseudo dataset=<dataset_name> model=<model_name> seed=0
```

* **Unary transformations:** `just_copy_shuffle`, `subset_copy`, `channel_shuffle`, `time_shuffle`, `gaussian_noise`, `salt_pepper`, `misalignment`, `moving_avg`, `wavelet`, and `stl` (LOESS seasonal-trend recombination).
* **Binary mixtures:** `copy_mixture` and `segment_copy`.

### 3. Evaluate Synthetic Data (`mode=evaluate`)

Computes model-based, feature-based, and distance-based metrics across generated seeds and exports diagnostic plots:

```bash
# Evaluate a trained generative model across saved seeds
uv run main.py mode=evaluate dataset=<dataset_name> model=<model_name> seed=0

# Evaluate a STEB pseudo-generator at a specific intensity k
uv run main.py mode=evaluate dataset=<dataset_name> model=<pseudo_method> mode.kappa=<k>
```

* **Outputs:**
  * Evaluation summary: `<save>_evaluation.json`
  * Diagnostic figures (PDF & PNG): `tsne_seed_<seed>.pdf`, `distribution_seed_<seed>.pdf`, and `alpha_precision_seed_<seed>.pdf`

---

## Implemented Models

| Year | Model | Family | Specialty | Reference Implementation |
| ---- | ----- | ------ | --------- | ------------------------ |
| 2019 | **TimeGAN** | GAN | General TS | [jsyoon0823/TimeGAN](https://github.com/jsyoon0823/TimeGAN) |
| 2021 | **TimeVAE** | VAE | General TS | [abudesai/timeVAE](https://github.com/abudesai/timeVAE) |
| 2022 | **TTS-GAN** | GAN | General TS | [imics-lab/tts-gan](https://github.com/imics-lab/tts-gan) |
| 2023 | **TimeVQVAE** | VQ-VAE | General TS | [ML4ITS/TimeVQVAE](https://github.com/ML4ITS/TimeVQVAE) |
| 2024 | **Diffusion-TS** | Diffusion | General TS (Interpretable Decomposition) | [Y-debug-sys/Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) |
| — | **Random / JustCopy** | Baselines | Lower-bound noise & upper-bound memorization checks | Built-in |

<!-- Planned / Reference Models from TSGBench:
| 2016 | C-RNN-GAN | GAN | Music | https://github.com/olofmogren/c-rnn-gan |
| 2017 | RGAN | GAN | General / Medical TS | https://github.com/ratschlab/RGAN |
| 2018 | T-CGAN | GAN | Irregular TS | https://github.com/gioramponi/GAN_Time_Series |
| 2019 | WaveGAN | GAN | Audio | https://github.com/chrisdonahue/wavegan |
| 2020 | DoppelGANger | GAN | General TS | https://github.com/fjxmlzn/DoppelGANger |
| 2020 | SigCWGAN | GAN | Long financial TS | https://github.com/SigCGANs/Conditional-Sig-Wasserstein-GANs |
| 2020 | COT-GAN | GAN | TS and video | https://github.com/tianlinxu312/cot-gan |
| 2021 | RTSGAN | GAN | Incomplete TS | https://github.com/acphile/RTSGAN |
| 2022 | PSA-GAN | GAN | Forecasting TS | https://github.com/mbohlkeschneider/psa-gan |
| 2022 | COSCI-GAN | GAN | General TS | https://github.com/aliseyfi75/COSCI-GAN |
| 2023 | AEC-GAN | GAN | Long TS | https://github.com/HBhswl/AEC-GAN |
| 2023 | CRVAE | VAE | Medical TS & causal discovery | https://github.com/sinhasam/CRVAE |
| 2021 | Fourier Flow | Flow | General TS | https://github.com/ahmedmalaa/Fourier-flows |
| 2023 | LS4 | ODE + VAE | General / Forecasting TS | https://github.com/alexzhou907/ls4 |
-->

---

## Datasets

All datasets are automatically downloaded (where supported), min-max scaled using training-set statistics, and sliced into sliding windows of length $l$:

| Dataset | Config Key | $R$ (Windows) | $l$ (Length) | $N$ (Features) | Domain | Source |
| ------- | ---------- | ------------- | ------------ | -------------- | ------ | ------ |
| **DLG** | `dodgers_loop` | 246 | 14 | 20 | Traffic | [UCI Dodgers Loop Sensor](http://archive.ics.uci.edu/dataset/157/dodgers+loop+sensor) |
| **Stock** | `stock_short` | 3,294 | 24 | 6 | Financial | [Yahoo Finance (GOOG)](https://finance.yahoo.com/quote/GOOG/history?p=GOOG) |
| **Stock Long** | `stock_long` | 3,204 | 125 | 6 | Financial | [Yahoo Finance (GOOG)](https://finance.yahoo.com/quote/GOOG/history?p=GOOG) |
| **Exchange** | `exchange` | 6,715 | 125 | 8 | Financial | [Multivariate TS Data](https://github.com/laiguokun/multivariate-time-series-data) |
| **Energy** | `energy_short` | 17,739 | 24 | 28 | Appliances | [UCI Appliances Energy](http://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) |
| **Energy Long** | `energy_long` | 17,649 | 125 | 28 | Appliances | [UCI Appliances Energy](http://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) |
| **EEG** | `eeg` | 13,366 | 128 | 14 | Medical | [UCI EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) |
| **HAPT** | `hapt` | 1,514 | 128 | 6 | Medical | [UCI HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postura+transitions) |
| **Air** | `air` | 7,731 | 168 | 6 | Sensor | [Microsoft Urban Air](https://www.microsoft.com/en-us/research/project/urban-air/) |
| **Boiler** | `boiler` | 80,935 | 192 | 11 | Industrial | [SASA Boiler Dataset](https://github.com/DMIRLAB-Group/SASA/tree/main/datasets/Boiler) |

---

## Evaluation Suite

### Model-Based Metrics
* **Discriminative Score (`discriminative_score`):** Post-hoc LSTM/GRU classifier accuracy offset $|0.5 - \text{acc}|$ distinguishing real vs. synthetic sequences (Yoon et al., 2019).
* **Predictive Score (`predictive_score`):** Train-on-Synthetic, Test-on-Real (TSTR) next-step forecasting MAE using a post-hoc RNN (Yoon et al., 2019).
* **Contextual Fréchet Distance (`FID`):** Fréchet distance between Gaussian moments of self-supervised **TS2Vec** representations (Yue et al., 2022).
* **Sample-Level Auditing (`alpha_p`):** $\alpha$-Precision, $\beta$-Coverage, $\Delta$-Precision/Coverage summaries, and Authenticity computed in TS2Vec embedding space (Alaa et al., 2022).

### Feature-Based Metrics
* **Marginal Distribution Difference (`MDD`):** Mean L1 error between per-timestep, per-channel empirical histogram densities.
* **Autocorrelation Difference (`ACD` & `autocorrelation`):** Signed mean difference (`ACD`) and lag-wise normalized autocorrelation MSE (`autocorrelation`).
* **Higher-Order Moments (`SD` & `KD`):** Mean absolute skewness difference (`SD`) and excess kurtosis difference (`KD`).

### Distance-Based Metrics
* **Euclidean Distance (`ED`):** Mean pairwise temporal L2 distance.
* **Dynamic Time Warping (`DTW`):** JAX-vectorized dynamic programming DTW distance.
* **Average Cosine Similarity (`acs`):** Cosine similarity over per-sequence summary statistics (median, mean, std, variance, RMS, min, max).

### Visualizations
* **PCA & t-SNE (`t-SNE`):** Side-by-side 2D projections with cross-run standard deviation error bars.
* **Value Distribution (`Distribution`):** Kernel density estimate (KDE) comparison with $\pm 1\sigma$ confidence bands across generated runs.
* **$\alpha$-Precision / $\beta$-Coverage Curves (`alpha_p`):** Diagnostic fidelity and support-coverage curves against the ideal diagonal.

---

## Citation & Acknowledgments

If you use this codebase in your research, please cite **TSGBench** alongside the respective model and evaluation papers:

```bibtex
@article{ang2023tsgbench,
  title={TSGBench: Time Series Generation Benchmark},
  author={Ang, Yihao and Huang, Qiang and Bao, Yifan and Tung, Anthony K. H. and Huang, Zhiyong},
  journal={Proceedings of the VLDB Endowment},
  volume={17},
  number={3},
  pages={305--318},
  year={2023}
}

@article{stenger2025steb,
  title={STEB: In Search of the Best Evaluation Approach for Synthetic Time Series},
  author={Stenger, Michael and Leppich, Robert and Bauer, Andr{\'e} and Kounev, Samuel},
  journal={arXiv preprint arXiv:2505.21160},
  year={2025}
}

@inproceedings{yuan2024diffusionts,
  title={Diffusion-TS: Interpretable Diffusion for General Time Series Generation},
  author={Yuan, Xinyu and Qiao, Yan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}

@inproceedings{yue2022ts2vec,
  title={TS2Vec: Towards Universal Representation of Time Series},
  author={Yue, Zhihan and Wang, Yujing and Duan, Juanyong and Yang, Tianmeng and Huang, Congrui and Tong, Yunfei and Xu, Bixiong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  pages={8980--8987},
  year={2022}
}

@inproceedings{alaa2022faithful,
  title={How Faithful is your Synthetic Data? Sample-level Metrics for Evaluating and Auditing Generative Models},
  author={Alaa, Ahmed and Van Breugel, Boris and Saveliev, Evgeny S. and van der Schaar, Mihaela},
  booktitle={International Conference on Machine Learning (ICML)},
  pages={290--306},
  year={2022}
}

@inproceedings{yoon2019time,
  title={Time-series Generative Adversarial Networks},
  author={Yoon, Jinsung and Jarrett, Daniel and Van der Schaar, Mihaela},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2019}
}
```
