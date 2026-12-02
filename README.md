# A Jax Port of TSGBench

## Running

```bash
uv run main.py mode=<train or evaluation> dataset=<dataset to train on> model=<model to train>
```

## Models

The currently implemented models and the original source code

| Time | Paper            | Model     | Specialty                     | Source Codes                                                 |
| ---- | ---------------- | --------- | ----------------------------- | ------------------------------------------------------------ |
| 2019 | TimeGAN          | GAN       | general TS                    | https://github.com/jsyoon0823/TimeGAN                        |
| 2022 | TTS-GAN          | GAN       | general TS                    | https://github.com/imics-lab/tts-gan                         |
| 2021 | TimeVAE          | VAE       | general TS                    | https://github.com/abudesai/timeVAE                          |
| 2023 | TimeVQVAE        | VAE       | general TS                    | https://github.com/ML4ITS/TimeVQVAE                          |
| 2024 | Diffusion-TS        | Diffusion       | general TS                    | https://github.com/Y-debug-sys/Diffusion-TS/tree                          |
<!--| 2016 | C-RNN-GAN        | GAN       | music                         | https://github.com/olofmogren/c-rnn-gan                      |
| 2017 | RGAN             | GAN       | general (w/ medical) TS       | https://github.com/ratschlab/RGAN                            |
| 2018 | T-CGAN           | GAN       | irregular TS                  | https://github.com/gioramponi/GAN_Time_Series                |
| 2019 | WaveGAN          | GAN       | audio                         | https://github.com/chrisdonahue/wavegan                      |-->
<!--| 2020 | TSGAN            | GAN       | general TS                    | Community implementation: https://github.com/Yashkataria/CGAN-for-time-series |
| 2020 | DoppelGANger     | GAN       | general TS                    | https://github.com/fjxmlzn/DoppelGANger                      |
| 2020 | SigCWGAN         | GAN       | long financial TS             | https://github.com/SigCGANs/Conditional-Sig-Wasserstein-GANs |
| 2020 | Quant GANs       | GAN       | long financial TS             | Community implementations: https://github.com/ICascha/QuantGANs-replication, https://github.com/JamesSullivan/temporalCN |
| 2020 | COT-GAN          | GAN       | TS and video                  | https://github.com/tianlinxu312/cot-gan                      |
| 2021 | Sig-WGAN         | GAN       | financial TS                  | https://github.com/SigCGANs/Sig-Wasserstein-GANs             |
| 2021 | TimeGCI          | GAN       | general TS                    | No code available                                            |
| 2021 | RTSGAN           | GAN       | general (w/ incomplete) TS    | https://github.com/acphile/RTSGAN                            |
| 2022 | PSA-GAN          | GAN       | general (w/ forecasting) TS   | https://github.com/mbohlkeschneider/psa-gan                  |
| 2022 | CEGEN            | GAN       | general TS                    | No code available                                            |-->

<!--| 2022 | TsT-GAN          | GAN       | general TS                    | No code available                                            |
| 2022 | COSCI-GAN        | GAN       | general TS                    | https://github.com/aliseyfi75/COSCI-GAN                      |
| 2023 | AEC-GAN          | GAN       | long TS                       | https://github.com/HBhswl/AEC-GAN                            |
| 2023 | TT-AAE           | GAN       | general TS                    | https://openreview.net/forum?id=fI3y_Dajlca                  |-->

<!--| 2023 | CRVAE            | VAE       | medical TS & causal discovery | https://github.com/sinhasam/CRVAE                            |-->

<!--| 2023 | TimeVQVAE w/ ESS | VAE       | general TS                    | https://github.com/ML4ITS/TimeVQVAE?tab=readme-ov-file#enhanced-sampling-scheme-2 |-->
<!--| 2023 | KVAE             | VAE       | general (w/ irregular) TS     | No code available                                            |-->
<!--| 2020 | CTFP             | Flow      | general TS                    | https://github.com/BorealisAI/continuous-time-flow-process   |-->
<!--| 2021 | Fourier Flow     | Flow      | general TS                    | https://github.com/ahmedmalaa/Fourier-flows                  |-->
<!--| 2019 | ODE-RNN          | ODE + RNN | irregular TS                  | https://github.com/YuliaRubanova/latent_ode                  |
| 2023 | LS4              | ODE + VAE | general (w/ forecasting) TS   | https://github.com/alexzhou907/ls4                           |-->


## Datasets

| Dataset     | $R$   | $l$  | $N$  | Domain     | Link                                                       |
| ----------- | ----- | ---- | ---- | ---------- | ------------------------------------------------------------------- |
| DLG         | 246   | 14   | 20   | Traffic    | http://archive.ics.uci.edu/dataset/157/dodgers+loop+sensor          |
| Stock       | 3294  | 24   | 6    | Financial  | https://finance.yahoo.com/quote/GOOG/history?p=GOOG                 |
| Stock Long  | 3204  | 125  | 6    | Financial  | https://finance.yahoo.com/quote/GOOG/history?p=GOOG                 |
| Exchange    | 6715  | 125  | 8    | Financial  | https://github.com/laiguokun/multivariate-time-series-data          |
| Energy      | 17739 | 24   | 28   | Appliances | http://archive.ics.uci.edu/dataset/374/appliances+energy+prediction |
| Energy Long | 17649 | 125  | 28   | Appliances | http://archive.ics.uci.edu/dataset/374/appliances+energy+prediction |
| EEG         | 13366 | 128  | 14   | Medical    | https://archive.ics.uci.edu/dataset/264/eeg+eye+state               |
| HAPT        | 1514  | 128  | 6    | Medical    | https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postura+transitions |
| Air         | 7731  | 168  | 6    | Sensor     | https://www.microsoft.com/en-us/research/project/urban-air/         |
| Boiler      | 80935 | 192  | 11   | Industrial | https://github.com/DMIRLAB-Group/SASA/tree/main/datasets/Boiler     |
