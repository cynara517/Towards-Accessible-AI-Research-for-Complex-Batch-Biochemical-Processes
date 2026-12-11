# Toward Accessible AI Research for Complex Batch Biochemical Processes

Official code and datasets for **[Toward Accessible AI Research for Complex Batch Biochemical Processes](https://doi.org/10.1109/TIM.2026.3655901)**.

Shifan Chen, Yinhong Zhou, Peiyan Tu, Leiyu Chen, Qunshan He, Simengxu Qiao, He Zhang, and Xinggao Liu. *IEEE Transactions on Instrumentation and Measurement*, volume 75 (2026), article 2501816, pp. 1–16. Published online on 28 January 2026. [IEEE Xplore](https://ieeexplore.ieee.org/document/11367396/)

The **Privacy-Preserving Preprocessing Pipeline (P²P)** prepares industrial batch records for modeling and generates synthetic time series for sharing. **Spatiotemporal Kinetic Interaction Modeling (SKIM)** uses process knowledge to describe relationships between measured variables. Together, the released time series and graph-based analyses support soft sensing, anomaly detection, and process monitoring.

## Benchmark datasets

The [data directory](data/) contains seven zipped CSV files. Four describe antibiotic fermentation. Three additional benchmarks cover steam generation, food processing, and the Tennessee Eastman process. The dimensions below follow the repository's batch × time step × feature convention.

| Dataset | Process or operating mode | B × T × F |
| --- | --- | --- |
| [EP](data/EP.csv.zip) | Erythromycin fermentation | 270 × 100 × 15 |
| [PPR](data/PPR.csv.zip) | Penicillin production under recipe control | 30 × 895 × 11 |
| [PPO](data/PPO.csv.zip) | Penicillin production under operator control | 30 × 965 × 11 |
| [PPAPC](data/PPAPC.csv.zip) | Penicillin production under advanced process control | 30 × 835 × 11 |
| [SF](data/SF.csv.zip) | Steam generation | 2 × 88390 × 14 |
| [UF](data/UF.csv.zip) | Food processing | 3 × 6979 × 17 |
| [TE](data/TE.csv.zip) | Tennessee Eastman process | 1 × 1498 × 33 |

## Working with the release

| Task | Start here |
| --- | --- |
| Prepare batch records | [PPP](PPP/) contains batch segmentation (`SCFCM.py`), missing-data imputation, pairwise and target-based variable selection, and normalization. |
| Generate privacy-preserving time series | [PPPP](PPPP/) contains the [model entry point](PPPP/GANBILSTM_DP.py), [options](PPPP/opt_DP.py), and [trainer](PPPP/trainer_DP.py). |
| Evaluate privacy and compare generators | [Privacy evaluation](Privicy_Evaluate/), [TimeGAN](TimeGAN/), and [TimeDiff](TimeDiff/). |
| Evaluate graph structure | [SKIM evaluation](SKIM_Evaluate/) and the [causal learning comparison](Causal_Machine_Learning/MiTCD-main/). |
| Run downstream analyses | [Soft sensing](Soft_Sensor/), [anomaly detection](Anomaly_Detection/), and [process monitoring](Process_Monitoring/). |

To inspect a dataset, unzip its CSV from `data/`. For privacy-preserving generation, start with the data paths and training settings in `PPPP/opt_DP.py`.

## Citation

```bibtex
@article{Chen2026TowardAccessibleAI,
  author  = {Chen, Shifan and Zhou, Yinhong and Tu, Peiyan and Chen, Leiyu and He, Qunshan and Qiao, Simengxu and Zhang, He and Liu, Xinggao},
  title   = {Toward Accessible {AI} Research for Complex Batch Biochemical Processes},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  volume  = {75},
  pages   = {1--16},
  eid     = {2501816},
  year    = {2026},
  doi     = {10.1109/TIM.2026.3655901}
}
```
