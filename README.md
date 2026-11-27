# Process-level monitoring as a new data source for an OT SOC
## Open the interactive results dashboard first
**https://satyamfiresight.github.io/hai-soc-ot-anomaly-detection/**
The dashboard (`docs/index.html`) lets you switch the alert budget, filter missed attacks and alerts, and try different thresholds. GitHub does not run HTML files inside the repository view, so use the link above.
Code and results for the study "Extending SOC monitoring into OT networks using process-level anomaly detection" (MCA, Cyber Security, Amity University Online).
A SOC for operational technology (OT) reads logs from firewalls, Windows hosts, controllers and monitoring tools. Logs show who connected and from where; they do not show whether the plant itself behaves differently. This project tests whether sensor and controller values can be added as a second data source, and what an analyst would receive from it.
## Data
Public HAI security datasets (HAI 23.05, and HAI 22.04 for the cross-version test) by Shin et al. The data is **not** included here. Download it from https://github.com/icsdataset/hai and place it in a local `data/` folder. No employer or client data is used.
## Detectors
1. Z-score threshold baseline
2. Isolation Forest (3 seeds)
3. LSTM autoencoder on 30-second windows (3 seeds)
Thresholds are set in two ways: from the training data (quantile 0.99 and 0.999), and by an alert budget of 0.5 or 1.0 false-alarm events per hour. The alert-budget threshold uses the test labels, so it is a study tool, not a way to run a SOC.
## Main results
| Detector | ROC-AUC test 1 | ROC-AUC test 2 | Attacks found at 0.5 false alarms/h (of 52) |
|---|---|---|---|
| Z-score baseline | 0.742 | 0.643 | 21 |
| Isolation Forest | 0.777 | 0.650 | 11 |
| LSTM autoencoder | 0.892 | 0.680 | 24 |
* The LSTM autoencoder is best, but the gain over the simple baseline is modest.
* The 8 attacks on internal controller logic (A220-A223, A235-A238) were found by no detector.
* Thresholds taken from training data were unstable (about 9 false alarms per hour for the LSTM at q=0.99).
* LSTM alarms grouped into 70 alerts: 33 real, precision 0.47, median delay 55 s.
* Models trained on HAI 23.05 did not transfer to HAI 22.04 (ROC-AUC 0.54 baseline, 0.61 LSTM).
## Folders
* `src/` scripts (`common.py` holds shared code)
* `results/` result tables (csv, txt), `results/logs/` console output of each script, `results/figures/` figures
* `docs/index.html` results dashboard (GitHub Pages)
## Run order
`explore.py`, `baseline.py`, `iforest.py`, `lstm_ae.py`, `compare.py`, `attacks.py`, `soc_alerts.py`, `etapr_eval.py`, `ablation.py`, `cross_version.py`, `shift_check.py`, `figures_final.py`. Install the packages with `pip install -r requirements.txt`. Paths at the top of `common.py` may need to be changed for your machine.
## Limits
One small hardware-in-the-loop testbed, 52 attacks, thresholds set with labels, no test in a live SOC. The MITRE ATT&CK for ICS mapping is a draft.
## Citation
Shin, H.-K., Lee, W., Yun, J.-H., & Kim, H. (2020). HAI 1.0: HIL-based augmented ICS security dataset. *13th USENIX Workshop on Cyber Security Experimentation and Test (CSET 20)*.