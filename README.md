# FreshTrack: Electronic-Nose Sensor Response Modeling for Food Quality Monitoring

This repository contains the reproducible data-and-code package for the study:

**A Machine Learning Framework for Electronic Nose Sensor Response Modeling toward Real-Time Food Quality Monitoring and Smart Packaging Applications**

FreshTrack is a research-grade framework for modeling electronic-nose sensor responses from beef-quality monitoring data. The workflow includes signal preprocessing, noise reduction, non-overlapping time-window segmentation, statistical feature extraction, leakage-aware temporal validation, machine-learning benchmarking, and explainable artificial intelligence.

This release is prepared specifically for journal data-and-code availability and GitHub archiving. It focuses on the scientific reproducibility package. Application deployment code is intentionally excluded so that the repository remains concise and centered on the manuscript results.

## Main results

The final paper-safe result uses class-wise temporal blocked validation rather than random splitting. The best model was a LightGBM classifier using 15-minute non-overlapping windows.

| Metric | Value |
|---|---:|
| Accuracy | 0.800 |
| Weighted F1-score | 0.826 |
| Macro F1-score | 0.620 |
| Balanced accuracy | 0.671 |
| MCC | 0.540 |
| Macro ROC-AUC | 0.839 |

These metrics should be treated as the primary results for manuscript reporting. Random stratified split results are included only as diagnostic comparisons because they can overestimate performance for time-series data.

## Repository structure

```text
FreshTrack_E_Nose_Reproducible_Research/
├── README.md
├── DATA_AVAILABILITY.md
├── CODE_AVAILABILITY.md
├── REPRODUCIBILITY.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── environment.yml
├── config/
│   └── config_template.yaml
├── data/
│   ├── raw/README.md
│   └── processed/
├── notebooks/
│   └── 01_freshtrack_e_nose_modeling_pipeline.ipynb
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
├── docs/
├── manuscript/
└── scripts/
```

## Quick start

1. Clone the repository.
2. Download the raw dataset from Mendeley Data and place the CSV file in `data/raw/`.
3. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

4. Open and run the notebook:

```text
notebooks/01_freshtrack_e_nose_modeling_pipeline.ipynb
```

Google Colab with a T4 GPU is recommended for reproducing accelerated gradient-boosting experiments, although CPU execution is also supported with fallback logic.

## Data source

The raw dataset is available from Mendeley Data:

- Dataset URL: https://data.mendeley.com/datasets/mwmhh766fc/2
- Dataset DOI: 10.17632/mwmhh766fc.2
- Related data article DOI: 10.1016/j.dib.2018.11.091

## Repository scope

This repository includes the analysis notebook, processed research outputs, manuscript-ready figures, manuscript-ready tables, trained model artifacts, and reproducibility documentation. It does not include application deployment source code. The deployed prototype described in the manuscript can be implemented separately using the exported model artifacts and sample data.

## Recommended citation

Please cite both this repository and the original dataset when using the code or derived outputs. See `CITATION.cff` and `DATA_AVAILABILITY.md`.

## Limitations

FreshTrack uses a public dataset and simulated monitoring based on retrospective time-series data. It does not claim validation on a newly built physical smart-packaging device. The model should be externally validated before operational use.
