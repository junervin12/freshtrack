# Reproducibility Guide

## Computational environment

The workflow was developed for Google Colab and standard Python environments. GPU acceleration is optional and is used only for supported models. CPU fallback is implemented.

Recommended runtime:

- Python 3.11
- scikit-learn 1.6.1
- LightGBM 4.x
- XGBoost 2.x
- SHAP 0.45+

Install with:

```bash
pip install -r requirements.txt
```

## Reproducing the results

1. Download the raw dataset from Mendeley Data.
2. Place the CSV file in `data/raw/`.
3. Run `notebooks/01_freshtrack_e_nose_modeling_pipeline.ipynb` from top to bottom.
4. Confirm that the primary protocol is `class_time_blocked`.
5. Use `outputs/tables/table_11_primary_protocol_ranked_results.csv` and `outputs/tables/table_12_best_model_classification_report.csv` for manuscript reporting.

## Why temporal blocked validation is primary

Random stratified splits can lead to overly optimistic results in time-series electronic-nose data because adjacent time windows can be highly similar. The paper-safe protocol therefore uses class-wise temporal blocked validation and non-overlapping windows.

## Expected primary output

The expected primary model is a LightGBM classifier with a 15-minute non-overlapping window. Minor numerical differences may occur across library versions and hardware.


## Repository scope note

This package is limited to the scientific reproducibility workflow. It does not include web application deployment code.
