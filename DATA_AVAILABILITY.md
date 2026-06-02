# Data Availability

The raw electronic-nose beef-quality dataset used in this study is publicly available from Mendeley Data:

- D. R. Wijaya, "Electronic nose dataset for beef quality monitoring under an uncontrolled environment," Mendeley Data, V2, 2018, doi: `10.17632/mwmhh766fc.2`.
- Related article: D. R. Wijaya, R. Sarno, and E. Zulaika, "Electronic nose dataset for beef quality monitoring in uncontrolled ambient conditions," *Data in Brief*, vol. 21, pp. 2414–2420, 2018, doi: `10.1016/j.dib.2018.11.091`.

The raw third-party dataset is not redistributed in this package by default. Reproducibility instructions are provided in `data/raw/README.md`.

This repository includes derived and paper-ready outputs generated from the computational workflow:

- `data/processed/`: cleaned, smoothed, and window-level feature datasets.
- `outputs/tables/`: paper-ready tables in CSV and XLSX formats.
- `outputs/figures/`: paper-ready figures in PNG format.
- `outputs/models/`: trained model artifacts and metadata for reproducible inference.

Users should verify the license and citation requirements of the original dataset before redistributing derived data outside this repository.
