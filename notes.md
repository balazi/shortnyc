# EDA checklist

The submitted `EDA.ipynb` includes executed outputs and completes these notebook checks:

- [x] Fetch `sample.csv:latest` from the `nyc_airbnb` W&B project and load it into a dataframe.
- [x] Explain the exploration and cleaning decisions in Markdown.
- [x] Inspect missing values and explain that inference-time preprocessing, not EDA, handles imputation.
- [x] Keep nightly prices in the inclusive range `$10 <= price <= $350`.
- [x] Convert `last_review` to datetime.
- [x] Re-run the profile after cleaning.
- [x] Finish the W&B run.
- [x] Run all notebook cells and save the notebook as `EDA.ipynb` in the repository root.

The reviewer still needs access to the public W&B project to verify the artifact and run history.
