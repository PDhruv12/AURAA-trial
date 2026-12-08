# AURAA comparative evaluation

seeds: [0, 1, 2] · with several seeds cells show mean ± std, with one seed the patient-level bootstrap 95% CI

Paired tables: ΔAUROC = macro AUROC(novel) − AUROC(baseline), averaged over seeds, on the same test samples. 95% CI and P(Δ ≤ 0) come from a paired patient-level bootstrap (one-sided p for "novel beats baseline"); seed std is the spread of Δ across training seeds. The raw p-values are per cell; "Holm-adjusted" controls the family-wise error over all of a task's cells, use it for claims.

## hypo10

### clean

| subset   | model       |   n | auroc                | auprc                |
|:---------|:------------|----:|:---------------------|:---------------------|
| all      | baseline    | 388 | 0.765 ± 0.015        | 0.097 ± 0.014        |
| all      | current_map | 388 | 0.744 [0.611, 0.896] | 0.107 [0.062, 0.208] |
| all      | novel       | 388 | 0.791 ± 0.021        | 0.117 ± 0.032        |

Paired comparison:

| subset   |   ΔAUROC (novel − baseline) | 95% CI           |   P(Δ ≤ 0) |   Holm-adjusted |   seed std | seeds   |
|:---------|----------------------------:|:-----------------|-----------:|----------------:|-----------:|:--------|
| all      |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |

### gap

|   hours | model    |   n | auroc         | auprc         |
|--------:|:---------|----:|:--------------|:--------------|
|       0 | baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 |
|       0 | novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 |

Paired comparison:

|   hours |   ΔAUROC (novel − baseline) | 95% CI           |   P(Δ ≤ 0) |   Holm-adjusted |   seed std | seeds   |
|--------:|----------------------------:|:-----------------|-----------:|----------------:|-----------:|:--------|
|       0 |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |

### noise

|   rho | type     | model    |   n | auroc         | auprc         |
|------:|:---------|:---------|----:|:--------------|:--------------|
|   0   | drift    | baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 |
|   0   | drift    | novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 |
|   0   | flatline | baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 |
|   0   | flatline | novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 |
|   0   | step     | baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 |
|   0   | step     | novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 |
|   0.5 | drift    | baseline | 388 | 0.772 ± 0.003 | 0.097 ± 0.006 |
|   0.5 | drift    | novel    | 388 | 0.765 ± 0.024 | 0.116 ± 0.043 |
|   0.5 | flatline | baseline | 388 | 0.750 ± 0.020 | 0.091 ± 0.012 |
|   0.5 | flatline | novel    | 388 | 0.777 ± 0.021 | 0.105 ± 0.017 |
|   0.5 | step     | baseline | 388 | 0.766 ± 0.017 | 0.096 ± 0.013 |
|   0.5 | step     | novel    | 388 | 0.774 ± 0.020 | 0.100 ± 0.014 |

Paired comparison:

|   rho | type     |   ΔAUROC (novel − baseline) | 95% CI           |   P(Δ ≤ 0) |   Holm-adjusted |   seed std | seeds   |
|------:|:---------|----------------------------:|:-----------------|-----------:|----------------:|-----------:|:--------|
|   0   | flatline |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |
|   0.5 | flatline |                       0.027 | [-0.020, +0.074] |      0.166 |            0.85 |      0.019 | 0+1+2   |
|   0   | step     |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |
|   0.5 | step     |                       0.007 | [-0.033, +0.049] |      0.374 |            1    |      0.023 | 0+1+2   |
|   0   | drift    |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |
|   0.5 | drift    |                      -0.007 | [-0.041, +0.024] |      0.721 |            1    |      0.025 | 0+1+2   |

### channel

| drop   | model    |   n | auroc         | auprc         |
|:-------|:---------|----:|:--------------|:--------------|
| ABP    | baseline | 388 | 0.687 ± 0.018 | 0.079 ± 0.005 |
| ABP    | novel    | 388 | 0.678 ± 0.039 | 0.081 ± 0.017 |
| none   | baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 |
| none   | novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 |

Paired comparison:

| drop   |   ΔAUROC (novel − baseline) | 95% CI           |   P(Δ ≤ 0) |   Holm-adjusted |   seed std | seeds   |
|:-------|----------------------------:|:-----------------|-----------:|----------------:|-----------:|:--------|
| none   |                       0.026 | [-0.009, +0.060] |      0.085 |            0.85 |      0.028 | 0+1+2   |
| ABP    |                      -0.009 | [-0.056, +0.030] |      0.688 |            1    |      0.022 | 0+1+2   |

### reliability

|   rho | type     | model   |   n | auroc         | auprc         | r_detect_auroc   | r_mean_clean   | r_mean_corrupt   |
|------:|:---------|:--------|----:|:--------------|:--------------|:-----------------|:---------------|:-----------------|
|   0.5 | drift    | novel   | 388 | 0.765 ± 0.024 | 0.116 ± 0.043 | 0.878 ± 0.003    | 0.933 ± 0.015  | 0.374 ± 0.034    |
|   0.5 | flatline | novel   | 388 | 0.777 ± 0.021 | 0.105 ± 0.017 | 0.949 ± 0.008    | 0.722 ± 0.041  | 0.088 ± 0.030    |
|   0.5 | step     | novel   | 388 | 0.774 ± 0.020 | 0.100 ± 0.014 | 0.996 ± 0.001    | 0.912 ± 0.025  | 0.001 ± 0.000    |

### attention

| model    |   n | auroc         | auprc         | token_share_ehr   | ehr_mass_mean   | ehr_mass_ratio_mean   |
|:---------|----:|:--------------|:--------------|:------------------|:----------------|:----------------------|
| baseline | 388 | 0.765 ± 0.015 | 0.097 ± 0.014 | 0.195 ± 0.000     | 0.507 ± 0.041   | 2.881 ± 0.212         |
| novel    | 388 | 0.791 ± 0.021 | 0.117 ± 0.032 | 0.333 ± 0.000     | 0.534 ± 0.057   | 1.601 ± 0.171         |
