## Table 1. Sample and income cleaning

|                        | 0                  | 1                  |
|:-----------------------|:-------------------|:-------------------|
| wave                   | 80                 | 75                 |
| respondents            | 21711              | 12780              |
| income_blank           | 1047               | 4176               |
| income_out_of_range    | 81                 | 12                 |
| income_usable          | 20324              | 8324               |
| lustra_under_100       | []                 | []                 |
| p01                    | 4000.0             | 5000.0             |
| p10                    | 20000.0            | 16000.0            |
| p25                    | 32000.0            | 25000.0            |
| p50                    | 60000.0            | 50000.0            |
| p75                    | 110000.0           | 98000.0            |
| p90                    | 200000.0           | 186800.0           |
| p99                    | 676620.0000000026  | 1336447.3300000103 |
| base_rel25             | 0.2594469592599882 | 0.2600913022585295 |
| base_rel10             | 0.1020960440858098 | 0.104997597308986  |
| owners_among_reporters | 0.1641409171422948 | 0.2284959154252763 |

## Table 2. Nested-CV discrimination (pooled out-of-fold AUC [95% bootstrap CI]), by wave, target, tier, model

|   survey | target   | set           | model   |     n |     base | AUC                  |   AUPRC |   Brier |   Cal. slope |
|---------:|:---------|:--------------|:--------|------:|---------:|:---------------------|--------:|--------:|-------------:|
|       80 | y_rel25  | T0            | LR      | 20324 | 0.259447 | 0.694 [0.686, 0.702] |   0.428 |   0.175 |         0.98 |
|       80 | y_rel25  | T0            | LGBM    | 20324 | 0.259447 | 0.709 [0.701, 0.716] |   0.453 |   0.172 |         1.02 |
|       80 | y_rel25  | T0            | HGB     | 20324 | 0.259447 | 0.702 [0.694, 0.710] |   0.446 |   0.173 |         1.11 |
|       80 | y_rel25  | T0+T1         | LR      | 20324 | 0.259447 | 0.697 [0.690, 0.705] |   0.436 |   0.174 |         0.98 |
|       80 | y_rel25  | T0+T1         | LGBM    | 20324 | 0.259447 | 0.712 [0.704, 0.720] |   0.462 |   0.171 |         1.04 |
|       80 | y_rel25  | T0+T1         | HGB     | 20324 | 0.259447 | 0.705 [0.697, 0.713] |   0.45  |   0.173 |         1.12 |
|       80 | y_rel25  | T0+T1+T3      | LR      | 20324 | 0.259447 | 0.736 [0.728, 0.744] |   0.487 |   0.166 |         1    |
|       80 | y_rel25  | T0+T1+T3      | LGBM    | 20324 | 0.259447 | 0.765 [0.757, 0.772] |   0.554 |   0.157 |         1.02 |
|       80 | y_rel25  | T0+T1+T3      | HGB     | 20324 | 0.259447 | 0.760 [0.752, 0.767] |   0.542 |   0.159 |         1.08 |
|       80 | y_rel25  | exposure_only | LGBM    | 20324 | 0.259447 | 0.566 [0.558, 0.575] |   0.305 |   0.19  |         0.77 |
|       80 | y_rel10  | T0            | LR      | 20324 | 0.102096 | 0.704 [0.693, 0.715] |   0.195 |   0.087 |         0.97 |
|       80 | y_rel10  | T0            | LGBM    | 20324 | 0.102096 | 0.712 [0.701, 0.723] |   0.211 |   0.087 |         0.93 |
|       80 | y_rel10  | T0            | HGB     | 20324 | 0.102096 | 0.705 [0.693, 0.716] |   0.201 |   0.087 |         1.05 |
|       80 | y_rel10  | T0+T1         | LR      | 20324 | 0.102096 | 0.708 [0.696, 0.719] |   0.205 |   0.087 |         0.96 |
|       80 | y_rel10  | T0+T1         | LGBM    | 20324 | 0.102096 | 0.715 [0.703, 0.725] |   0.22  |   0.086 |         0.93 |
|       80 | y_rel10  | T0+T1         | HGB     | 20324 | 0.102096 | 0.707 [0.694, 0.718] |   0.21  |   0.087 |         1.09 |
|       80 | y_rel10  | T0+T1+T3      | LR      | 20324 | 0.102096 | 0.748 [0.737, 0.758] |   0.258 |   0.084 |         1.03 |
|       80 | y_rel10  | T0+T1+T3      | LGBM    | 20324 | 0.102096 | 0.775 [0.764, 0.785] |   0.344 |   0.08  |         0.99 |
|       80 | y_rel10  | T0+T1+T3      | HGB     | 20324 | 0.102096 | 0.768 [0.756, 0.778] |   0.331 |   0.08  |         1.01 |
|       80 | y_rel10  | exposure_only | LGBM    | 20324 | 0.102096 | 0.548 [0.535, 0.561] |   0.118 |   0.092 |         0.43 |
|       75 | y_rel25  | T0            | LR      |  8324 | 0.260091 | 0.683 [0.671, 0.696] |   0.403 |   0.178 |         1.05 |
|       75 | y_rel25  | T0            | LGBM    |  8324 | 0.260091 | 0.691 [0.678, 0.704] |   0.419 |   0.176 |         0.88 |
|       75 | y_rel25  | T0            | HGB     |  8324 | 0.260091 | 0.680 [0.668, 0.694] |   0.412 |   0.178 |         1.08 |
|       75 | y_rel25  | T0+T3         | LR      |  8324 | 0.260091 | 0.726 [0.715, 0.739] |   0.482 |   0.168 |         1.01 |
|       75 | y_rel25  | T0+T3         | LGBM    |  8324 | 0.260091 | 0.753 [0.743, 0.765] |   0.536 |   0.16  |         0.95 |
|       75 | y_rel25  | T0+T3         | HGB     |  8324 | 0.260091 | 0.743 [0.732, 0.755] |   0.522 |   0.163 |         1.1  |
|       75 | y_rel25  | exposure_only | LGBM    |  8324 | 0.260091 | 0.554 [0.540, 0.568] |   0.309 |   0.192 |         0.52 |
|       75 | y_rel10  | T0            | LR      |  8324 | 0.104998 | 0.679 [0.661, 0.697] |   0.181 |   0.091 |         1.09 |
|       75 | y_rel10  | T0            | LGBM    |  8324 | 0.104998 | 0.679 [0.662, 0.698] |   0.186 |   0.091 |         0.72 |
|       75 | y_rel10  | T0            | HGB     |  8324 | 0.104998 | 0.668 [0.650, 0.686] |   0.173 |   0.091 |         1.02 |
|       75 | y_rel10  | T0+T3         | LR      |  8324 | 0.104998 | 0.734 [0.716, 0.752] |   0.26  |   0.087 |         1.01 |
|       75 | y_rel10  | T0+T3         | LGBM    |  8324 | 0.104998 | 0.757 [0.741, 0.774] |   0.326 |   0.083 |         0.85 |
|       75 | y_rel10  | T0+T3         | HGB     |  8324 | 0.104998 | 0.748 [0.732, 0.764] |   0.309 |   0.084 |         1.04 |
|       75 | y_rel10  | exposure_only | LGBM    |  8324 | 0.104998 | 0.548 [0.528, 0.569] |   0.127 |   0.094 |         0.39 |

## Table 3. Within-decade AUC (2023 wave, LightGBM)

| target   | set           |   auc |   dec1980 |   dec1990 |   dec2000 |   dec2010 |
|:---------|:--------------|------:|----------:|----------:|----------:|----------:|
| y_rel25  | T0            | 0.709 |     0.699 |     0.736 |     0.684 |     0.717 |
| y_rel25  | T0+T1         | 0.712 |     0.7   |     0.735 |     0.689 |     0.721 |
| y_rel25  | T0+T1+T3      | 0.765 |     0.712 |     0.752 |     0.724 |     0.786 |
| y_rel25  | exposure_only | 0.566 |     0.489 |     0.498 |     0.525 |     0.595 |
| y_rel10  | T0            | 0.712 |     0.656 |     0.736 |     0.692 |     0.731 |
| y_rel10  | T0+T1         | 0.715 |     0.656 |     0.735 |     0.696 |     0.734 |
| y_rel10  | T0+T1+T3      | 0.775 |     0.7   |     0.765 |     0.734 |     0.797 |
| y_rel10  | exposure_only | 0.548 |     0.489 |     0.479 |     0.514 |     0.581 |

## Table 4. Out-of-time transfer

| analysis       | target   | set   | model   |   n_test | AUC                  |
|:---------------|:---------|:------|:--------|---------:|:---------------------|
| train80_test75 | y_rel25  | T0    | LGBM    |     8324 | 0.700 [0.687, 0.713] |
| train75_test80 | y_rel25  | T0    | LGBM    |    20324 | 0.693 [0.685, 0.701] |
| train80_test75 | y_rel25  | T0    | LR      |     8324 | 0.691 [0.679, 0.704] |
| train75_test80 | y_rel25  | T0    | LR      |    20324 | 0.686 [0.678, 0.694] |
| train80_test75 | y_rel25  | T0+T3 | LGBM    |     8324 | 0.737 [0.726, 0.749] |
| train75_test80 | y_rel25  | T0+T3 | LGBM    |    20324 | 0.727 [0.719, 0.735] |
| train80_test75 | y_rel25  | T0+T3 | LR      |     8324 | 0.715 [0.704, 0.728] |
| train75_test80 | y_rel25  | T0+T3 | LR      |    20324 | 0.710 [0.701, 0.718] |
| train80_test75 | y_rel10  | T0    | LGBM    |     8324 | 0.700 [0.683, 0.717] |
| train75_test80 | y_rel10  | T0    | LGBM    |    20324 | 0.688 [0.676, 0.700] |
| train80_test75 | y_rel10  | T0    | LR      |     8324 | 0.688 [0.670, 0.705] |
| train75_test80 | y_rel10  | T0    | LR      |    20324 | 0.694 [0.683, 0.704] |
| train80_test75 | y_rel10  | T0+T3 | LGBM    |     8324 | 0.759 [0.743, 0.774] |
| train75_test80 | y_rel10  | T0+T3 | LGBM    |    20324 | 0.731 [0.720, 0.741] |
| train80_test75 | y_rel10  | T0+T3 | LR      |     8324 | 0.732 [0.715, 0.749] |
| train75_test80 | y_rel10  | T0+T3 | LR      |    20324 | 0.720 [0.708, 0.730] |

## Table 5. Sensitivities (2023 wave, LightGBM, T0+T1+T3 unless noted)

| set                   | target   |   n_test | AUC                  |
|:----------------------|:---------|---------:|:---------------------|
| employees_only        | y_rel25  |    16988 | 0.774 [0.767, 0.782] |
| owners_only           | y_rel25  |     3336 | 0.709 [0.691, 0.727] |
| no_gender             | y_rel25  |    20324 | 0.748 [0.740, 0.756] |
| no_program            | y_rel25  |    20324 | 0.764 [0.757, 0.771] |
| no_FJ_salary          | y_rel25  |    20324 | 0.730 [0.722, 0.738] |
| T0_no_gender          | y_rel25  |    20324 | 0.677 [0.668, 0.685] |
| min_income_3000       | y_rel25  |    20161 | 0.765 [0.758, 0.772] |
| min_income_5000       | y_rel25  |    20117 | 0.763 [0.756, 0.771] |
| min_income_8000       | y_rel25  |    20006 | 0.763 [0.755, 0.770] |
| min_income_3000_rel10 | y_rel10  |    20161 | 0.778 [0.768, 0.787] |

## Table 6. Founding vs earnings on the same rows (T0, LightGBM)

| target              |   auc |   ci_lo |   ci_hi |   n_test |
|:--------------------|------:|--------:|--------:|---------:|
| y_f5                | 0.669 | nan     |  nan    |    16049 |
| y_rel25             | 0.705 | nan     |  nan    |    16049 |
| diff_rel25_minus_f5 | 0.037 |   0.023 |    0.05 |    16049 |

## Table 7. SHAP share by block and variable (2023, T0+T1+T3)

| Unnamed: 0   |   shap_share |
|:-------------|-------------:|
| T0           |         0.53 |
| T1           |         0.05 |
| T3           |         0.42 |


| Unnamed: 0          |   shap_share |
|:--------------------|-------------:|
| Gender              |        0.185 |
| FJ_salary_pct       |        0.179 |
| FJ_years_after_grad |        0.075 |
| Graduation_Year     |        0.066 |
| FJ_start_year       |        0.053 |
| Father_Occ          |        0.048 |
| School              |        0.047 |
| FJ_sector           |        0.047 |
| Campus              |        0.045 |
| GPA                 |        0.04  |
| FJ_size             |        0.038 |
| Age                 |        0.029 |
| FJ_position         |        0.027 |
| Program             |        0.027 |
| State_Before        |        0.026 |
| Mother_Education    |        0.017 |
| Scholarship_Pct     |        0.014 |
| Mother_Occ          |        0.012 |
| Father_Education    |        0.011 |
| Failed_Units        |        0.009 |
| FJ_abroad           |        0.002 |
| Scholarship         |        0.002 |
| Mexican             |        0     |

## Table 8. Gender fairness at the top-25% threshold

| Unnamed: 0   |     n |   base_rate |   selection_rate |   tpr |   fpr |   ppv |   auc | model          |
|:-------------|------:|------------:|-----------------:|------:|------:|------:|------:|:---------------|
| M            | 11814 |       0.34  |            0.401 | 0.609 | 0.294 | 0.517 | 0.723 | with_gender    |
| F            |  8510 |       0.147 |            0.063 | 0.227 | 0.035 | 0.532 | 0.748 | with_gender    |
| M            | 11814 |       0.34  |            0.329 | 0.53  | 0.225 | 0.548 | 0.721 | without_gender |
| F            |  8510 |       0.147 |            0.163 | 0.421 | 0.119 | 0.38  | 0.742 | without_gender |

## Table 9. Program effects (mean SHAP, programs with n ≥ 100)

| Program                                               |    n |   rate |   mean_shap |
|:------------------------------------------------------|-----:|-------:|------------:|
| Ingeniero en Biotecnologia                            |  430 |  0.172 |      -0.213 |
| Licenciado en Mercadotecnia y Comunicacion            |  259 |  0.104 |      -0.193 |
| Licenciado en Ciencias de la Comunicacion             |  570 |  0.089 |      -0.141 |
| Licenciado en Administracion y Estrategia de Negocios | 1450 |  0.211 |      -0.111 |
| Licenciado en Relaciones Internacionales              |  503 |  0.167 |      -0.092 |
| Licenciado en Mercadotecnia                           | 1053 |  0.179 |      -0.081 |
| Ingeniero en Electronica y Comunicaciones             |  373 |  0.29  |      -0.068 |
| Licenciado en Sistemas de Computacion Administrativa  |  359 |  0.214 |      -0.067 |
| Licenciado en Animacion y Arte Digital                |  249 |  0.096 |      -0.03  |
| Ingeniero Civil                                       |  414 |  0.275 |      -0.027 |

…

| Program                                            |    n |   rate |   mean_shap |
|:---------------------------------------------------|-----:|-------:|------------:|
| Contador Publico Financiero                        |  360 |  0.264 |       0.024 |
| Licenciado en Derecho                              |  408 |  0.248 |       0.029 |
| Ingeniero Quimico Administrador                    |  319 |  0.354 |       0.042 |
| Ingeniero Mecanico Administrador                   |  622 |  0.376 |       0.055 |
| Ingeniero en Negocios y Tecnologias de Informacion |  122 |  0.484 |       0.064 |
| Ingeniero en Mecatronica                           | 1111 |  0.354 |       0.072 |
| Contador Publico                                   |  363 |  0.284 |       0.079 |
| Licenciado en Administracion Financiera            |  859 |  0.352 |       0.247 |
| Licenciado en Economia                             |  278 |  0.378 |       0.291 |
| Ingeniero en Tecnologias Computacionales           |  234 |  0.5   |       0.406 |