
### image (n=200, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.945 [0.910-0.975] | 0.786 [0.742-0.825] | 0.052 | +0.005 |
| oracle, true modality only (best frame) | 0.950 [0.915-0.975] | 0.788 [0.745-0.830] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.105 [0.065-0.150] | 0.055 [0.031-0.083] | 0.983 | +0.845 |
| z-score on documents (best frame) | 0.950 [0.920-0.980] | 0.788 [0.746-0.827] | 0.006 | +0.000 |
| Platt scaling (best frame) | 0.950 [0.915-0.980] | 0.788 [0.745-0.830] | 0.019 | +0.000 |
| oracle, true modality only (top-3 frames) | 0.950 [0.920-0.980] | 0.788 [0.747-0.826] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.105 [0.060-0.145] | 0.055 [0.030-0.083] | 0.983 | +0.845 |
| z-score on documents (top-3 frames) | 0.950 [0.920-0.980] | 0.788 [0.746-0.830] | 0.006 | +0.000 |
| Platt scaling (top-3 frames) | 0.950 [0.920-0.975] | 0.788 [0.747-0.828] | 0.015 | +0.000 |
| oracle, true modality only (4 s windows) | 0.950 [0.920-0.975] | 0.788 [0.744-0.829] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.105 [0.065-0.150] | 0.055 [0.030-0.081] | 0.983 | +0.845 |
| z-score on documents (4 s windows) | 0.950 [0.915-0.975] | 0.788 [0.746-0.827] | 0.005 | +0.000 |
| Platt scaling (4 s windows) | 0.950 [0.915-0.975] | 0.788 [0.743-0.831] | 0.011 | +0.000 |

### pdf (n=200, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.840 [0.790-0.885] | 0.646 [0.595-0.696] | 0.141 | +0.020 |
| oracle, true modality only (best frame) | 0.860 [0.810-0.905] | 0.693 [0.642-0.744] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.860 [0.810-0.905] | 0.693 [0.643-0.745] | 0.000 | +0.000 |
| z-score on documents (best frame) | 0.715 [0.650-0.780] | 0.497 [0.440-0.551] | 0.449 | +0.145 |
| Platt scaling (best frame) | 0.745 [0.680-0.805] | 0.585 [0.525-0.645] | 0.353 | +0.115 |
| oracle, true modality only (top-3 frames) | 0.860 [0.815-0.905] | 0.693 [0.637-0.746] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.860 [0.815-0.905] | 0.693 [0.642-0.746] | 0.000 | +0.000 |
| z-score on documents (top-3 frames) | 0.715 [0.650-0.775] | 0.497 [0.443-0.554] | 0.449 | +0.145 |
| Platt scaling (top-3 frames) | 0.745 [0.680-0.810] | 0.585 [0.525-0.647] | 0.352 | +0.115 |
| oracle, true modality only (4 s windows) | 0.860 [0.815-0.905] | 0.693 [0.643-0.740] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.860 [0.815-0.905] | 0.693 [0.639-0.746] | 0.000 | +0.000 |
| z-score on documents (4 s windows) | 0.715 [0.650-0.775] | 0.497 [0.440-0.550] | 0.449 | +0.145 |
| Platt scaling (4 s windows) | 0.745 [0.685-0.805] | 0.585 [0.526-0.647] | 0.352 | +0.115 |

### video-strict (n=300, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.077 [0.047-0.107] | 0.033 [0.020-0.047] | 0.504 | +0.040 |
| oracle, true modality only (best frame) | 0.117 [0.083-0.153] | 0.058 [0.040-0.077] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.998 | +0.117 |
| z-score on documents (best frame) | 0.027 [0.010-0.047] | 0.014 [0.005-0.025] | 0.816 | +0.090 |
| Platt scaling (best frame) | 0.033 [0.013-0.053] | 0.017 [0.007-0.030] | 0.743 | +0.083 |
| oracle, true modality only (top-3 frames) | 0.117 [0.083-0.153] | 0.064 [0.043-0.087] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.999 | +0.117 |
| z-score on documents (top-3 frames) | 0.030 [0.013-0.050] | 0.014 [0.005-0.025] | 0.823 | +0.087 |
| Platt scaling (top-3 frames) | 0.040 [0.020-0.063] | 0.021 [0.009-0.035] | 0.749 | +0.077 |
| oracle, true modality only (4 s windows) | 0.120 [0.083-0.160] | 0.059 [0.041-0.081] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.999 | +0.120 |
| z-score on documents (4 s windows) | 0.027 [0.010-0.047] | 0.011 [0.003-0.018] | 0.825 | +0.093 |
| Platt scaling (4 s windows) | 0.033 [0.017-0.053] | 0.014 [0.006-0.024] | 0.763 | +0.087 |

### video-class (n=281, labels: class)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.213 [0.189-0.240] | 0.201 [0.175-0.226] | 0.513 | +0.222 |
| oracle, true modality only (best frame) | 0.435 [0.404-0.465] | 0.456 [0.424-0.487] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.998 | +0.434 |
| z-score on documents (best frame) | 0.092 [0.072-0.113] | 0.080 [0.063-0.098] | 0.819 | +0.343 |
| Platt scaling (best frame) | 0.431 [0.401-0.462] | 0.450 [0.419-0.480] | 0.010 | +0.004 |
| oracle, true modality only (top-3 frames) | 0.441 [0.411-0.472] | 0.466 [0.432-0.497] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.999 | +0.441 |
| z-score on documents (top-3 frames) | 0.088 [0.071-0.106] | 0.078 [0.062-0.096] | 0.826 | +0.354 |
| Platt scaling (top-3 frames) | 0.437 [0.405-0.471] | 0.460 [0.427-0.495] | 0.010 | +0.004 |
| oracle, true modality only (4 s windows) | 0.445 [0.413-0.475] | 0.470 [0.434-0.505] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.001 [0.000-0.003] | 0.001 [0.000-0.002] | 0.999 | +0.444 |
| z-score on documents (4 s windows) | 0.092 [0.073-0.111] | 0.080 [0.063-0.099] | 0.828 | +0.353 |
| Platt scaling (4 s windows) | 0.440 [0.410-0.468] | 0.464 [0.430-0.495] | 0.011 | +0.004 |

### image+pdf (n=13, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.544 [0.380-0.701] | 0.596 [0.458-0.730] | - | +0.100 |
| oracle, true modality only (best frame) | 0.644 [0.496-0.793] | 0.632 [0.483-0.793] | - | +0.000 |
| baseline raw cosine (best frame) | 0.157 [0.115-0.210] | 0.270 [0.232-0.317] | - | +0.487 |
| z-score on documents (best frame) | 0.644 [0.497-0.790] | 0.632 [0.476-0.792] | - | +0.000 |
| Platt scaling (best frame) | 0.613 [0.460-0.767] | 0.656 [0.525-0.793] | - | +0.031 |
| oracle, true modality only (top-3 frames) | 0.644 [0.497-0.774] | 0.632 [0.468-0.773] | - | +0.000 |
| baseline raw cosine (top-3 frames) | 0.157 [0.113-0.209] | 0.270 [0.232-0.315] | - | +0.487 |
| z-score on documents (top-3 frames) | 0.644 [0.489-0.792] | 0.632 [0.475-0.783] | - | +0.000 |
| Platt scaling (top-3 frames) | 0.613 [0.453-0.762] | 0.656 [0.515-0.791] | - | +0.031 |
| oracle, true modality only (4 s windows) | 0.644 [0.495-0.787] | 0.632 [0.471-0.792] | - | +0.000 |
| baseline raw cosine (4 s windows) | 0.157 [0.115-0.204] | 0.270 [0.229-0.315] | - | +0.487 |
| z-score on documents (4 s windows) | 0.644 [0.493-0.782] | 0.632 [0.478-0.793] | - | +0.000 |
| Platt scaling (4 s windows) | 0.613 [0.460-0.769] | 0.656 [0.526-0.796] | - | +0.031 |

### video-class (old overlap labels) (n=300, labels: class-overlap)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.166 [0.143-0.190] | 0.156 [0.132-0.182] | 0.504 | +0.164 |
| oracle, true modality only (best frame) | 0.329 [0.300-0.362] | 0.345 [0.312-0.376] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.998 | +0.329 |
| z-score on documents (best frame) | 0.072 [0.055-0.090] | 0.064 [0.049-0.079] | 0.816 | +0.257 |
| Platt scaling (best frame) | 0.326 [0.296-0.357] | 0.339 [0.306-0.371] | 0.011 | +0.004 |
| oracle, true modality only (top-3 frames) | 0.334 [0.304-0.367] | 0.349 [0.317-0.383] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.999 | +0.334 |
| z-score on documents (top-3 frames) | 0.069 [0.055-0.085] | 0.061 [0.045-0.078] | 0.823 | +0.265 |
| Platt scaling (top-3 frames) | 0.330 [0.301-0.360] | 0.342 [0.310-0.374] | 0.010 | +0.004 |
| oracle, true modality only (4 s windows) | 0.338 [0.308-0.370] | 0.356 [0.322-0.389] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.999 | +0.337 |
| z-score on documents (4 s windows) | 0.072 [0.055-0.089] | 0.063 [0.048-0.080] | 0.825 | +0.266 |
| Platt scaling (4 s windows) | 0.334 [0.304-0.364] | 0.349 [0.315-0.380] | 0.011 | +0.004 |

### image (Platt fitted on class labels) (n=200, labels: class)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.945 [0.910-0.975] | 0.786 [0.740-0.829] | 0.052 | +0.005 |
| oracle, true modality only (best frame) | 0.950 [0.920-0.975] | 0.788 [0.743-0.827] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.105 [0.065-0.145] | 0.055 [0.032-0.081] | 0.983 | +0.845 |
| z-score on documents (best frame) | 0.950 [0.920-0.975] | 0.788 [0.746-0.828] | 0.006 | +0.000 |
| Platt scaling (best frame) | 0.785 [0.725-0.840] | 0.680 [0.622-0.734] | 0.607 | +0.165 |
| oracle, true modality only (top-3 frames) | 0.950 [0.915-0.975] | 0.788 [0.744-0.828] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.105 [0.065-0.150] | 0.055 [0.032-0.080] | 0.983 | +0.845 |
| z-score on documents (top-3 frames) | 0.950 [0.915-0.980] | 0.788 [0.743-0.831] | 0.006 | +0.000 |
| Platt scaling (top-3 frames) | 0.805 [0.750-0.860] | 0.687 [0.631-0.744] | 0.571 | +0.145 |
| oracle, true modality only (4 s windows) | 0.950 [0.920-0.980] | 0.788 [0.749-0.828] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.105 [0.065-0.150] | 0.055 [0.032-0.082] | 0.983 | +0.845 |
| z-score on documents (4 s windows) | 0.950 [0.915-0.980] | 0.788 [0.748-0.829] | 0.005 | +0.000 |
| Platt scaling (4 s windows) | 0.815 [0.760-0.865] | 0.692 [0.636-0.747] | 0.563 | +0.135 |

### pdf (Platt fitted on class labels) (n=200, labels: class)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |
|---|---|---|---|---|
| v1 z-score (unit statistics, best frame) | 0.840 [0.785-0.885] | 0.646 [0.593-0.699] | 0.141 | +0.020 |
| oracle, true modality only (best frame) | 0.860 [0.810-0.905] | 0.693 [0.643-0.742] | 0.000 | +0.000 |
| baseline raw cosine (best frame) | 0.860 [0.810-0.905] | 0.693 [0.645-0.743] | 0.000 | +0.000 |
| z-score on documents (best frame) | 0.715 [0.650-0.770] | 0.497 [0.441-0.554] | 0.449 | +0.145 |
| Platt scaling (best frame) | 0.505 [0.435-0.570] | 0.411 [0.350-0.473] | 0.692 | +0.355 |
| oracle, true modality only (top-3 frames) | 0.860 [0.810-0.905] | 0.693 [0.640-0.747] | 0.000 | +0.000 |
| baseline raw cosine (top-3 frames) | 0.860 [0.805-0.905] | 0.693 [0.641-0.741] | 0.000 | +0.000 |
| z-score on documents (top-3 frames) | 0.715 [0.655-0.775] | 0.497 [0.439-0.552] | 0.449 | +0.145 |
| Platt scaling (top-3 frames) | 0.515 [0.445-0.585] | 0.419 [0.358-0.484] | 0.685 | +0.345 |
| oracle, true modality only (4 s windows) | 0.860 [0.810-0.905] | 0.693 [0.642-0.743] | 0.000 | +0.000 |
| baseline raw cosine (4 s windows) | 0.860 [0.810-0.905] | 0.693 [0.641-0.745] | 0.000 | +0.000 |
| z-score on documents (4 s windows) | 0.715 [0.650-0.775] | 0.497 [0.443-0.548] | 0.449 | +0.145 |
| Platt scaling (4 s windows) | 0.505 [0.440-0.575] | 0.412 [0.351-0.480] | 0.698 | +0.355 |

### moment localization (n=300, true video given, 4 s windows, 2 s stride)

| method | R1@0.5 | R1@0.7 | mIoU |
|---|---|---|---|
| whole video as the moment | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.282 [0.271-0.294] |
| best window only | 0.167 [0.127-0.210] | 0.037 [0.017-0.060] | 0.229 [0.201-0.257] |
| best window + neighbours within threshold (fold 0 uses 0.03, fold 1 uses 0.05, each chosen on the other fold) | 0.237 [0.190-0.287] | 0.107 [0.073-0.143] | 0.362 [0.335-0.389] |

run time: 77 s (scoring, calibration and metrics, after vectors were embedded)