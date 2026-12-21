| variant | group | n | Recall@10 | NDCG@10 | intrusion |
|---|---|---|---|---|---|
| baseline | image | 40 | 0.225 | 0.115 | 0.940 |
| baseline | pdf | 38 | 1.000 | 0.957 | 0.000 |
| baseline | video | 27 | 0.000 | 0.000 | 1.000 |
| baseline | image,pdf | 13 | 0.174 | 0.317 | - |
| centered | image | 40 | 0.925 | 0.547 | 0.527 |
| centered | pdf | 38 | 1.000 | 0.975 | 0.005 |
| centered | video | 27 | 0.148 | 0.059 | 0.952 |
| centered | image,pdf | 13 | 0.288 | 0.443 | - |
| z-score | image | 40 | 1.000 | 0.832 | 0.025 |
| z-score | pdf | 38 | 0.974 | 0.949 | 0.226 |
| z-score | video | 27 | 0.444 | 0.252 | 0.604 |
| z-score | image,pdf | 13 | 0.469 | 0.631 | - |
| rrf | image | 40 | 0.875 | 0.760 | 0.600 |
| rrf | pdf | 38 | 0.947 | 0.591 | 0.700 |
| rrf | video | 27 | 0.444 | 0.185 | 0.700 |
| rrf | image,pdf | 13 | 0.377 | 0.470 | - |
| z-score+dedupe | image | 40 | 1.000 | 0.832 | 0.025 |
| z-score+dedupe | pdf | 38 | 0.974 | 0.949 | 0.226 |
| z-score+dedupe | video | 27 | 0.444 | 0.248 | 0.615 |
| z-score+dedupe | image,pdf | 13 | 0.469 | 0.631 | - |

video frames kept after dedupe: 304 of 592

| moment window | dedupe | n | mean tIoU | share tIoU>=0.5 |
|---|---|---|---|---|
| within 0.02 of max | False | 27 | 0.160 | 0.037 |
| within 0.02 of max | True | 27 | 0.160 | 0.074 |
| within 0.05 of max | False | 27 | 0.332 | 0.296 |
| within 0.05 of max | True | 27 | 0.295 | 0.222 |