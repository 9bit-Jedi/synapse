# MSR-VTT 1k-A text-to-video sanity check

1,000 test clips (friedrichor/MSR-VTT msrvtt_test_1k.json), 1 caption per clip, 16048 frames at 1 fps, short side 256. Recall@K = share of the 1,000 captions whose own clip is in the top K of 1,000 clips (numerator: captions with rank <= K, denominator: 1,000 captions). Reference (assumption from published numbers, not measured here): zero-shot CLIP mean-pooled R@1 about 0.31, R@10 about 0.64.

| video representation | R@1 | R@5 | R@10 | median rank |
|---|---|---|---|---|
| whole clip (mean of frame vectors) | 0.346 | 0.578 | 0.680 | 3 |
| best frame | 0.321 | 0.572 | 0.667 | 4 |
| best 4 s window | 0.345 | 0.568 | 0.678 | 4 |

run time: 2822 s
