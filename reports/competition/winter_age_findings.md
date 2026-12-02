# Why young deer outside June–September are (almost) never recognised

Summary of every test of the question, 18–21 Nov 2026. All on train + val with
the competition CV folds unless stated; the test split was not used.

| Test | Result |
|---|---|
| Error analysis of the frozen model | 32 of 42 missed young deer on test are October–May; their median p(young) 0.06 ≈ adults' 0.025 |
| CV, all photos (4,163) | age F1 Jun–Sep 0.87, Jan–May 0.03–0.16, Oct–Dec 0.03–0.14 (per model); AP Oct–May 0.09–0.14 vs 0.054 random |
| Oversampling winter young 4× in training (`cv_age`) | 5 → 7 of 128 found, 26 → 28 adults flagged; AP 0.091 → 0.100; the model memorised the copies |
| Whole photo instead of crop (Phase 4, val, 25 winter young) | AP 0.16–0.25 vs crops 0.18–0.20: no reliable gain |
| Contact sheets (24 winter "young" errors) | ~15 look like ordinary adults; ~5 not judgeable; another deer in frame in only 2 |
| **Blind human test** (`src/blind_test.py`; 40 winter crops: 20 young, 20 antlerless adults, one non-expert) | **19 / 40 correct, chance level** (p = 0.68); confident answers no better (9 / 19); Oct–Apr only 13 / 34; all 6 May photos right (newborn spotted fawns) |
| **Size** (`src/winter_size_test.py`; box size, shape, position, height relative to the same camera's median) | AP 0.080 vs image model 0.114 (random 0.054); image + size 0.104; winter young are only ~2% smaller than does at the same camera |
| **Foundation models** (`kaggle/ohdeer_fm_probe.py`, Kaggle; 1,618 winter antlerless photos, 128 young, random AP 0.079) | our ensemble AP 0.124 / AUC 0.555; SigLIP 2 zero-shot 0.166 / 0.624; SigLIP 2 features + logistic regression 0.131 / 0.604; DINOv2 features + LR 0.119 / 0.623; Qwen2.5-VL-7B (524-photo subset, random AP 0.244) crop 0.325 / 0.588, whole photo 0.336 / 0.609; all combined 0.179 / 0.648. AUC difference to ours: every 95% range includes 0. Best possible winter F1 (in-sample threshold) 0.19–0.24, e.g. 35 of 128 young found at 124 false alarms |
| **Seasonal threshold** (consequence) | the ensemble's winter "young" calls were 15 of 18 wrong (CV); requiring p ≥ 0.90 for antlerless deer Oct–May: CV age F1 0.790 → 0.799; test 0.780 → 0.810 (false young 14 → 5, young found unchanged) |

## Conclusion

In a single trail-camera photo, a young deer after its spots fade (from about
October) cannot be told from an antlerless adult: not by the network, not by a
person looking at the same crop, and not by its size, because the unknown
distance to the camera varies far more than a yearling differs from a doe. The
volunteers' winter "young" labels likely draw on context the photo doesn't hold
(other photos of the burst, a doe nearby). Hand-measured body proportions
(landmarks) were therefore not pursued: they measure the same crop that a person
could not judge.

What would help, beyond one photo: the whole visit (several photos, a doe with a
smaller follower), a known distance or scale reference at each camera, or
expert-checked labels for yearlings.

For users: treat `ADULT` from October to May with care. In May, newborn spotted
fawns are recognised well.
