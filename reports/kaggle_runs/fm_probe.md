# Do foundation models see winter age? (full)

October–May antlerless deer, train + val: 1618 photos, 128 young (random AP 0.079). VLM subset: 524 photos, 128 young (random AP 0.244). Blind test: the 40 crops a person scored 19 / 40 on.

| method | AP (all) | AUC (all) | AP (VLM subset) | AUC (VLM subset) | blind test |
|---|---|---|---|---|---|
| our CV ensemble (trained image classifier) | 0.124 | 0.555 | 0.341 | 0.558 | 26 / 40 |
| SigLIP 2 zero-shot | 0.166 | 0.624 | 0.370 | 0.613 | 16 / 40 |
| SigLIP 2 features + logistic regression | 0.131 | 0.604 | 0.347 | 0.603 | 22 / 40 |
| DINOv2 features + logistic regression | 0.119 | 0.623 | 0.338 | 0.632 | 26 / 40 |
| Qwen2.5-VL-7B-Instruct, crop | – | – | 0.325 | 0.588 | 20 / 40 |
| Qwen2.5-VL-7B-Instruct, whole photo | – | – | 0.336 | 0.609 | 22 / 40 |

AUC 0.5 = random; blind test: 20 / 40 expected by chance.