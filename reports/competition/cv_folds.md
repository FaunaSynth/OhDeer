# Competition CV folds

Built by `src/make_cv_folds.py`. 4163 readable train + val images, 5 folds grouped by `grid_cell`, stratified on subgroup x study area. Subgroups: the three classes, with young deer outside Jun-Sep and uncertain antler labels split out. Test split not included (locked).

Seed 259 of 300 kept. Worst deviation: size 0.27 pts, subgroup share 1.09 pts, study-area share 0.90 pts.

Leakage (groups crossing folds): trigger_id 0, capture_event_group 0, duplicate_group 0, camera_location_seq_no 0, grid_cell 0

| fold | images | grid_cells | antlered_adult | antlered_uncertain | antlerless_adult | antlerless_young | young_Oct_May |
|---|---|---|---|---|---|---|---|
| 0 | 827 | 57 | 224 | 18 | 415 | 144 | 26 |
| 1 | 838 | 56 | 230 | 19 | 415 | 141 | 33 |
| 2 | 824 | 52 | 226 | 17 | 416 | 143 | 22 |
| 3 | 830 | 56 | 234 | 18 | 415 | 142 | 21 |
| 4 | 844 | 53 | 244 | 18 | 414 | 142 | 26 |
