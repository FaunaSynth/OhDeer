# Contact-sheet review of confident errors (20 Nov 2026)

Sheets: `src/contact_sheets.py` → `reports/competition/contact_sheets/` (images
git-ignored, regenerate with the script; tile list in `review.csv`). Source:
CV out-of-fold predictions of `crop384_all` (train + val, 4,163 images), errors
with probability ≥ 0.85 on the wrong side. Sampled with seed 0.

| Category | Confident errors | Sampled | Reviewed (first pass) |
|---|---|---|---|
| A: young Oct–May, model adult | 114 | 36 | 24 |
| B: young Jun–Sep, model adult | 106 | 24 | 12 |
| C: adult, model young | 21 | 21 | 12 |
| D: antlered (certain label), model antlerless | 135 | 36 | 12 |
| E: antlerless, model antlered | 56 | 24 | 12 |

## First-pass observations (72 tiles)

- **A (winter young):** ~15 of 24 look like ordinary adults; ~5 not judgeable
  (blur, half a body at the frame edge); ~4 look young (big ears, short face;
  one May deer with spots). **Other deer in frame: 2 of 24.**
- **B (summer young):** the box is on the adult doe while the label refers to a
  fawn (other deer in frame, or a nursing doe with udder visible); 2 of 12 not
  judgeable (overexposed IR, blur).
- **C (false young):** the model is right about the boxed deer: spotted fawns, or
  a box containing a doe with two spotted fawns, labelled adult.
- **D (missed antlered):** ~6 of 12 are plainly does without antlers; 2 not
  judgeable; a few may carry small velvet antlers.
- **E (false antlered):** outright label errors: bucks with clearly visible
  antlers (velvet in June, hard antlers in October and January) labelled antlerless.

## Conclusions

1. The data has **one row per photo** (one box, one label), but photos often
   hold several deer, and volunteers classify 3-photo bursts. The label can
   describe a deer other than the boxed one, in both directions (B and C). Many
   "errors" are therefore not model errors; F1 has a ceiling below 1.
2. Clear label errors exist in both tasks. The hidden labels presumably share
   them, so cleaning training labels is low priority.
3. Winter yearlings mostly look like adults (consistent with CV `age`).
4. Companion deer are rare in winter-young photos → **context branch dropped**.
5. ~15–20% of errors are unusable images (overexposed IR, blur, deer cut off)
   → image-quality / partly-visible flag as an additional prediction and review
   trigger.
6. To test once a detector is in the tool: classify every deer in multi-deer
   photos instead of only the top box (may not help: B and C disagree in both
   directions).
