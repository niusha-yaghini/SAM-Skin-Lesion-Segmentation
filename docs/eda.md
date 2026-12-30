# Phase 03 | ISIC 2018 Task 1

The validator builds the local manifest from extracted filenames, decoded image dimensions and binary reference masks. It expresses foreground area as a fraction of the original image. Keep the official split assignments. Only train and validation enter the descriptive statistics, image galleries and resizing decisions.

## Development data

| Measure | Train | Validation |
| --- | ---: | ---: |
| Images | 2,594 | 100 |
| Unique resolutions | 206 | 21 |
| Width range (px) | 576–6,748 | 640–6,708 |
| Height range (px) | 540–4,499 | 480–4,461 |
| Median width / height ratio | 1.50 | 1.33 |
| Median lesion coverage | 13.81% | 21.64% |
| Middle 50% of coverage | 5.17–31.87% | 10.44–35.59% |
| Foreground share across all pixels | 22.62% | 24.71% |
| Below 5% coverage | 624 (24.06%) | 6 (6%) |
| 5% to below 50% | 1,676 | 81 |
| At least 50% | 294 | 13 |

The median weights images equally. The pooled pixel share gives larger images greater weight. The three area bins are descriptive choices, independent of model predictions. Only six validation examples fall in the smallest bin. Report sample counts alongside per-bin Dice and IoU and inspect individual errors before drawing conclusions about small lesions.

For EXP-000, sample across coverage and aspect ratios from training. Check alignment after resizing and mapping predictions back to the original resolution. Inspect hair, low contrast and border contact visually. The notebook uses reduced previews. Compute evaluation metrics at the original resolution.

## Leakage screen

The scanner hashes the bytes of each JPEG with SHA-256. It also decodes quarter-resolution grayscale previews, resizes them to 32 × 32, and thresholds the lowest 8 × 8 DCT coefficients excluding DC at their median. It compares all pairs with a Hamming distance cutoff of 6 out of 63 bits. The cutoff is a screening heuristic. Cropping or rotation can hide matches and unrelated images can have similar hashes.

Only image files enter this screen. Test labels are excluded. The extracted folders contain no patient or lesion mapping, so patient independence remains unknown. Retain all samples and document any confirmed overlap before training. Review development pairs in section 8 and keep test cases out of model selection.

## Results from 3,694 images

No byte-identical pairs were found. The screen flagged 365 candidate pairs, including 145 across splits. Pair counts can include the same image multiple times.

| Splits | Pairs |
| --- | ---: |
| Train / train | 178 |
| Validation / validation | 0 |
| Test / test | 42 |
| Train / validation | 12 |
| Train / test | 124 |
| Validation / test | 9 |

Visual review of all 12 train/validation candidates found six strong matches with equal perceptual hashes and similar lesion outlines and surrounding features. The other six show visible differences. These are preliminary observations, without proof of shared patient identity. Test candidates were counted only.

| Validation ID | Training ID |
| --- | --- |
| ISIC_0021152 | ISIC_0010013 |
| ISIC_0021762 | ISIC_0010077 |
| ISIC_0021816 | ISIC_0011349 |
| ISIC_0022657 | ISIC_0000418 |
| ISIC_0023628 | ISIC_0009896 |
| ISIC_0023936 | ISIC_0011082 |

Retain the full official validation set for reporting. Use the 94 validation images outside the six strong matches for selection. Report both scores and the exclusion rule. Neither the secondary subset nor the test set has been demonstrated to be free of overlap. No files or split assignments were changed.

## Selection protocol fixed before model runs

Use the 94-image subset for hyperparameter selection, early stopping and automatic mask selection rules. Always report scores on both the 94 and the official 100 with the same frozen settings. The full validation score includes the selection subset and is not independent. The six flagged IDs match the zero-distance train/validation pairs reviewed above. The script writes membership to artifacts/exp-000/validation_groups.json. Preserve all training files. If membership changes, repeat the review before tuning.

Keep the official test evaluation until all choices are frozen. Report the complete test set and a separate sensitivity result excluding test IDs with zero-distance perceptual matches to train or validation. Fix this filter before scoring, record the remaining count, and never tune against either result. This filter is provisional and cannot establish subject independence.
