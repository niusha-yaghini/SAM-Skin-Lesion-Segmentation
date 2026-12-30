# VisionLab project phases

A phase is a step in the project workflow. An experiment tests one model configuration. The first three phases provide data and evaluation rules shared by every experiment. Use the phase links for the workflow and the experiment links for architecture diagrams.

| Project phase | Scope | Experiment | Status |
| --- | --- | --- | --- |
| [Phase 01](#phase-01-project-setup) | Project setup | — | Complete |
| [Phase 02](#phase-02-dataset-validation) | Dataset validation | — | Complete |
| [Phase 03](#phase-03-exploratory-data-analysis) | Exploratory data analysis | — | Complete |
| [Phase 04](#phase-04-sam-sanity-check) | SAM sanity check | [EXP-000](EXP-000/README.md) | Complete |
| [Phase 05](#phase-05-automatic-baseline) | Automatic baseline | [EXP-001](EXP-001/README.md) | Next |
| [Phase 06](#phase-06-decoder-training) | Decoder training | [EXP-002](EXP-002/README.md) | Planned |
| [Phase 07](#phase-07-advanced-fine-tuning) | Advanced fine-tuning | [EXP-003](EXP-003/README.md) / [EXP-004](EXP-004/README.md) | Conditional |

## Training strategies

Each model takes an image at inference. The difference is which parameters receive gradients during training. EXP-004 starts without LoRA so its comparison with EXP-002 isolates the effect of learned tokens.

| Property | EXP-002 | EXP-003 | EXP-004 |
| --- | :---: | :---: | :---: |
| Train mask decoder | Yes | Yes | Yes |
| Train LoRA adapters | No | Yes | No |
| Train prompt tokens | No | No | Yes |
| Manual point or box required | No | No | No |
| Reuse cached image embeddings with fixed preprocessing | Yes | No | Yes |

Caching requires identical encoder weights and input pixels. Changing augmentation invalidates a cached embedding. In EXP-003, adapter updates change the image features at every training step.

[Project overview](../README.md) · [Script reference](../scripts/README.md) · [Notebook](../VisionLab.ipynb)

## Phase 01 Project setup

Set up a reproducible Python 3.12 environment for binary lesion segmentation with SAM 1 ViT-B. Keep the six ISIC 2018 Task 1 ZIP archives and extracted files outside Git. Store local checkpoints and generated reports under the ignored `artifacts/` directory.

Use the repository root as the working directory. Select the same virtual environment for the terminal and notebook. See [environment setup](../README.md#setup-and-data) and [script prerequisites](../scripts/README.md#before-you-start).

**Completion check.** The environment imports NumPy and OpenCV, tests run, and the six archives are accessible. No patient data, model weights or environment files belong in commits.

## Phase 02 Dataset validation

First run [audit_archives.py](../scripts/audit_archives.py) on the original ZIPs. Check CRCs, archive hashes, expected file counts and image–mask ID pairs. Extract the archives separately. Run [validate_dataset.py](../scripts/validate_dataset.py) to decode each pair and check format, dimensions, binary mask values, empty masks and overlapping IDs.

| Split | Expected pairs | Validated pairs | Failures |
| --- | ---: | ---: | ---: |
| Train | 2,594 | 2,594 | 0 |
| Validation | 100 | 100 | 0 |
| Test | 1,000 | 1,000 | 0 |

**Completion check.** All 3,694 pairs passed and no IDs overlapped across splits. The locally generated `artifacts/data/manifest.csv` records relative paths, dimensions, coverage, status and errors. The adjacent `validation_report.json` stores the dataset root. Rerun validation after moving the dataset. Unique IDs alone cannot rule out visually duplicated images.

## Phase 03 Exploratory data analysis

Run [analyze_dataset.py](../scripts/analyze_dataset.py) for descriptive statistics and [check_duplicates.py](../scripts/check_duplicates.py) for the image-only overlap screen. See notebook sections 3–9 for examples, boundaries, coverage plots and pair review. The analysis below defines the evaluation protocol for all later phases.

The validator builds the local manifest from extracted filenames, decoded image dimensions and binary reference masks. It expresses foreground area as a fraction of the original image. Keep the official split assignments. Only train and validation enter the descriptive statistics, image galleries and resizing decisions.

### Development data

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

### Leakage screen

The scanner hashes the bytes of each JPEG with SHA-256. It also decodes quarter-resolution grayscale previews, resizes them to 32 × 32, and thresholds the lowest 8 × 8 DCT coefficients excluding DC at their median. It compares all pairs with a Hamming distance cutoff of 6 out of 63 bits. The cutoff is a screening heuristic. Cropping or rotation can hide matches and unrelated images can have similar hashes.

Only image files enter this screen. Test labels are excluded. The extracted folders contain no patient or lesion mapping, so patient independence remains unknown. Retain all samples and document any confirmed overlap before training. Review development pairs in sections 8 and 9 and keep test cases out of model selection.

### Results from 3,694 images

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

### Selection protocol fixed before model runs

Use the 94-image subset for hyperparameter selection, early stopping and automatic mask selection rules. Always report scores on both the 94 and the official 100 with the same frozen settings. The full validation score includes the selection subset and is not independent. The six flagged IDs match the zero-distance train/validation pairs reviewed above. The script writes membership to artifacts/exp-000/validation_groups.json. Preserve all training files. If membership changes, repeat the review before tuning.

Keep the official test evaluation until all choices are frozen. Report the complete test set and a separate sensitivity result excluding test IDs with zero-distance perceptual matches to train or validation. Fix this filter before scoring, record the remaining count, and never tune against either result. This filter is provisional and cannot establish subject independence.

**Completion check.** The distributions, duplicate candidates, reviewed pairs and selection rule are recorded. The next phase builds the two validation lists from these reports.

## Phase 04 SAM sanity check

[EXP-000 architecture and results](EXP-000/README.md) · [Inference script](../scripts/sam_sanity.py)

Verify coordinate transformations and mask alignment on 12 training images, four from each coverage bin. Derive a tight box from each reference mask and give SAM the RGB image and box. Run inference with fixed weights and compare the resulting mask to the reference at original resolution.

| Observed CPU run | Mean per image |
| --- | ---: |
| Dice | 0.8264 |
| IoU | 0.7149 |
| Inference time | 3.51 s |

**Completion check.** All 12 predictions were saved and scored. Notebook sections 10–12 display the groups, input boxes and predicted masks. The reference-derived box reveals lesion location, so these numbers measure prompted performance only.

## Phase 05 Automatic baseline

[EXP-001 architecture](EXP-001/README.md) · Next experiment

Measure how well pretrained SAM segments lesions from an image alone. Use the automatic mask generator to sample points internally. Rank candidates using image and model information only. Decide how to handle zero candidates before scoring and retain those cases in the report.

**Planned deliverables.** Save the selected masks, candidate counts, fallback frequency, settings, runtime and example failures. Select rules on the 94-image subset and evaluate both validation cohorts with identical settings. Keep reference masks outside the prediction path.

**Completion check.** A repeatable image-only baseline reports Dice, IoU, pixel precision and recall at original resolution. This is the comparison for decoder training.

## Phase 06 Decoder training

[EXP-002 architecture](EXP-002/README.md) · Planned

Freeze the image and prompt encoders. With no spatial prompts, optimize the mask decoder against training references. Compare BCE and Dice loss configurations. Record seeds, preprocessing, threshold, checkpoint, hardware, runtime and peak memory. Verify CUDA and available memory before scaling up.

| Training size | Decision |
| --- | --- |
| 5 images | Verify gradients, loss and checkpoint loading. |
| 10 images | Check that the decoder can overfit a tiny subset. |
| 100 and 500 images | Measure validation gains and memory use. |
| Up to 2,594 images | Scale only when the smaller runs are stable. |

**Completion check.** Compare against EXP-001 using the same cohorts and metrics. Report errors by lesion size and inspect failures. Use the remaining error patterns to decide whether Phase 07 is justified.

## Phase 07 Advanced fine-tuning

These are conditional alternatives. Compare each to EXP-002 with matched data, preprocessing and evaluation settings. Neither requires a manual prompt at inference.

### EXP-003 LoRA in image attention

[Architecture and training proposal](EXP-003/README.md). If decoder training leaves substantial feature-related errors, add low-rank adapters to selected attention projections. Update the adapters and decoder while keeping the original encoder weights frozen. Record rank, selected layers, trainable parameter count and memory. Recompute embeddings as the adapters change.

### EXP-004 Learned prompt tokens

[Architecture and training proposal](EXP-004/README.md). Test whether shared trainable tokens improve lesion selection. Freeze both encoders and train the tokens with the decoder. Save the tokens with the checkpoint and compare with the no-token decoder run before considering a combined model.

**Decision and final evaluation.** Document quality gains, latency and resource costs, or explain why an optional experiment was skipped. Freeze the chosen pipeline and the sensitivity filter before scoring the held-out test set. Report the official test result alongside the sensitivity analysis defined in [Phase 03](#phase-03-exploratory-data-analysis).
