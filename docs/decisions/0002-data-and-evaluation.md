# ADR 0002: Data integrity and evaluation
Status: Accepted in project plan

Use official ISIC 2018 Task 1 splits (expected 2594/100/1000). Preserve raw archives, verify hashes, pairing, decoding, dimensions and binary masks; create manifest and EDA. Check duplicates and overlap where metadata permits. Ground truth is a reference mask. Test masks are reserved for final scoring, never tuning or prompt generation. Report Dice, IoU, pixel precision/recall, latency and memory with reproducible settings. No results are claimed yet.
