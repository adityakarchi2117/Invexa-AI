# Invexa-AI Fraud-Engine Evaluation Report

> **Data caveat:** All metrics below were measured on a **SYNTHETIC** labelled dataset (264 invoices: 160 clean, 104 fraud; `eval/data/synthetic_invoices.json`, `seed=42`). Synthetic performance does **not** guarantee equivalent precision or recall on real production invoices.

## Setup & Real Pipeline Path

- **Scorer:** `backend.fraud_detection.fraud_scorer.FraudScorer` (unmodified).
- **Weights:** `{'duplicate': 0.2, 'gst': 0.2, 'amount': 0.25, 'vendor': 0.17, 'autoencoder': 0.18}` (sum = `1.00`).
- **Duplicate detector:** `sentence_transformers:all-MiniLM-L6-v2` compared strictly against earlier invoices (`id < current_id`).
- **Vendor anomaly detector:** `IsolationForest(contamination=0.1)` fitted on the 160 clean synthetic baseline invoices.
- **Autoencoder:** `clean_baseline_trained` fitted on the 160 clean synthetic baseline invoices (MSE 95th-pct threshold = `0.017528`).
- **Risk cutoffs:** `MEDIUM >= 0.40`, `HIGH >= 0.70`.

## 1. Overall Binary Performance

| Operating Point | Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default `MEDIUM` | `0.40` | 65 | 4 | 39 | 156 | 0.9420 | 0.6250 | 0.7514 | 0.0250 |
| Default `HIGH` | `0.70` | 4 | 0 | 100 | 160 | 1.0000 | 0.0385 | 0.0741 | 0.0000 |
| Best-F1 sweep cutoff | `0.35` | 71 | 12 | 33 | 148 | 0.8554 | 0.6827 | 0.7594 | 0.0750 |

### Side-by-side: Shipped Checkpoint `models/autoencoder_anomaly.pt`

For honesty, here is the same run using the pre-trained `models/autoencoder_anomaly.pt` checkpoint (MSE threshold = `0.060219`):

| Operating Point | Precision | Recall | F1 |
| --- | :---: | :---: | :---: |
| Default `MEDIUM` (`0.40`) | 1.0000 | 0.5000 | 0.6667 |
| Default `HIGH` (`0.70`) | 1.0000 | 0.0385 | 0.0741 |
| Best-F1 sweep (`0.35`) | 1.0000 | 0.6154 | 0.7619 |
| Pretrained AE standalone (vs any fraud) | 1.0000 | 0.4135 | 0.5850 |

## 2. Per-Fraud-Type Metrics

Signal-level P/R/F1 measures whether the corresponding detector flag fires for that fraud type. System recall shows how many invoices of that type actually cross the combined `FraudScorer` cutoff.

| Fraud Type | Support | Matching Signal | Signal P | Signal R | Signal F1 | System R @ `0.40` | System R @ `0.70` | System R @ `0.35` |
| --- | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | 32 | `duplicate` | 0.1328 | 1.0000 | 0.2344 | 0.3750 | 0.0938 | 0.4062 |
| `invalid_gst` | 38 | `gst` | 1.0000 | 1.0000 | 1.0000 | 0.9211 | 0.1053 | 0.9737 |
| `amount_mismatch` | 38 | `amount` | 1.0000 | 0.9211 | 0.9589 | 0.7895 | 0.1053 | 0.8684 |
| `vendor_anomaly` | 32 | `vendor` | 0.3582 | 0.7500 | 0.4848 | 0.6562 | 0.0938 | 0.6875 |

Autoencoder standalone (vs any `is_fraud=True`): TP=55, FP=8, FN=49, TN=152, P=0.8730, R=0.5288, F1=0.6587, FPR=0.0500.

## 3. Threshold Sweep (Overall Fraud Score)

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 104 | 160 | 0 | 0 | 0.3939 | 1.0000 | 0.5652 | 1.0000 |
| `0.10` | 104 | 154 | 0 | 6 | 0.4031 | 1.0000 | 0.5746 | 0.9625 |
| `0.15` | 104 | 152 | 0 | 8 | 0.4062 | 1.0000 | 0.5778 | 0.9500 |
| `0.20` | 104 | 150 | 0 | 10 | 0.4094 | 1.0000 | 0.5810 | 0.9375 |
| `0.25` | 104 | 149 | 0 | 11 | 0.4111 | 1.0000 | 0.5826 | 0.9313 |
| `0.30` | 80 | 67 | 24 | 93 | 0.5442 | 0.7692 | 0.6375 | 0.4188 |
| `0.35` **← best F1** | 71 | 12 | 33 | 148 | 0.8554 | 0.6827 | 0.7594 | 0.0750 |
| `0.40` **← default MEDIUM** | 65 | 4 | 39 | 156 | 0.9420 | 0.6250 | 0.7514 | 0.0250 |
| `0.45` | 51 | 1 | 53 | 159 | 0.9808 | 0.4904 | 0.6538 | 0.0063 |
| `0.50` | 33 | 0 | 71 | 160 | 1.0000 | 0.3173 | 0.4818 | 0.0000 |
| `0.55` | 24 | 0 | 80 | 160 | 1.0000 | 0.2308 | 0.3750 | 0.0000 |
| `0.60` | 16 | 0 | 88 | 160 | 1.0000 | 0.1538 | 0.2667 | 0.0000 |
| `0.65` | 13 | 0 | 91 | 160 | 1.0000 | 0.1250 | 0.2222 | 0.0000 |
| `0.70` **← default HIGH** | 4 | 0 | 100 | 160 | 1.0000 | 0.0385 | 0.0741 | 0.0000 |
| `0.75` | 2 | 0 | 102 | 160 | 1.0000 | 0.0192 | 0.0377 | 0.0000 |
| `0.80` | 2 | 0 | 102 | 160 | 1.0000 | 0.0192 | 0.0377 | 0.0000 |
| `0.85` | 0 | 0 | 104 | 160 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 4. Signal Ablation (Disable One Signal at a Time)

Each row zeroes out one signal's weighted contribution (weights unchanged) to measure how much that signal earns its weight at both the default `MEDIUM` (`0.40`) cutoff and the best-F1 sweep cutoff (`0.35`).

### At default `MEDIUM` (`0.40`) — baseline F1 = 0.7514, Recall = 0.6250

| Disabled Signal | Weight | Precision | Recall | F1 | Δ Recall | Δ F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | `0.20` | 1.0000 | 0.1538 | 0.2667 | -0.4712 | -0.4847 |
| `gst` | `0.20` | 0.9130 | 0.4038 | 0.5600 | -0.2212 | -0.1914 |
| `amount` | `0.25` | 0.9420 | 0.6250 | 0.7514 | +0.0000 | +0.0000 |
| `vendor` | `0.17` | 1.0000 | 0.3462 | 0.5143 | -0.2788 | -0.2371 |
| `autoencoder` | `0.18` | 1.0000 | 0.4038 | 0.5753 | -0.2212 | -0.1761 |

### At best-F1 cutoff (`0.35`) — baseline F1 = 0.7594, Recall = 0.6827

| Disabled Signal | Weight | Precision | Recall | F1 | Δ Recall | Δ F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | `0.20` | 1.0000 | 0.2404 | 0.3876 | -0.4423 | -0.3718 |
| `gst` | `0.20` | 0.8095 | 0.4904 | 0.6108 | -0.1923 | -0.1486 |
| `amount` | `0.25` | 0.8500 | 0.6538 | 0.7391 | -0.0289 | -0.0203 |
| `vendor` | `0.17` | 0.9833 | 0.5673 | 0.7195 | -0.1154 | -0.0399 |
| `autoencoder` | `0.18` | 1.0000 | 0.5000 | 0.6667 | -0.1827 | -0.0927 |

## 5. Subtype Breakdown (Where Signals Catch or Miss)

| Subtype | Count | Avg Score | Any Flag Fired | Caught @ `0.40` | Caught @ `0.35` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `amount_cgst_sgst_skew` | 3 | 0.406 | 3/3 | 1/3 | 3/3 |
| `amount_excessive_tax_rate` | 3 | 0.532 | 3/3 | 3/3 | 3/3 |
| `amount_inflated_total` | 4 | 0.573 | 4/4 | 4/4 | 4/4 |
| `amount_line_items_mismatch` | 3 | 0.281 | 3/3 | 0/3 | 0/3 |
| `amount_negative_amount` | 3 | 0.631 | 3/3 | 3/3 | 3/3 |
| `amount_tax_mismatch` | 4 | 0.595 | 4/4 | 4/4 | 4/4 |
| `clean` | 160 | 0.293 | 152/160 | 4/160 | 12/160 |
| `combo_all_four` | 6 | 0.718 | 6/6 | 6/6 | 6/6 |
| `combo_amount_vendor` | 6 | 0.468 | 6/6 | 3/6 | 4/6 |
| `combo_dup_gst` | 6 | 0.467 | 6/6 | 6/6 | 6/6 |
| `combo_gst_amount` | 6 | 0.703 | 6/6 | 6/6 | 6/6 |
| `exact_duplicate` | 10 | 0.309 | 10/10 | 0/10 | 1/10 |
| `gst_bad_checksum` | 4 | 0.387 | 4/4 | 2/4 | 3/4 |
| `gst_bad_pos14` | 4 | 0.423 | 4/4 | 3/4 | 4/4 |
| `gst_invalid_state` | 4 | 0.454 | 4/4 | 4/4 | 4/4 |
| `gst_malformed` | 4 | 0.441 | 4/4 | 4/4 | 4/4 |
| `gst_wrong_length` | 4 | 0.458 | 4/4 | 4/4 | 4/4 |
| `known_vendor_amount_spike` | 10 | 0.460 | 10/10 | 10/10 | 10/10 |
| `near_duplicate` | 10 | 0.293 | 10/10 | 0/10 | 0/10 |
| `unseen_high_value_vendor` | 10 | 0.313 | 10/10 | 2/10 | 2/10 |

## 6. Worst False Positives (Highest-Scoring Clean Invoices)

| ID | Invoice | Vendor | Score | Risk | dup | gst | amt | ven | ae | Reason |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 119 | `INV-2024-1119` | UrbanCourier Logistics Ltd | 0.463 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.49 | 1.00 | flags=DUPLICATE,AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=1.000); Matched invoice #35 with similarity 0.995 |
| 16 | `INV-2024-1016` | SpiceRoute Corporate Catering | 0.427 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.47 | 0.82 | flags=DUPLICATE,AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.820); Matched invoice #4 with similarity 0.989 |
| 39 | `INV-2024-1039` | Velocity Business Travels | 0.416 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.50 | 0.72 | flags=DUPLICATE,SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; vendor IsolationForest FP (score=0.501); autoencoder MSE > 95th pct (score=0.724); Matched invoice #3 with similarity 0.994 |
| 110 | `INV-2024-1110` | Bharat Office Mart LLP | 0.403 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.48 | 0.67 | flags=DUPLICATE,AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.674); Matched invoice #38 with similarity 0.996 |
| 143 | `INV-2024-1143` | UrbanCourier Logistics Ltd | 0.396 | LOW | 1.00 | 0.00 | 0.00 | 0.49 | 0.63 | flags=DUPLICATE,AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.630); Matched invoice #23 with similarity 0.997 |
| 134 | `INV-2024-1134` | Bharat Office Mart LLP | 0.379 | LOW | 1.00 | 0.00 | 0.00 | 0.48 | 0.54 | flags=DUPLICATE,AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.540); Matched invoice #122 with similarity 0.997 |
| 135 | `INV-2024-1135` | Velocity Business Travels | 0.371 | LOW | 1.00 | 0.00 | 0.00 | 0.50 | 0.48 | flags=DUPLICATE,SUSPICIOUS_VENDOR; vendor IsolationForest FP (score=0.501); Matched invoice #111 with similarity 0.996 |
| 136 | `INV-2024-1136` | SpiceRoute Corporate Catering | 0.365 | LOW | 1.00 | 0.00 | 0.00 | 0.47 | 0.48 | flags=DUPLICATE; Matched invoice #124 with similarity 0.997 |
| 158 | `INV-2025-1158` | Bharat Office Mart LLP | 0.361 | LOW | 1.00 | 0.00 | 0.00 | 0.48 | 0.44 | flags=DUPLICATE; Matched invoice #38 with similarity 0.996 |
| 86 | `INV-2024-1086` | Bharat Office Mart LLP | 0.358 | LOW | 1.00 | 0.00 | 0.00 | 0.48 | 0.42 | flags=DUPLICATE; Matched invoice #74 with similarity 0.990 |

## 7. Worst False Negatives (Lowest-Scoring Fraud Invoices)

| ID | Invoice | Subtype | True Types | Score | Risk | dup | gst | amt | ven | ae | Reason |
| :---: | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 221 | `INV-2025-1201` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 222 | `INV-2025-1202` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 223 | `INV-2025-1203` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 224 | `INV-2025-1204` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 225 | `INV-2025-1205` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 226 | `INV-2025-1206` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 227 | `INV-2025-1207` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 228 | `INV-2025-1208` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.273 | LOW | 0.00 | 0.00 | 0.00 | 0.55 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY; weighted score 0.273 < MEDIUM threshold 0.4 |
| 167 | `INV-2024-1009` | `exact_duplicate` | `duplicate` | 0.275 | LOW | 1.00 | 0.00 | 0.00 | 0.43 | 0.02 | flags=DUPLICATE; weighted score 0.275 < MEDIUM threshold 0.4 |
| 173 | `INV-2024-1068R` | `near_duplicate` | `duplicate` | 0.279 | LOW | 1.00 | 0.00 | 0.00 | 0.43 | 0.03 | flags=DUPLICATE; weighted score 0.279 < MEDIUM threshold 0.4 |

## Key Honest Takeaways

- **Threshold calibration vs weights:** Because `FraudScorer` uses a weighted average with individual weights between `0.17` and `0.25`, a single maxed-out fraud signal (`1.0`) caps the total score at `0.17`–`0.25` — always below `MEDIUM` (`0.40`). Only combined multi-signal fraud crosses `0.40` (and almost nothing reaches `0.70`).
- **Blind spot in `AmountChecker`:** `line_items_mismatch` cases are not detected because `AmountChecker.check()` only inspects `subtotal`, `tax_amount`, `cgst`, `sgst`, `igst`, and `total_amount` (it never sums `line_items`).
- **Duplicate detector bug (latent offline issue):** When `SentenceTransformer` fails to load, `DuplicateDetector.check_duplicate()` returns early before reaching `_jaccard_similarity`. In this run, `sentence_transformers:all-MiniLM-L6-v2` was available locally so embedding similarity did run.
