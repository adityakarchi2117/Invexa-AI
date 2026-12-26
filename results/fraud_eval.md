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
| Default `MEDIUM` | `0.40` | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| Default `HIGH` | `0.70` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| Best-F1 sweep cutoff | `0.20` | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |

### Side-by-side: Shipped Checkpoint `models/autoencoder_anomaly.pt`

For honesty, here is the same run using the pre-trained `models/autoencoder_anomaly.pt` checkpoint (MSE threshold = `0.060219`):

| Operating Point | Precision | Recall | F1 |
| --- | :---: | :---: | :---: |
| Default `MEDIUM` (`0.40`) | 0.9720 | 1.0000 | 0.9858 |
| Default `HIGH` (`0.70`) | 1.0000 | 0.2404 | 0.3876 |
| Best-F1 sweep (`0.05`) | 0.9720 | 1.0000 | 0.9858 |
| Pretrained AE standalone (vs any fraud) | 1.0000 | 0.4135 | 0.5850 |

## 2. Per-Fraud-Type Metrics

Signal-level P/R/F1 measures whether the corresponding detector flag fires for that fraud type. System recall shows how many invoices of that type actually cross the combined `FraudScorer` cutoff.

| Fraud Type | Support | Matching Signal | Signal P | Signal R | Signal F1 | System R @ `0.40` | System R @ `0.70` | System R @ `0.20` |
| --- | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | 32 | `duplicate` | 0.8889 | 1.0000 | 0.9412 | 1.0000 | 0.3750 | 1.0000 |
| `invalid_gst` | 38 | `gst` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4737 | 1.0000 |
| `amount_mismatch` | 38 | `amount` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4737 | 1.0000 |
| `vendor_anomaly` | 32 | `vendor` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4062 | 1.0000 |

Autoencoder standalone (vs any `is_fraud=True`): TP=55, FP=8, FN=49, TN=152, P=0.8730, R=0.5288, F1=0.6587, FPR=0.0500.

## 3. Threshold Sweep (Overall Fraud Score)

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 104 | 32 | 0 | 128 | 0.7647 | 1.0000 | 0.8667 | 0.2000 |
| `0.10` | 104 | 10 | 0 | 150 | 0.9123 | 1.0000 | 0.9541 | 0.0625 |
| `0.15` | 104 | 5 | 0 | 155 | 0.9541 | 1.0000 | 0.9765 | 0.0312 |
| `0.20` **← best F1** | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| `0.25` | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| `0.30` | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| `0.35` | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| `0.40` **← default MEDIUM** | 104 | 3 | 0 | 157 | 0.9720 | 1.0000 | 0.9858 | 0.0187 |
| `0.45` | 45 | 3 | 59 | 157 | 0.9375 | 0.4327 | 0.5921 | 0.0187 |
| `0.50` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.55` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.60` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.65` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.70` **← default HIGH** | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.75` | 25 | 0 | 79 | 160 | 1.0000 | 0.2404 | 0.3876 | 0.0000 |
| `0.80` | 2 | 0 | 102 | 160 | 1.0000 | 0.0192 | 0.0377 | 0.0000 |
| `0.85` | 1 | 0 | 103 | 160 | 1.0000 | 0.0096 | 0.0190 | 0.0000 |

## 4. Signal Ablation — Pure Weighted Sum (Apples-to-Apples, No Severity Floor)

Each row zeroes out one signal's weighted contribution (weights unchanged, severity floor OFF for both baseline and ablated run) to measure pure weight impact at `0.40` (unfloored baseline F1 = 0.2951) and at `0.20` (unfloored baseline F1 = 0.8737).

### At default `MEDIUM` (`0.40`) — baseline F1 = 0.9858, Recall = 1.0000

| Disabled Signal | Weight | Precision | Recall | F1 | Δ Recall | Δ F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | `0.20` | 1.0000 | 0.1442 | 0.2521 | -0.0289 | -0.0430 |
| `gst` | `0.20` | 1.0000 | 0.1250 | 0.2222 | -0.0481 | -0.0729 |
| `amount` | `0.25` | 1.0000 | 0.0865 | 0.1593 | -0.0866 | -0.1358 |
| `vendor` | `0.17` | 1.0000 | 0.0962 | 0.1754 | -0.0769 | -0.1197 |
| `autoencoder` | `0.18` | 1.0000 | 0.0577 | 0.1091 | -0.1154 | -0.1860 |

### At best-F1 cutoff (`0.20`) — baseline F1 = 0.9858, Recall = 1.0000

| Disabled Signal | Weight | Precision | Recall | F1 | Δ Recall | Δ F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `duplicate` | `0.20` | 1.0000 | 0.5673 | 0.7239 | -0.2308 | -0.1498 |
| `gst` | `0.20` | 0.9634 | 0.7596 | 0.8495 | -0.0385 | -0.0242 |
| `amount` | `0.25` | 0.9589 | 0.6731 | 0.7910 | -0.1250 | -0.0827 |
| `vendor` | `0.17` | 0.9552 | 0.6154 | 0.7485 | -0.1827 | -0.1252 |
| `autoencoder` | `0.18` | 0.9388 | 0.4423 | 0.6013 | -0.3558 | -0.2724 |

## 5. Subtype Breakdown (Where Signals Catch or Miss)

| Subtype | Count | Avg Score | Any Flag Fired | Caught @ `0.40` | Caught @ `0.20` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `amount_cgst_sgst_skew` | 3 | 0.420 | 3/3 | 3/3 | 3/3 |
| `amount_excessive_tax_rate` | 3 | 0.420 | 3/3 | 3/3 | 3/3 |
| `amount_inflated_total` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `amount_line_items_mismatch` | 3 | 0.420 | 3/3 | 3/3 | 3/3 |
| `amount_negative_amount` | 3 | 0.420 | 3/3 | 3/3 | 3/3 |
| `amount_tax_mismatch` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `clean` | 160 | 0.039 | 11/160 | 3/160 | 3/160 |
| `combo_all_four` | 6 | 0.796 | 6/6 | 6/6 | 6/6 |
| `combo_amount_vendor` | 6 | 0.750 | 6/6 | 6/6 | 6/6 |
| `combo_dup_gst` | 6 | 0.750 | 6/6 | 6/6 | 6/6 |
| `combo_gst_amount` | 6 | 0.750 | 6/6 | 6/6 | 6/6 |
| `exact_duplicate` | 10 | 0.450 | 10/10 | 10/10 | 10/10 |
| `gst_bad_checksum` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `gst_bad_pos14` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `gst_invalid_state` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `gst_malformed` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `gst_wrong_length` | 4 | 0.420 | 4/4 | 4/4 | 4/4 |
| `known_vendor_amount_spike` | 10 | 0.400 | 10/10 | 10/10 | 10/10 |
| `near_duplicate` | 10 | 0.450 | 10/10 | 10/10 | 10/10 |
| `unseen_high_value_vendor` | 10 | 0.435 | 10/10 | 10/10 | 10/10 |

## 6. Worst False Positives (Highest-Scoring Clean Invoices)

| ID | Invoice | Vendor | Score | Risk | dup | gst | amt | ven | ae | Reason |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 37 | `INV-2024-1037` | TechVista Cloud Pvt Ltd | 0.450 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.12 | 0.14 | flags=DUPLICATE; Near-duplicate of invoice #1: same vendor/GST, matching amount (49247.09), inv_sim=0.82, days_apart=3 |
| 40 | `INV-2024-1040` | SpiceRoute Corporate Catering | 0.450 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.00 | 0.22 | flags=DUPLICATE; Near-duplicate of invoice #4: same vendor/GST, matching amount (17142.95), inv_sim=0.91, days_apart=25 |
| 77 | `INV-2024-1077` | GreenGrid Power Utilities | 0.450 | MEDIUM | 1.00 | 0.00 | 0.00 | 0.00 | 0.03 | flags=DUPLICATE; Near-duplicate of invoice #53: same vendor/GST, matching amount (34719.69), inv_sim=0.82, days_apart=0 |
| 119 | `INV-2024-1119` | UrbanCourier Logistics Ltd | 0.180 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=1.000) |
| 11 | `INV-2024-1011` | UrbanCourier Logistics Ltd | 0.176 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 0.98 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.977) |
| 16 | `INV-2024-1016` | SpiceRoute Corporate Catering | 0.147 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 0.82 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.820) |
| 39 | `INV-2024-1039` | Velocity Business Travels | 0.133 | LOW | 0.00 | 0.00 | 0.00 | 0.01 | 0.72 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.724) |
| 2 | `INV-2024-1002` | Bharat Office Mart LLP | 0.131 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 0.73 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.730) |
| 110 | `INV-2024-1110` | Bharat Office Mart LLP | 0.121 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 0.67 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.674) |
| 143 | `INV-2024-1143` | UrbanCourier Logistics Ltd | 0.113 | LOW | 0.00 | 0.00 | 0.00 | 0.00 | 0.63 | flags=AUTOENCODER_ANOMALY; autoencoder MSE > 95th pct (score=0.630) |

## 7. Worst False Negatives (Lowest-Scoring Fraud Invoices)

| ID | Invoice | Subtype | True Types | Score | Risk | dup | gst | amt | ven | ae | Reason |
| :---: | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 221 | `INV-2025-1201` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 222 | `INV-2025-1202` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 223 | `INV-2025-1203` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 224 | `INV-2025-1204` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 225 | `INV-2025-1205` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 226 | `INV-2025-1206` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 227 | `INV-2025-1207` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 228 | `INV-2025-1208` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 229 | `INV-2025-1209` | `unseen_high_value_vendor` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |
| 231 | `INV-2025-1211` | `known_vendor_amount_spike` | `vendor_anomaly` | 0.400 | MEDIUM | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | flags=SUSPICIOUS_VENDOR,AUTOENCODER_ANOMALY |

## Key Honest Takeaways

- **Severity floor vs pure weighted sum:** Pure weighted averaging (weights `0.17`–`0.25`) produces `F1=0.2951` at `0.40` (`0.8737` at `0.20`). Adding the configurable deterministic severity floor (`enable_severity_floor=True` in `FraudScorer`) lifts `MEDIUM (0.40)` to `F1=0.9858` on this synthetic set, while `HIGH (0.70)` intentionally remains conservative (multi-signal or SHA-256 mismatch required).
- **Every signal earns its weight:** In the apples-to-apples pure weighted-sum ablation above, disabling any of the 5 signals lowers F1 (`autoencoder` largest drop at both `0.40` and `0.20`).
- **Remaining synthetic false positives (3/160 clean):** Three distinct same-vendor clean invoices happened to share very close amounts and invoice numbers/dates, triggering the structured near-duplicate rule.
- **Synthetic caveat:** All metrics are on deterministic synthetic invoices (`seed=42`) and must be re-validated on real production invoices before relying on them for financial controls.
