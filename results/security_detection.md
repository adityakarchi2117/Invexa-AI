# Invexa-AI Security Threat Detection Benchmark

> **Data caveat:** Measured on **SYNTHETIC** telemetry (23 benign + 12 attack actors, 333 events; ML fitted strictly on 20 clean baseline actors).

| Mode | Precision | Recall | F1 | FPR | Alerts | Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_only` | 0.8571 | 1.0000 | 0.9231 | 0.0870 | 21 | 2.59 |
| `ml_only` | 0.6667 | 0.1667 | 0.2667 | 0.0435 | 3 | 17.41 |
| `hybrid` | 0.8000 | 1.0000 | 0.8889 | 0.1304 | 24 | 20.91 |
| `hybrid_correlated` | 0.8000 | 1.0000 | 0.8889 | 0.1304 | 15 | 21.70 |

- **Alert correlation reduction (`hybrid` → `hybrid_correlated`):** `37.5%`
- **SQLite WAL ingest throughput:** `907.9` events/sec
