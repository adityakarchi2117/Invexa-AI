# Invexa-AI Semantic Query Cache Evaluation Report

> **Data caveat:** Measured with real `EmbeddingEngine` (`all-MiniLM-L6-v2`, `sentence_transformers`) over the **SYNTHETIC** invoice corpus (264 invoices): 15 cached seed queries and 45 probes (15 exact repeats, 15 paraphrases, 15 unrelated queries).

## Threshold Sweep (0.85 – 0.97)

| Threshold | Exact Hit | Paraphrase Hit | Overall Hit Rate | False Hits | False-Hit Rate | Unrelated FP | Uncached (ms) | Cached (ms) | Latency Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.85` | 100.00% | 73.33% | 57.78% | 0/45 | 0.00% | 0.00% | 9.05 | 12.12 | -3.07 ms (-34.0%) |
| `0.87` | 100.00% | 60.00% | 53.33% | 0/45 | 0.00% | 0.00% | 9.05 | 11.21 | -2.16 ms (-23.9%) |
| `0.89` | 100.00% | 40.00% | 46.67% | 0/45 | 0.00% | 0.00% | 9.05 | 11.44 | -2.39 ms (-26.5%) |
| `0.91` | 100.00% | 40.00% | 46.67% | 0/45 | 0.00% | 0.00% | 9.05 | 11.72 | -2.68 ms (-29.6%) |
| `0.93` | 100.00% | 33.33% | 44.44% | 0/45 | 0.00% | 0.00% | 9.05 | 12.28 | -3.23 ms (-35.7%) |
| `0.95` | 100.00% | 26.67% | 42.22% | 0/45 | 0.00% | 0.00% | 9.05 | 12.04 | -3.00 ms (-33.1%) |
| `0.97` | 100.00% | 13.33% | 37.78% | 0/45 | 0.00% | 0.00% | 9.05 | 12.11 | -3.07 ms (-33.9%) |

## Honest Notes

- On a tiny 264-vector `IndexFlatIP` index, FAISS search itself is sub-millisecond — so the **dominant latency cost is query embedding** (`all-MiniLM-L6-v2` on CPU). On a cache *miss*, embedding happens twice unless the query vector is reused directly by `EmbeddingEngine.search()`, which explains why savings are small or even negative when miss rate is high.
- In a production system with larger indexes or remote LLM answer generation after retrieval, a cache hit skips the expensive generation step and yields far larger latency savings.
- False hits are strictly defined as hitting on an unrelated query **or** returning the wrong cached seed entry for a paraphrase.
