# Invexa-AI Semantic Retrieval Evaluation Report

> **Data caveat:** Measured over the **SYNTHETIC** invoice corpus (264 invoices, `eval/data/synthetic_invoices.json`) using 25 golden NL queries (`eval/data/golden_queries.json`).

## Configuration

- **Index:** Real `backend.embeddings.embedding_engine.EmbeddingEngine` (`faiss.IndexFlatIP`)
- **Embedding model:** `all-MiniLM-L6-v2` (`sentence_transformers`)
- **Candidate pool before rerank:** `top-20` → evaluated at `top-5`
- **Cross-encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (local HuggingFace cache, offline)

## Summary — Reranking OFF vs ON

| Mode | Recall@5 | Hit@5 | MRR | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: |
| Reranking OFF (FAISS bi-encoder) | **0.9200** | 0.9200 | **0.4647** | 10.73 |
| Existing Keyword Reranker (`RAGPipeline`) | **0.9600** | 0.9600 | **0.5540** | 10.47 |
| Reranking ON (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | **0.8400** | 0.8400 | **0.5560** | 490.47 |

## Per-Query Comparison

| ID | Expected | OFF Top-5 | OFF RR | KW RR | CE Top-5 | CE RR |
| --- | --- | --- | :---: | :---: | --- | :---: |
| `Q01` | `[1]` | `[49, 1, 121, 181, 243]` | 0.50 | 0.50 | `[243, 49, 1, 145, 121]` | 0.33 |
| `Q02` | `[2]` | `[110, 38, 2, 26, 122]` | 0.33 | 0.25 | `[74, 182, 177, 194, 134]` | 0.00 |
| `Q03` | `[3]` | `[183, 3, 235, 39, 63]` | 0.50 | 1.00 | `[183, 3, 87, 75, 111]` | 0.50 |
| `Q04` | `[4]` | `[76, 124, 196, 160, 100]` | 0.00 | 0.20 | `[4, 124, 76, 216, 160]` | 1.00 |
| `Q05` | `[5]` | `[174, 53, 5, 65, 249]` | 0.33 | 1.00 | `[197, 249, 53, 5, 174]` | 0.25 |
| `Q06` | `[6]` | `[102, 238, 126, 6, 138]` | 0.25 | 0.25 | `[102, 238, 66, 54, 6]` | 0.20 |
| `Q07` | `[7]` | `[244, 151, 139, 187, 199]` | 0.00 | 0.00 | `[151, 244, 250, 139, 187]` | 0.00 |
| `Q08` | `[8]` | `[116, 8, 140, 80, 92]` | 0.50 | 0.50 | `[200, 56, 8, 208, 152]` | 0.33 |
| `Q09` | `[9, 167]` | `[189, 167, 9, 57, 105]` | 0.50 | 0.50 | `[189, 167, 9, 153, 93]` | 0.50 |
| `Q10` | `[10]` | `[178, 10, 82, 154, 46]` | 0.50 | 0.50 | `[154, 82, 130, 190, 70]` | 0.00 |
| `Q11` | `[11]` | `[11, 83, 191, 35, 211]` | 1.00 | 1.00 | `[11, 143, 83, 162, 71]` | 1.00 |
| `Q12` | `[12, 166]` | `[36, 166, 12, 108, 60]` | 0.50 | 0.50 | `[36, 166, 12, 24, 108]` | 0.50 |
| `Q13` | `[14]` | `[14, 158, 172, 202, 62]` | 1.00 | 1.00 | `[172, 62, 14, 158, 202]` | 0.33 |
| `Q14` | `[15]` | `[111, 123, 135, 15, 246]` | 0.25 | 0.20 | `[123, 246, 111, 241, 15]` | 0.20 |
| `Q15` | `[16]` | `[16, 112, 204, 100, 52]` | 1.00 | 1.00 | `[16, 100, 52, 204, 112]` | 1.00 |
| `Q16` | `[18]` | `[150, 42, 54, 18, 238]` | 0.25 | 0.33 | `[18, 42, 54, 30, 150]` | 1.00 |
| `Q17` | `[19]` | `[43, 115, 239, 127, 19]` | 0.20 | 0.20 | `[127, 164, 79, 19, 239]` | 0.25 |
| `Q18` | `[20]` | `[44, 20, 188, 152, 56]` | 0.50 | 0.50 | `[44, 20, 173, 140, 68]` | 0.50 |
| `Q19` | `[21]` | `[57, 141, 69, 21, 9]` | 0.25 | 0.33 | `[21, 141, 69, 57, 93]` | 1.00 |
| `Q20` | `[22]` | `[118, 58, 94, 22, 210]` | 0.25 | 0.33 | `[22, 118, 58, 94, 142]` | 1.00 |
| `Q21` | `[23]` | `[23, 47, 59, 35, 131]` | 1.00 | 1.00 | `[23, 47, 59, 131, 155]` | 1.00 |
| `Q22` | `[24]` | `[96, 24, 156, 60, 120]` | 0.50 | 0.50 | `[212, 48, 60, 120, 84]` | 0.00 |
| `Q23` | `[33]` | `[117, 129, 69, 33, 9]` | 0.25 | 0.25 | `[33, 129, 69, 117, 153]` | 1.00 |
| `Q24` | `[29]` | `[29, 217, 149, 185, 137]` | 1.00 | 1.00 | `[29, 149, 137, 185, 41]` | 1.00 |
| `Q25` | `[31]` | `[115, 161, 103, 31, 207]` | 0.25 | 1.00 | `[31, 207, 115, 161, 103]` | 1.00 |

## Honest Notes

- `EmbeddingEngine.build_invoice_text()` truncates `raw_text` to **300 characters**, which can cut off later line items and notes on longer invoices.
- Reranking adds cross-encoder inference latency over the top-20 candidate pool on CPU; whether the Recall@5 / MRR gain justifies that latency depends on workload.
- Note: Invexa-AI's live `RAGPipeline.query()` currently uses only the lightweight keyword-overlap reranker (not a cross-encoder). No existing backend code was changed here.
