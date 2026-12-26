# Detection Coverage Matrix

Only defensible technical mappings are included. Financial fraud detections and statistical ML anomalies are intentionally **not** forced into Enterprise MITRE ATT&CK techniques.

| Rule / Detector | Classification | Category | Default Severity | Sigma Rule | Framework Mapping | Rationale |
| --- | --- | --- | :---: | --- | --- | --- |
| `RULE-AUTH-001` | `cyber_incident` | `brute_force_auth` | high | `auth_brute_force.yml` | ATT&CK `T1110` | ≥5 failed logins for actor/IP in 5m |
| `RULE-AUTH-002` | `cyber_incident` | `anomalous_auth` | medium | — | ATT&CK `T1078` | Success after ≥3 failures or ≥3 distinct IPs in 10m |
| `RULE-AUTHZ-001` | `cyber_incident` | `unauthorized_access` | high | `unauthorized_access.yml` | ATT&CK `T1078`, `T1087` | ≥3 authorization denials across resources in 5m |
| `RULE-API-001` | `cyber_incident` | `api_abuse` | medium | — | ATT&CK `T1498` | ≥40 API requests from single actor in 60s |
| `RULE-DOC-001` | `cyber_incident` | `data_exfiltration_risk` | high | `data_exfiltration.yml` | ATT&CK `T1005`, `T1213` | ≥10 document downloads in 5m |
| `RULE-EXP-001` | `cyber_incident` | `data_exfiltration_risk` | medium | `data_exfiltration.yml` | ATT&CK `T1213` | ≥3 exports in 10m or single export ≥100 rows |
| `RULE-UPL-001` | `cyber_incident` | `malicious_upload` | high | `malicious_upload.yml` | ATT&CK `T1190` | Magic-byte spoofing, path traversal, or active PDF script |
| `RULE-ADM-001` | `cyber_incident` | `privileged_action` | high | — | ATT&CK `T1485` | Bulk clear, role escalation, off-hours admin op, ≥5 deletes |
| `RULE-AI-001` | `cyber_incident` | `prompt_injection` | high | `prompt_injection.yml` | OWASP `LLM01` / ATLAS `AML.T0051` | Not forced into classic Enterprise ATT&CK |
| `ML-UEBA-001` | `cyber_incident` | `behavioral_anomaly` | low–high | — | None (statistical) | IsolationForest + Autoencoder + hourly z-score; requires corroboration |
| `FRAUD-ENGINE-001` | `financial_fraud` | `invoice_fraud` | low–high | — | None (financial fraud) | Separate classification from cyber incidents |
