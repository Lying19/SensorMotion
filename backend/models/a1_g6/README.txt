RF-H3 T0, SVM-H3 training-only T5, kNN-H4 T0. Runtime trim_sec=0 for ALL. Same 70-feature A1/G6 schema. Smoke tests check prediction consistency, not accuracy. LORO references are selected on the same recordings; no independent validation. Load only trusted joblib artifacts. Keep original stage14 backup.

RF-H3 is XZ-compressed (103051196 bytes), preserving the original serialized payload exactly. Manifest hash updated; no retraining. SVM-H3 and kNN-H4 unchanged.
Render optimization: RF-H3.compact.npz is the verified exact pure-leaf inference representation of the 300-tree RF-H3. The original RF-H3.joblib is optional for deployment, but keep a local research backup. See compact_rf in model_manifest.json. Re-export locally after reinstalling original stage-14 models.
