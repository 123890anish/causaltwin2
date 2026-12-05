# Chronos-2 Group-Aware Split & Leakage Audit

**Metadata Path:** `models/causaltwin_chronos2_lora_v1/model_metadata.json`  
**Data Hash:** `bddba47c59ac`  
**Split Audit Status:** **FAIL / NOT VERIFIED (no persisted split manifest)**

## Findings & Fixes Applied

- Removed single-episode `item_id` fallback split in `chronous/pipeline.py` (now fails closed if `< 3` independent episodes).
- Removed `val_ep = test_ep` overlap fallback in `chronous/dataset.py` (requires disjoint train/val/test groups).
- Added `audit_group_split()` and `persist_split_manifest()` checking episode/group/scenario-family disjointness.
- Moved normalization statistics (`compute_training_normalization_stats()`) strictly to `train_df` only.

## Split Counts

- Current checkpoint metadata (`models/causaltwin_chronos2_lora_v1/model_metadata.json`) predates `split_manifest.json` -> **NOT VERIFIED**.
