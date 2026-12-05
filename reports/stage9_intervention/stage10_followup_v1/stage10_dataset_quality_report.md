# Stage 10.6 — Dataset Quality & Training Eligibility Report

**Status:** **ASSESSED**  
**Valid Experiments:** 11 / 11  
**Complete Matched Pairs:** 5 / 8  
**`evidence_status`:** `exploratory_pilot`  
**`training_eligible`:** `False`  
**Training Gate (`validate_dataset_for_training`):** `eligible=False` (`training_rejected:Insufficient independent intervention evidence for model training`)

## Confounding Factors

- Exploratory sample size (2 matched pairs per category) yields df=1.
- Single-host Docker Desktop environment may introduce host-level background contention.
- Fixed concurrency=1 regime may under-stress CPU/memory limits relative to production load.

## Recommendations

- Only 5/8 matched pairs are complete; repeat failed/incomplete pairs.
- Increase replica_scaling sample size beyond n=1 pairs before confirmatory inference.
- Increase cpu_limit_adjustment sample size beyond n=2 pairs before confirmatory inference.
- Increase memory_limit_adjustment sample size beyond n=0 pairs before confirmatory inference.
- Increase combined_cpu_replica sample size beyond n=2 pairs before confirmatory inference.
- Follow exploratory concurrency=1 pilot with higher-concurrency regimes in a separate campaign.

