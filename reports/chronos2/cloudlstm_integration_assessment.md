# CausalTwin-CloudLSTM-Attention — Integration & Testing Assessment

**Date:** 2026-12-04  
**Integration File:** [counterfactual_effect.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/chronous/counterfactual_effect.py)  
**Test Suite:** [test_cloudlstm_pipeline.py](file:///C:/Users/DELL/Desktop/projects/CausalTwin/tests/evaluation/test_cloudlstm_pipeline.py) (`8 passed in 10.01s`)

---

## 1. Architecture Separation

| Component | Responsibility | Status |
|---|---|---|
| `CloudLSTMObservationalProvider` | Optional `Y_hat(0)` observational forecaster | Implemented (opt-in only; `eval_verified=false`) |
| `Chronos-2` | Default `Y_hat(0)` observational forecaster | Preserved as default (`y0_provider="chronos2"`) |
| `compute_mechanistic_delta` | Known capacity/DB-bottleneck intervention effects | Preserved unchanged |
| `ResidualEffectModel` | Unexplained intervention effects (`tau_hat_residual`) | Locked to `ZeroResidualEffectModel` (`training_eligible=false`) |
| `NNR` | Action ranking | Separate; unchanged |

## 2. Offline Verification Results

- `pytest tests/evaluation/test_cloudlstm_pipeline.py -v`: **8 passed in 10.01s**, covering schema leakage rejection, episode/family disjoint splitting, `< 3` group fail-closed check, training-only normalization & inverse scaling, timestamp/gap/missing-value handling, window boundaries, forward pass + masked attention + gradients + NaN loss rejection, checkpoint overwrite protection, CPU/GPU inference, naive persistence comparison, and `HybridCounterfactualPredictor(y0_provider="cloudlstm", training_eligible=False)` integration.

## 3. Recommendation

- Keep `y0_provider="chronos2"` as the default in `HybridCounterfactualPredictor`.
- Keep `models/causaltwin_cloudlstm_v1/` marked `eval_verified: false` until per-window baseline centering (`RevIN` / predicting delta from `x[:, -1, :]`) is added and held-out `macro_nmae_std` beats Naive Persistence.
