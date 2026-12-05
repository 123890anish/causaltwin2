# Stage 10.5 — Intervention Comparison

**Status:** **VERIFIED**

- Individual treatments (`single_intervention`): `replica_scaling`, `cpu_limit_adjustment`, `memory_limit_adjustment`
- Combined treatment (`combined_intervention`): `combined_cpu_replica` (never attributed to individual treatments)

| Intervention | Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD RPS |
|---|---|---:|---:|---:|---:|---:|
| replica_scaling | single_intervention | 1 | 23.01 | 42.845 | -8.073 | -2.39 |
| cpu_limit_adjustment | single_intervention | 2 | -30.6535 | -134.578 | -46.193 | 2.526 |
| memory_limit_adjustment | single_intervention | 0 | None | None | None | None |
| combined_cpu_replica | combined_intervention | 2 | -16.2215 | -61.299 | -55.2285 | 1.8645 |

## Cumulative Read-Only Analysis (`stage9c_pilot_v1` + `stage9c_followup_v1`)

> [!NOTE]
> Original `stage9c_pilot_v1/` (`pair_rep_01`, `pair_mem_02`) and `stage9c_followup_v1/` (`pair_fu_cpu_01`, `pair_fu_cpu_02`, `pair_fu_comb_01`, `pair_fu_comb_02`, `pair_fu_rep_01`) remain stored separately with distinct `source_campaign` provenance. Neither dataset was overwritten or merged on disk.

| Intervention | Scope | Cumulative Pairs | Source Breakdown | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD Mem (MB) | Mean DiD RPS | Mean DiD DB (ms) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `replica_scaling` | `single_intervention` | `2` | `1` pilot (`pair_rep_01`) + `1` follow-up (`pair_fu_rep_01`) | `+15.033` | `+9.938` | `-19.785` | `+18.278` | `-1.1125` | `+9.7584` |
| `cpu_limit_adjustment` | `single_intervention` | `2` | `0` pilot + `2` follow-up (`pair_fu_cpu_01/02`) | `-30.6535` | `-134.578` | `-46.193` | `+1.5095` | `+2.526` | `-35.0768` |
| `memory_limit_adjustment` | `single_intervention` | `1` | `1` pilot (`pair_mem_02`) + `0` follow-up | `-9.488` | `-26.52` | `-5.221` | `-5.157` | `+0.583` | `-3.052` |
| `combined_cpu_replica` | `combined_intervention` | `2` | `0` pilot + `2` follow-up (`pair_fu_comb_01/02`) | `-16.2215` | `-61.299` | `-55.2285` | `+16.488` | `+1.8645` | `-18.0388` |

> [!WARNING]
> **Statistical Limitation:** Even cumulatively (`n = 2` pairs for `replica_scaling`, `cpu_limit_adjustment`, and `combined_cpu_replica`; `n = 1` for `memory_limit_adjustment`), `df <= 1` (`t_0.975 = 12.71`) provides exploratory evidence only and cannot support statistical significance, generalization, or model training (`training_eligible = false`).
