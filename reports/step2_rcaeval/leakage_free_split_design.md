# RCAEval Step 2A — Leakage-Free Split Design (`leakage_free_split_design.md`)

## 1. Cross-Benchmark Scenario Family Analysis (Issue 1 Resolution)
- Out of **`127`** unique `(system | root_cause_service | fault_type)` scenario families across `data/RCAEval/`, **`65` families (`51.2%`) appear in multiple benchmark suites** (e.g., `ob|checkoutservice|cpu` appears in both `RE1` and `RE2`).
- Grouping only by `benchmark | root_cause_service | fault_type` (`192` groups) would allow the same `(system, service, fault)` family to appear in both Train (`RE1`) and Test (`RE2`).
- **Resolved Grouping Key:** **`system | root_cause_service | fault_type`** (`127` scenario-family groups) keeps all repetitions **and** cross-benchmark variants of the same `(system, service, fault)` in the same partition.

## 2. Proposed 70% / 15% / 15% Family-Grouped Partition (`GroupShuffleSplit(random_state=42)`)

| Partition | Scenario Families | Incidents | Suites (`RE1 / RE2 / RE3`) | Systems (`ob / ss / tt`) |
| :--- | :---: | :---: | :--- | :--- |
| **Train** | **88** | **526** | `280 / 189 / 57` | `155 / 182 / 189` |
| **Validation** | **19** | **95** | `35 / 33 / 27` | `28 / 31 / 36` |
| **Test** | **20** | **114** | `60 / 48 / 6` | `62 / 32 / 20` |
| **Total** | **127** | **735** | `375 / 270 / 90` | `245 / 245 / 245` |

- **Scenario-Family Overlap Verification:**
  - `Train ∩ Validation`: **`0` families**
  - `Train ∩ Test`: **`0` families**
  - `Validation ∩ Test`: **`0` families**
