# HRC-DataFoundry v1 — Standardized & Unit-Calibrated HRC Tensor Store (`<DATA_ROOT>/hrc_processed_v1`)

- **Schema Version**: `hrc_processed_v1.0`
- **Generated (UTC)**: `2026-12-27T04:25:08.325229+00:00`
- **Source Corpus (Read-Only)**: `<DATA_ROOT>/hrc_collaboration_datasets` (27 open-source HRC datasets indexed; 10 deep-tensor pipelines executed at 100% coverage)
- **Processed Store Size**: `436.03 MB`
- **Schema Audit**: `overall_passed = True` (`127,435,389` tensor elements audited, `NaN = 0`, `Inf = 0`)

## SI Units Contract
All emitted tensors strictly obey SI units: meters (`m`), `m/s`, `m/s^2`, `m/s^3`, radians (`rad`), Newtons (`N`), Newton-meters (`N*m`), `N*m/s`, seconds (`s`), kilograms (`kg`), `m^3`, `m^2`.

## Automated Upstream Data-Hygiene Fixes Verified
1. **FreeTacMan (400 episodes)**: Automatically detected `FragileCup` in `[m, rad]` vs the other 9 tasks in `[mm, deg]`; cross-task speed ratio collapsed from `2218.8x` to `2.86x`.
2. **COMFI Industrial HRC (720 Sensix tables + 54 Franka source files)**: Converted raw moments from `N.mm` to `N*m` (`* 1e-3`) and explicitly quarantined 3 upstream header-only aligned CSV stubs (`1602_RobotWelding`, `1847_RobotPolishing`, `2307_RobotWelding`), yielding 51 verified non-empty Franka 7-DoF logs.
3. **KUKA LWR4+ (14,543 1 kHz windows)**: Neutralized raw `t ≈ 256 ms` collision alignment bias via symmetric edge-padded jittered windows (`peak_idx AUROC ~ 0.50`) AND strictly causal zero-lookahead onset triggers (`d5 > max(1.0 Nm, mu5+6*sd5)`, capturing >=96% of collisions within +50 ms) alongside 40 contiguous block IDs.
4. **THÖR-MAGNI v1.1 (52 sessions)**: Replaced naive comma-split with `csv.reader` + quoted European comma-decimal parsing (`THOR-Magni_170522_SC1A_R1.csv`), eliminating 6-column coordinate shifts on `Helmet_8` (`0` column mismatches across all 52 sessions).
5. **FORCE 3DV (398 episodes) & Secondary Corpora**: Enforced strict SI velocities (`30 Hz` -> `m/s`, `rad/s`), European comma-decimal parsing (Mobile Co-Manip), trailing-comma sanitization (FMG), and 7-joint effort extraction (BIRL).

## Key Artifacts
- `dataset_card.json` — Complete 27+ dataset registry & processed asset manifest
- `schema_validation.json` — Element-level finite/bound/count/unit verification
- `cross_dataset_priors.json` — Calibrated empirical HRC physical priors for downstream control & simulation
- `etl_audit_report.json` — Full execution metrics and per-dataset statistics
- `tensors/*.h5` & `tensors/*.npz` — Compressed standardized float32 tensors ready for PyTorch training
- `parquet/*.parquet` — Flat queryable Zstd-compressed feature tables
