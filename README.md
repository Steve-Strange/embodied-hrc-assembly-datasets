# Embodied HRC & Robotic Assembly Datasets — Curation, SI-Unit ETL & License Suite

[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue?style=flat-square)](LICENSE)
[![Metadata: CC BY 4.0](https://img.shields.io/badge/Metadata%20%26%20KG-CC%20BY%204.0-10b981?style=flat-square)](DATA_LICENSE.md)
[![HF Dataset: Assembly-KG-96](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MLGDT%2FAssembly--KG--96-ffd21e?style=flat-square)](https://huggingface.co/datasets/MLGDT/Assembly-KG-96)
[![HF Dataset: Game-HRC-v1](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MLGDT%2FGame--HRC--v1-ffd21e?style=flat-square)](https://huggingface.co/datasets/MLGDT/Game-HRC-v1)

Open-source curation scripts, SI-unit schema validators, upstream data-hygiene audit reports, empirical physical priors, and license/modality matrices across **27 Human-Robot Collaboration (HRC) corpora** and **96 Robotic Assembly & Multi-Part CAD benchmarks**.

> **Compliance Guarantee**: This repository distributes **only** reproducible curation code, schema specifications, and aggregate statistical metadata. **Zero** raw third-party datasets or copyrighted CAD meshes are redistributed here ([`DATA_LICENSE.md`](DATA_LICENSE.md)).

---

## Companion Open Datasets on HuggingFace (`MLGDT`)

| Dataset | Scope & Scale | License | Link |
| --- | --- | --- | --- |
| **`MLGDT/Assembly-KG-96`** | 164-node / 577-edge Real-to-Sim Robotic Assembly Knowledge Graph, 5-stage contact-phase taxonomy, failure precursor benchmarks (`AUROC 0.925` jam / `0.734` takeover), and 96-benchmark catalog (`28` files, `10.3 MB`). | CC BY 4.0 | [🤗 `MLGDT/Assembly-KG-96`](https://huggingface.co/datasets/MLGDT/Assembly-KG-96) |
| **`MLGDT/Game-HRC-v1`** | Multi-engine synthetic cooperative manipulation & active perception benchmark (`Godot CoopCam-4D`, `DirectorCam-HRC` Godot + Dual-FR3 MuJoCo, and `VoxelCoop-3D`). | CC BY-SA 4.0 / MIT | [🤗 `MLGDT/Game-HRC-v1`](https://huggingface.co/datasets/MLGDT/Game-HRC-v1) |

---

## Repository Structure

```text
embodied-hrc-assembly-datasets/
├── scripts/
│   └── inspect_hrc_corpus.py               # CPU-only read-only EDA & inode-deduplicated manifest builder
├── manifests/
│   ├── hrc_27_corpus_manifest.json         # Modality, sampling-rate & license matrix across 27 HRC datasets
│   └── assembly_96_corpus_catalog.json     # 96-entry robotic assembly & manipulation corpus inventory
├── hrc_si_v1/
│   ├── README.md                           # SI-unit contract & 5 upstream data-hygiene bug fixes
│   ├── dataset_card.json                   # Standardized schema & tensor/parquet inventory
│   ├── schema_validation.json              # 127,435,389-element finite/unit/bound audit results (0 NaN, 0 Inf)
│   └── cross_dataset_priors.json           # Calibrated empirical HRC physical priors (velocity, wrench, timing)
├── docs/
│   ├── HRC_27_CORPUS_GUIDE.md              # Detailed 4-category HRC taxonomy, gated registry & loader recipes
│   └── CAD_AND_ASSEMBLY_BENCHMARKS.md      # Multi-part CAD & 96 robotic assembly benchmark catalog & licenses
├── LICENSE                                 # Apache-2.0 (code & scripts)
└── DATA_LICENSE.md                         # Metadata license & upstream dataset compliance policy
```

---

## Verified Upstream Data-Hygiene Fixes (`hrc_si_v1/`)

During cross-corpus SI standardization (`m`, `m/s`, `rad`, `N`, `N·m`, `s`), our automated audit surfaced and patched five concrete upstream dataset pitfalls:

1. **FreeTacMan (`400` episodes)** — Mixed unit conventions: `FragileCup` is recorded in `[m, rad]` while the other 9 tasks use `[mm, deg]`; automatic scale normalization reduces cross-task speed spread from `2218.8×` to `2.86×`.
2. **COMFI Industrial HRC (`720` Sensix force tables + `54` Franka logs)** — Moments converted from `N·mm` to `N·m` (`×1e-3`), and 3 upstream header-only CSV stubs (`1602_RobotWelding`, `1847_RobotPolishing`, `2307_RobotWelding`) quarantined to yield `51` verified 7-DoF trajectories.
3. **KUKA LWR4+ Collision-vs-Contact (`14,543` 1 kHz windows)** — Eliminated raw `t ≈ 256 ms` window-alignment leakage (`peak_idx AUROC ≈ 0.50` after symmetric edge-padded jitter) and added causal zero-lookahead torque-rate triggers.
4. **THÖR-MAGNI v1.1 (`52` sessions, `1.26M` 100 Hz frames)** — Fixed 6-column coordinate shifts on `Helmet_8` caused by quoted European comma-decimals in `THOR-Magni_170522_SC1A_R1.csv`.
5. **FORCE 3DV (`398` SMPL-H episodes) & Biosignal Corpora** — Enforced `30 Hz` SI velocity differentiation, European decimal parsing, and 7-joint effort calibration.

---

## Quickstart

Point `EMBODIED_DATA_ROOT` to your local parent directory containing downloaded upstream benchmarks:

```bash
export EMBODIED_DATA_ROOT=/path/to/local/data
python3 scripts/inspect_hrc_corpus.py
```

## License

Code and curation scripts are released under [Apache-2.0](LICENSE); derived catalog metadata and physical priors are released under [CC BY 4.0](DATA_LICENSE.md).
