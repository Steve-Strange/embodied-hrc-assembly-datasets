# Data License & Non-Redistribution Policy (`embodied-hrc-assembly-datasets`)

1. **Zero Raw Third-Party Dataset Redistribution**:
   This repository contains **zero** raw third-party human-robot collaboration recordings, **zero** copyrighted CAD meshes (`.step`, `.obj`, `.stl`, `.fbx`), **zero** SMPL-X/MANO `.npz` body meshes, and **zero** proprietary checkpoints.

2. **License for Curation Scripts, Schemas & Derived Metadata**:
   - All original ETL/EDA Python scripts (`scripts/`), JSON schema validators (`hrc_si_v1/schema_validation.json`), and documentation are licensed under the **Apache License 2.0** (`LICENSE`).
   - Derived aggregate statistical priors (`hrc_si_v1/cross_dataset_priors.json`) and catalog indexes (`manifests/`) are released under **CC BY 4.0** for academic and open-source use.

3. **Upstream Dataset Compliance**:
   Researchers using `scripts/inspect_hrc_corpus.py` to audit or preprocess local copies of upstream datasets (e.g., THÖR-MAGNI, KTH Handovers, KUKA LWR Collision-vs-Contact, COMFI, FreeTacMan, CORE4D, Assembly101, IKEA ASM, FurnitureBench, REASSEMBLE, Fusion 360 Gallery, AutoMate) must obtain each dataset from its official upstream distribution and comply with each upstream author's license and citation requirements.
