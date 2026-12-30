# Robotic Assembly & Multi-Part CAD Benchmark Catalog

This document summarizes the **96-dataset Robotic Assembly & Manipulation Benchmark Corpus** and companion **Multi-Part CAD Assembly Collections** indexed by our curation suite and [`MLGDT/Assembly-KG-96`](https://huggingface.co/datasets/MLGDT/Assembly-KG-96).

> **Zero Raw Asset Redistribution**: This repository distributes **only** curation scripts, schema validators, SI-unit conversion specs, and catalog manifests. Always obtain raw CAD archives and human/robot demonstrations from their official upstream releases under their respective licenses.

## 1. Upstream CAD & Assembly Benchmark Families & Licenses

| Upstream Corpus Family | Domain & Modality | Upstream License / Access | Official Upstream Source |
| --- | --- | --- | --- |
| **Fusion 360 Gallery Assembly** | Multi-part parametric B-Rep / STEP / joint graphs (`8,252` assemblies) | CC BY-NC-SA 4.0 / Autodesk Research Terms | `AutodeskAILab/Fusion360GalleryDataset` |
| **AutoMate** | Normalized STEP & ParaSolid mating assemblies (`2,621` assemblies) | MIT (code) / Upstream Onshape Terms (data) | `juned99/automate` |
| **Assembly101** | Multi-view Ego+Exo RGB & 3D procedural toy assembly/mistake graphs | CC BY-NC 4.0 (Academic) | `assembly-101.github.io` |
| **IKEA ASM** | Multi-view furniture assembly RGB-D, pose & atomic action graphs | Academic Research License | `ikeaasm.github.io` |
| **FurnitureBench** | Real Franka Panda long-horizon 3D-printed furniture assembly + human interventions | MIT License | `clvrai/furniture-bench` |
| **REASSEMBLE** | Real Franka multi-modal contact-rich assembly/disassembly (force/torque, audio, RGB-D) | CC BY 4.0 | `reassemble-dataset.github.io` |
| **ALOHA / Trossen / CORTX / rpwang Bimanual** | Bimanual insertion, tactile unscrewing, force-labeled peg/connector assembly | Apache-2.0 / MIT / CC BY 4.0 | HuggingFace `lerobot` ecosystem |
| **ManiSkill 3 / MimicGen / RoboTwin 2.0 / LIBERO / Isaac Lab** | GPU-parallelized peg-in-hole, gear meshing, nut-on-peg & recovery rollouts | Apache-2.0 / MIT / BSD-3-Clause | Official open-source simulation suites |

## 2. Indexed 96-Entry Assembly Benchmark Inventory (`manifests/assembly_96_corpus_catalog.json`)

| Dataset Entry | Completeness Tier | Physical Size (GiB) | Primary File Formats |
| --- | --- | ---: | --- |
| `aloha_sim_insertion_human` | `complete_canonical` | `0.085` | structured metadata/trajectories |
| `aloha_sim_insertion_scripted` | `complete_canonical` | `0.066` | structured metadata/trajectories |
| `aloha_static_screw_driver_lerobot` | `complete_canonical` | `0.001` | structured metadata/trajectories |
| `aloha_tactile_unscrew_official` | `complete_canonical` | `5.442` | structured metadata/trajectories |
| `assemble_them_all_rotation_official` | `complete_canonical` | `0.021` | structured metadata/trajectories |
| `assembly101_annotations` | `partial_or_docs_only` | `0.000` | structured metadata/trajectories |
| `assembly101_labels` | `complete_canonical` | `0.175` | structured metadata/trajectories |
| `assembly_peg_insertion_lukasskellijs` | `complete_canonical` | `0.002` | structured metadata/trajectories |
| `assembly_planner_dataset` | `complete_canonical` | `0.070` | structured metadata/trajectories |
| `autobio_screw_loose_mujoco` | `complete_canonical` | `0.708` | structured metadata/trajectories |
| `autobio_screw_tighten_mujoco` | `complete_canonical` | `0.829` | structured metadata/trajectories |
| `bimanual_intel_processor_assembly` | `complete_canonical` | `0.433` | structured metadata/trajectories |
| `bimanual_intel_processor_subtask_annotations` | `complete_canonical` | `0.003` | structured metadata/trajectories |
| `bimanual_truss_assembly_v1` | `complete_canonical` | `1.567` | structured metadata/trajectories |
| `burger_assembly_v1` | `complete_canonical` | `1.524` | structured metadata/trajectories |
| `contactworld_insertion_peg` | `complete_canonical` | `10.144` | structured metadata/trajectories |
| `contactworld_insertion_usb` | `complete_canonical` | `15.277` | structured metadata/trajectories |
| `contactworld_screwing_nut` | `partial_or_docs_only` | `7.863` | structured metadata/trajectories |
| `cortx_bimanual_sandwich_full` | `complete_canonical` | `4.723` | structured metadata/trajectories |
| `cortx_bimanual_sandwich_sample` | `sample_or_derived` | `0.001` | structured metadata/trajectories |
| `cylinder_ring_assembly` | `complete_canonical` | `0.315` | structured metadata/trajectories |
| `davian_bolt_tightening` | `complete_canonical` | `0.698` | structured metadata/trajectories |
| `dexmg_three_piece_failures` | `complete_canonical` | `0.183` | structured metadata/trajectories |
| `dexmimicgen_three_piece_assembly` | `complete_canonical` | `4.026` | structured metadata/trajectories |
| `dexmimicgen_two_arm_threading` | `complete_canonical` | `3.645` | structured metadata/trajectories |
| `droid_1_0_1_manipulation_subset` | `sample_or_derived` | `0.017` | structured metadata/trajectories |
| `droid_1_0_1_sample` | `sample_or_derived` | `0.003` | structured metadata/trajectories |
| `extend_msd_connector` | `complete_canonical` | `1.191` | structured metadata/trajectories |
| `franka_nut_assembly_square_v3` | `complete_canonical` | `0.191` | structured metadata/trajectories |
| `franka_nut_blind_eval_r1` | `complete_canonical` | `0.264` | structured metadata/trajectories |
| `franka_nut_calibration_dp_v3` | `complete_canonical` | `0.227` | structured metadata/trajectories |
| `franka_nut_dagger_dp_v2` | `complete_canonical` | `0.309` | structured metadata/trajectories |
| `franka_nut_dagger_dp_v2_r2` | `complete_canonical` | `0.260` | structured metadata/trajectories |
| `franka_nut_rollout_dp_v2` | `complete_canonical` | `0.072` | structured metadata/trajectories |
| `furniturebench_lerobot_subset` | `sample_or_derived` | `4.501` | structured metadata/trajectories |
| `furniturebench_official` | `complete_canonical` | `59.684` | structured metadata/trajectories |
| `furniturebench_round_table_intervention` | `complete_canonical` | `5.166` | structured metadata/trajectories |
| `ikea_asm_mirror_annotations` | `complete_canonical` | `0.001` | structured metadata/trajectories |
| `isaaclab_gear_assembly_teleop` | `complete_canonical` | `6.005` | structured metadata/trajectories |
| `koch_screwdriver_orange_panel` | `complete_canonical` | `1.257` | structured metadata/trajectories |
| `lerobot_v3_peg_insertion` | `sample_or_derived` | `0.001` | structured metadata/trajectories |
| `libero_10` | `symlink_alias` | `0.000` | structured metadata/trajectories |
| `libero_10_official` | `complete_canonical` | `12.788` | structured metadata/trajectories |
| `libero_90` | `symlink_alias` | `0.000` | structured metadata/trajectories |
| `libero_90_official` | `complete_canonical` | `62.080` | structured metadata/trajectories |
| `libero_goal` | `symlink_alias` | `0.000` | structured metadata/trajectories |
| `libero_goal_official` | `complete_canonical` | `5.935` | structured metadata/trajectories |
| `libero_object` | `symlink_alias` | `0.000` | structured metadata/trajectories |
| `libero_object_official` | `complete_canonical` | `6.933` | structured metadata/trajectories |
| `libero_spatial` | `symlink_alias` | `0.000` | structured metadata/trajectories |
| `libero_spatial_official` | `complete_canonical` | `5.809` | structured metadata/trajectories |
| `maniskill_demos` | `complete_canonical` | `0.175` | structured metadata/trajectories |
| `maniskill_recovery_full` | `complete_canonical` | `13.801` | structured metadata/trajectories |
| `maniskill_recovery_sample` | `sample_or_derived` | `0.047` | structured metadata/trajectories |
| `mimicgen_nut_assembly_d0_224` | `sample_or_derived` | `1.911` | structured metadata/trajectories |
| `mimicgen_nut_ur5e_cross_embodiment` | `complete_canonical` | `0.840` | structured metadata/trajectories |
| `mimicgen_official` | `complete_canonical` | `22.445` | structured metadata/trajectories |
| `nut_assembly_square_teleop_v1` | `complete_canonical` | `0.005` | structured metadata/trajectories |
| `peg_insertion_outcome_pair` | `complete_canonical` | `0.135` | structured metadata/trajectories |
| `real_assembly_plane_franka` | `complete_canonical` | `0.341` | structured metadata/trajectories |
| `reassemble_lerobot_subset` | `sample_or_derived` | `0.598` | structured metadata/trajectories |
| `reassemble_official_multimodal` | `complete_canonical` | `11.427` | structured metadata/trajectories |
| `reboot26_m12_fastener_install_full` | `complete_canonical` | `31.666` | structured metadata/trajectories |
| `reboot26_m12_fastener_install_sample` | `sample_or_derived` | `0.488` | structured metadata/trajectories |
| `reboot26_m12_fastener_remove_full` | `complete_canonical` | `31.858` | structured metadata/trajectories |
| `reboot26_m12_fastener_remove_sample` | `sample_or_derived` | `0.503` | structured metadata/trajectories |
| `rlinf_maniskill_peg_joint_vision` | `complete_canonical` | `9.149` | structured metadata/trajectories |
| `robomimic_square` | `complete_canonical` | `0.227` | structured metadata/trajectories |
| `robomimic_square_mh_image_lerobot` | `complete_canonical` | `0.093` | structured metadata/trajectories |
| `robomimic_square_ph_image_lerobot` | `complete_canonical` | `0.035` | structured metadata/trajectories |
| `robomimic_tool_hang` | `complete_canonical` | `0.335` | structured metadata/trajectories |
| `robomimic_tool_hang_lerobot` | `complete_canonical` | `0.141` | structured metadata/trajectories |
| `robomimic_tool_hang_purewater_240` | `complete_canonical` | `0.443` | structured metadata/trajectories |
| `robomimic_tool_hang_real_full` | `partial_or_docs_only` | `0.000` | structured metadata/trajectories |
| `robomimic_tool_hang_real_subset` | `sample_or_derived` | `0.050` | structured metadata/trajectories |
| `robotwin2_demo_clean` | `complete_canonical` | `6.832` | structured metadata/trajectories |
| `robotwin2_franka_clean` | `complete_canonical` | `2.502` | structured metadata/trajectories |
| `robust_assembly_aklab_one_leg_low` | `complete_canonical` | `4.247` | structured metadata/trajectories |
| `robust_assembly_aklab_preview` | `partial_or_docs_only` | `0.000` | structured metadata/trajectories |
| `rpwang_bimanual_insert_force_full` | `complete_canonical` | `7.403` | structured metadata/trajectories |
| `rpwang_bimanual_insert_force_sample` | `sample_or_derived` | `0.008` | structured metadata/trajectories |
| `saharjrb_assembling_task1` | `complete_canonical` | `0.156` | structured metadata/trajectories |
| `saharjrb_assembling_task1_rnd` | `complete_canonical` | `0.184` | structured metadata/trajectories |
| `saharjrb_assembling_task3` | `complete_canonical` | `0.196` | structured metadata/trajectories |
| `saharjrb_assembling_task3_new` | `complete_canonical` | `0.217` | structured metadata/trajectories |
| `sam_evt2_connector_insertion` | `complete_canonical` | `0.029` | structured metadata/trajectories |
| `smolvla_peg_insertion_franka` | `complete_canonical` | `9.962` | structured metadata/trajectories |
| `so100_screw_lid_v0` | `complete_canonical` | `1.185` | structured metadata/trajectories |
| `so100_set_screw` | `complete_canonical` | `0.709` | structured metadata/trajectories |
| `so101_gear_assembly` | `complete_canonical` | `3.347` | structured metadata/trajectories |
| `trossen_aloha_static_peg_insertion` | `complete_canonical` | `0.795` | structured metadata/trajectories |
| `trossen_logo_assembly` | `complete_canonical` | `0.191` | structured metadata/trajectories |
| `trossen_stationary_peg_insertion` | `complete_canonical` | `1.093` | structured metadata/trajectories |
| `ur5e_nut_placement_eef` | `complete_canonical` | `1.376` | structured metadata/trajectories |
| `ur5e_three_piece_assembly_eef` | `complete_canonical` | `1.156` | structured metadata/trajectories |
| `water_pump_assembly_v3` | `complete_canonical` | `1.534` | structured metadata/trajectories |
