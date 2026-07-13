# MY-AMHGCN local cleanup decision list - 2026-07-12

This began as a decision list. The first approved cleanup pass was applied on
2026-07-13; see `docs/LOCAL_DATA_OUTPUT_CLASSIFICATION_20260713.md` for the
post-cleanup data/output classification.

Update: the historical `cross/`, `mirror/`, and `temp/` trees were later moved
under `local_archive/historical_outputs/`. The older path references below are
kept as cleanup-history context.

## Current state

- Local Git repository exists on branch `main`, but there is no first commit yet.
- Current local source manifest: `transfer_manifests/manifest_source_DESKTOP-KSPAV2L_20260712_095207.csv`
- Current server root manifest: `transfer_manifests/manifest_source_myserver_20260712_095013.csv`
- Current root comparison summary:
  `transfer_manifests/local_server_root_compare_summary_20260712.md`
- Core H36M source files match the server by SHA256:
  `train_H36M.py`, `test_H36M.py`, `datasets_setting/h36m.py`,
  `datasets_setting/occlusion.py`, `models/HypergraphModel.py`,
  `models/config.py`, and `utils/data_utils.py`.
- The only same-path source difference against the server root manifest is
  `H36M_MCC_Baseline/vis_utils.py`. Recommendation remains: keep the local
  6017-byte version unless you specifically need the smaller server version.

## Cleanup applied on 2026-07-13

Deleted:

- Python cache directories and `.pyc` / `.pyo` files.
- Old loose code copies under `temp/old files/`.
- `temp/test_H36M.py`.
- `H36M_MCC_Baseline/checkpoint/test1/新建 文本文档.txt`.
- `H36M_MCC_Baseline/baseline_tree_depth2_20260712_130207.txt`.
- 0-byte train logs in `cross/` and `mirror/`, plus empty directories left by
  that deletion.
- Superseded intermediate manifest/diff files from the earlier subdirectory
  comparison.
- `experiments/experiment_registry.xlsx.inspect.ndjson`.
- `scripts/build_file_manifest.py` was updated so `source` manifests exclude
  datasets, results, checkpoints, cross/mirror history, temp output, and other
  runtime artifacts.

Preserved:

- datasets
- checkpoints and non-empty training outputs
- result CSVs and figures
- profiling outputs
- current root manifests and root comparison reports
- post-cleanup local source manifest:
  `transfer_manifests/manifest_source_DESKTOP-KSPAV2L_20260713_114524.csv`

## A. Must keep for the first Git baseline

These should be kept and are reasonable to include in Git unless noted.

| Path | Why keep | Action |
| --- | --- | --- |
| `.gitignore` | Protects datasets, checkpoints, runs, and generated files from Git. | Keep |
| `.gitattributes` | Normalizes line endings and binary handling. | Keep |
| `H36M_MCC_Baseline/train_H36M.py` | Current H36M training entry point; matches server. | Keep |
| `H36M_MCC_Baseline/test_H36M.py` | Current H36M evaluation entry point; matches server. | Keep |
| `H36M_MCC_Baseline/models/` | Current model source; core files match server. | Keep |
| `H36M_MCC_Baseline/datasets_setting/` | Dataset loaders and occlusion config; current H36M files match server. | Keep |
| `H36M_MCC_Baseline/utils/` | Shared helper code. | Keep |
| `H36M_MCC_Baseline/vis_utils.py` | Imported by `test_H36M.py`; local copy is larger than server copy but should be kept unless proven wrong. | Keep local version |
| `H36M_MCC_Baseline/profile_train_step.py` | Referenced by `scripts/hpc_train_profile.sh`. | Keep |
| `H36M_MCC_Baseline/profile_validation_cycle.py` | Referenced by validation profiling deploy/run scripts. | Keep |
| `scripts/` | Root-level reusable scripts are the intended project layout. | Keep |
| `experiments/experiment_registry.csv` | Experiment ledger. | Keep |
| `experiments/update_experiment_registry.py` | Registry updater. | Keep |
| `experiments/notes/` | Experiment notes. | Keep |
| `docs/PROJECT_SYNC_GUIDE.md` | Manifest/local-server sync workflow. | Keep |
| `docs/PROJECT_ARCHITECTURE.md` | Navigation map, but one note is now stale; see section D. | Keep and fix |
| `docs/AMHGCN_KNOWN_ISSUES_AND_SOLUTIONS.md` | Troubleshooting ledger. | Keep |
| `docs/HPC_JOB_SCRIPT_AND_LOG_GUIDE.md` | Older scheduler-era guide; useful as historical runbook, but not current default. | Keep or mark archived |

## B. Must keep locally, but do not put in Git

These are not garbage. They are data, checkpoints, or generated experiment
artifacts. They should stay out of Git.

| Path | Size / evidence | Why keep locally | Decision options |
| --- | --- | --- | --- |
| `H36M_MCC_Baseline/datasets/` | 383 files, about 1302.74 MB | Required for local training/evaluation unless you can restore from elsewhere. | Keep locally; do not commit |
| `H36M_MCC_Baseline/checkpoint/pretrain/` | about 6.61 MB | Small pretrained/legacy weight. | Keep unless confirmed unused |
| `H36M_MCC_Baseline/checkpoint/test1/` | about 42.04 MB | Historical May 7 baseline/cross/mirror/centric checkpoints and skeleton images. | Keep if paper/debug evidence needed |
| `H36M_MCC_Baseline/results/data_results/` | 4 CSVs | Historical detailed H36M result CSVs. | Keep if paper tables rely on them |
| `H36M_MCC_Baseline/results/vis_results/` | 8 images, about 7.56 MB | Historical result figures. | Keep if paper figures rely on them |
| `H36M_MCC_Baseline/results/comparison_with_raw_data/` | 32 images, about 11.77 MB | Historical comparison figures. | Keep if paper figures rely on them |
| `H36M_MCC_Baseline/step_profile_runs/` | about 0.17 MB | Profiling evidence, small. | Keep or archive |
| `H36M_MCC_Baseline/validation_profile_runs/` | very small | Validation profiling evidence. | Keep or archive |

## C. Recommended delete after your approval

These are safe-looking cleanup candidates because they are cache files,
generated intermediate files, empty logs, or superseded comparison artifacts.

| Path / pattern | Evidence | Why considered extra | Suggested action |
| --- | --- | --- | --- |
| `**/__pycache__/` | 7 cache directories, `.pyc` files only | Python regenerates them. | Delete |
| `*.pyc` under project | 25 `.pyc` files found | Generated bytecode cache. | Delete |
| `H36M_MCC_Baseline/checkpoint/test1/新建 文本文档.txt` | Contains a one-line command note | Stray text note inside checkpoint folder, not source. | Delete or move command into notes |
| `cross/.../train_H36M_*.txt` and `mirror/.../train_H36M_*.txt` with 0 bytes | 4 exact empty-file duplicates by SHA256 | Empty logs carry no useful data. | Delete |
| `transfer_manifests/self_check_local.diff.csv` | Self-compare output, 0 differences | Smoke-check artifact. | Delete after baseline |
| `transfer_manifests/*_h36m_only.csv` | Derived from earlier partial-root comparison | Superseded by root manifest comparison. | Delete after baseline |
| `transfer_manifests/*_h36m_prefixed.csv` | Artificial path-normalized derivative | Superseded by root manifest comparison. | Delete after baseline |
| `transfer_manifests/*_h36m_code_only.csv` | Derived partial-root filtered manifests | Superseded by root code-focus comparison. | Delete after baseline |
| `transfer_manifests/local_h36m_vs_server_h36m*.diff.csv` | Earlier comparison based on server subdirectory manifest | Superseded by root comparison. | Delete after baseline |
| `transfer_manifests/local_vs_server_20260712_093514_093907.diff.csv` | Earlier raw compare against wrong server root | Misleading if used later. | Delete after baseline |
| `transfer_manifests/local_server_compare_summary_20260712.md` | Earlier summary based on subdirectory manifest | Superseded by `local_server_root_compare_summary_20260712.md`. | Delete or keep only as history |
| `H36M_MCC_Baseline/baseline_tree_depth2_20260712_130207.txt` | Generated tree snapshot | Redundant after `docs/PROJECT_ARCHITECTURE.md`. | Delete after baseline |
| `experiments/experiment_registry.xlsx.inspect.ndjson` | Inspection artifact for XLSX QA | Not needed for normal project work. | Delete after baseline if XLSX is trusted |

## D. Wrong or stale information to fix

These are not necessarily files to delete, but the information may mislead
future work.

| Path | Issue | Suggested action |
| --- | --- | --- |
| `docs/PROJECT_ARCHITECTURE.md` | Note still says the `.git` directory is incomplete. That was true earlier, but Git has now been initialized. | Update the note before first commit |
| `transfer_manifests/local_server_compare_summary_20260712.md` | Based on the earlier server manifest generated from `H36M_MCC_Baseline`, not project root. | Delete or mark superseded |
| `docs/ENV_ONLY_README.md` | Older environment-only / scheduler-era instructions mention old paths and `jsub`; current workflow is direct server training unless requested otherwise. | Keep only if marked historical, or move to archive |
| `docs/HPC_JOB_SCRIPT_AND_LOG_GUIDE.md` | Still useful as a runbook, but scheduler-oriented history should not be treated as current default. | Keep, but optionally add a note that current default is direct-server training |

## E. Optional archive or delete after you decide

These are not clearly wrong, but they are historical or generated output. They
take space or clutter the baseline decision.

| Path | Size / evidence | Why optional | Suggested decision |
| --- | --- | --- | --- |
| `temp/check_points/` | 56 files, about 444.52 MB | Old temporary checkpoints from Apr/May. | Delete if not needed for audit; otherwise archive outside Git |
| `temp/runs/` | TensorBoard event files | Old temporary run output. | Delete if not needed |
| `temp/old files/` | Old `train_H36M.py`, `test_H36M.py`, and visualization scripts | Old source snapshots can confuse future edits. | Archive or delete |
| `temp/test_H36M.py` | Old loose copy of test entry point | Duplicate/old copy outside intended structure. | Delete or archive |
| `cross/` | 25 files, about 194.39 MB | Historical cross-ablation outputs. | Keep only if needed for paper/audit; otherwise archive/delete |
| `mirror/` | 20 files, about 144.33 MB | Historical mirror-ablation outputs. | Keep only if needed for paper/audit; otherwise archive/delete |
| `platform_probe_runs/` | Root-level legacy probe output, 9 files | Duplicate location; intended location is under `H36M_MCC_Baseline/`. | Prefer delete/archive root-level copy |
| `H36M_MCC_Baseline/platform_probe_runs/` | 9 files, about 0.06 MB | Proper module-level probe archive, but old. | Keep or archive |
| `H36M_MCC_Baseline/runs/` | 2 TensorBoard event files | Regenerable local smoke/profiling output. | Delete if not needed |
| `H36M_MCC_Baseline/vis_results/` | 2 generated skeleton images | Generated from `test_H36M.py`; may be useful for visual proof. | Keep if needed, otherwise delete |
| `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs256_num64_reverseweight0.0_2026_06_30_09H_16M_31S/` | 38 files, about 364.73 MB | Many intermediate checkpoints. | Keep only best/final checkpoint plus log if space matters |
| Other `H36M_MCC_Baseline/checkpoint/train_H36M_baseline_bs*_2026_06_30_*` | each about 9.86 MB | Older batch-size probe checkpoints. | Keep if needed for profiling comparison, otherwise delete/archive |
| `H36M_MCC_Baseline/Fig_First_Pass_Autopsy.png` | Generated by `verify_first_pass.py` | Reproducible figure. | Keep if paper/debug evidence needed |
| `H36M_MCC_Baseline/Comprehensive_Autoregressive_Data.csv` | Used by `plot_exp1_comprehensive.py` | Input data for a plot script. | Keep with plot script, or delete both together |
| `H36M_MCC_Baseline/plot_exp1_comprehensive.py` | Uses `Comprehensive_Autoregressive_Data.csv` | Plotting helper, not current training source. | Keep if paper plot needed |
| `H36M_MCC_Baseline/plot_exp1_kinematics.py` | Plotting helper | Not current training source. | Keep if paper plot needed |
| `H36M_MCC_Baseline/verify_first_pass.py` | Generates `Fig_First_Pass_Autopsy.png`; command appears in stray text note | Verification/figure helper. | Keep if still useful |
| `docs/OCCLUSION_TRAINING_MODIFICATION_REPORT.md` | Local-only report | Historical explanation of occlusion edits. | Keep or archive |
| `H36M_MCC_Baseline/datasets/h36m/h36m_point_visualizer.py` and related point-table/images | Dataset visualization helper and generated docs/images | Useful for skeleton inspection but not training-critical. | Keep if you still inspect joint mappings |
| `experiments/experiment_registry.xlsx` and preview PNG | Human-friendly registry view | CSV is source of truth; XLSX/preview are convenience outputs. | Keep or regenerate later |
| `unnamed.jpg` | Old terminal screenshot | Not referenced by source/docs; likely old debugging screenshot. | Delete if no need to view old terminal state |

## F. Do not merge into local baseline

These were observed in the server manifest, not as local folders. They explain
server/local differences but do not require local deletion.

| Server path | Reason |
| --- | --- |
| `2023-NN-AMHGCN/` | Older or parallel source tree plus datasets; do not merge into current Git baseline unless you want an archive. |
| `Exp_Cross/`, `Exp_Mirror/` | Server-side historical experiment outputs; do not import into local Git baseline. |
| `H36M_MCC_Baseline/scripts/` on server | Duplicate placement of local root-level `scripts/`; keep root-level `scripts/` as source of truth. |

## Recommended first cleanup batch

If you want the safest first action, approve only this batch:

1. Delete all `__pycache__/` directories and `.pyc` files.
2. Delete 0-byte logs in `cross/` and `mirror/`.
3. Delete superseded `transfer_manifests` intermediate CSV/diff files from the earlier subdirectory comparison.
4. Delete or archive `H36M_MCC_Baseline/baseline_tree_depth2_20260712_130207.txt`.
5. Update the stale `.git` note in `docs/PROJECT_ARCHITECTURE.md`.

After that, make the first Git baseline commit. Larger historical-output
cleanup (`temp/`, `cross/`, `mirror/`, checkpoint pruning) should be a second
decision because it can remove audit or paper evidence.
