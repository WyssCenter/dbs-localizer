# WarpDrive parity fixtures

Reference outputs of Lead-DBS WarpDrive (the SlicerNetstim extension of 3D Slicer) on synthetic landmarks and fields, for the parity tests of `specs/19_refine_normalization.md` §15. Written by `scripts/warpdrive_reference.py`; no patient data. SlicerNetstim is GPL-3.0 software: the harness runs it inside Slicer as the reference tool and contains none of its code.

## Reference software

| | Version | Checksum |
|---|---|---|
| 3D Slicer | 5.10.0, revision 34045, `Slicer-5.10.0-win-amd64.exe` from download.slicer.org, installed per user under `%LOCALAPPDATA%/slicer.org/Slicer 5.10.0` | installer SHA-512 `999ef46b0f1f505eac30a423313930fb463147692d1641f42635889279c0059b595d2486671cd81f03607d33aefbae6b697f05e5b5164e45fb22c48b9abd2268` (equal to the one the site publishes) |
| SlicerNetstim | git 4e3d55a, `34045-win-amd64-SlicerNetstim-git4e3d55a-2025-11-10.zip`, installed with Slicer's extension manager | SHA-512 `a66b672fb12ad4639754edddace51d7a7b9764139f6032d8466b713ef579d75855949495525e3d907145631122c54310643bf7c776d7c1974d1a81ee096c1f39` (as the extension server lists it) |
| SlicerANTs | git 2a55324, `34045-win-amd64-SlicerANTs-git2a55324-2026-03-09.zip`, installed with Slicer's extension manager on 2026-12-08 (for the optional cases `quicksyn` and `snap`; its `antsRegistration` is ANTs 2.5.3.post10-g8c4e207, recorded in `snap/result.json`) | SHA-512 `e564c2676a2c6860ddaa2b590ae9f194d622ae999bc1e60f2b5d161ef2c45cf9f904a3d7761f8f8787027c3b2ec6998d81f7ce931ad0a405f7c4286524bb2ece` (as the extension server lists it) |

Slicer 5.12.4, the current release on 2026-12-07, was not used: the extension server has no SlicerNetstim build for it on Windows. `versions.json` holds the versions every result was made with.

## Running

```bash
uv run python scripts/warpdrive_reference.py                    # all cases, outputs under ../LeadTutor/warpdrive_ref/
uv run python scripts/warpdrive_reference.py --cases rbf,curve  # some cases
uv run python scripts/warpdrive_reference.py --fixtures         # also refresh this folder
```

The script finds Slicer through `DBSLOC_SLICER_BIN` (the `Slicer` launcher), else the newest per-user install with SlicerNetstim. `DBSLOC_WARPDRIVE_REF` changes the output folder. Each case starts its own Slicer (`--no-splash --ignore-slicerrc`, `--no-main-window` except for *bake* and *tools*, which need WarpDrive's main window; it stays hidden) with half the logical cores, and takes one to three minutes.

## Cases

| Folder | What WarpDrive does | Checked by |
|---|---|---|
| `rbf` | `FiducialRegistrationVariableRBF` CLI on 14 landmark sets (12³ grid at 5 mm), including the systems that settle the SVD cutoff | `crates/dbsloc-pipeline/tests/warpdrive_parity.rs` (R1, R2) |
| `rbf_node` | `computeWarp` with markups nodes (text round trip, an unselected point), samples of the grid transform and its inverse | both test files |
| `grid` | a smudge-like grid transform read by VTK, its inverse, `createSphere` | `crates/dbsloc-viz/src/warpdrive_parity_tests.rs` |
| `curve` | smudge path and drawn line resampling, draw to following line | `warpdrive_parity_tests.rs` |
| `session` | point, shrink, modifiable point and smudge corrections through `applyCorrection` | `warpdrive_parity_tests.rs` (R7) |
| `tools` | harness case (c): the WarpDrive tools driven by synthetic mouse events in the slice views of a hidden main window (0.25 mm per pixel, auto update on, field spacing 2 mm, stiffness 0.1, 20³ input grid at 2 mm): point to point, shrink, a modifiable point in the sagittal view, expand in the coronal view, draw to following line, draw to nearest and from nearest model (two ellipsoid models; the cut mesh WarpDrive snaps to is saved with the step), a fixed point from the corrections table and a smudge; per step the events with their RAS positions, source and target as WarpDrive holds them and the correction field after the step | `warpdrive_parity_tests.rs` `tools_match_warpdrive_effects` (R7) |
| `bake` | `LeadDBSCall.applyChanges` (`CompositeToGridTransform`) on a synthetic base pair | `warpdrive_parity.rs` (R3, R4) |
| `frame` | `invertSourceTargetNodes` to the native frame and back (reads the base pair of `bake`) | `warpdrive_parity.rs` (R6) |

Optional cases, not in the default run (they need the SlicerANTs extension). `quicksyn`, without a fixture, (`--cases quicksyn`) reads the SlicerANTs *QuickSyN* preset as WarpDrive's Snap takes it (`antsRegistration.PresetManager().getPresetParametersByName('QuickSyN')`, the last stage) and writes it to `result.json` with the SlicerANTs version, the preset's module file and `checks`, a comparison with the parameters pinned in `specs/19` §4.5 from the preset file of SlicerANTs commit `2a55324` (`all_ok` true when every value is found). It needs the SlicerANTs extension. Run on 2026-12-08 with SlicerANTs git 2a55324 (table above): every value found, `all_ok` true. No fixture is kept: no test reads it, and its `result.json` names local install paths. `snap` (`--cases snap`, harness case (d)) runs WarpDrive's own Snap (`WarpDriveLogic.runSnap`) three times in each mode on the shipped 1 mm template (`resources/templates/space/MNI152NLin2009bAsym/res-1mm/t1.nii.gz`, SHA-256 in the result) as template and as subject, the subject under a known affine warp, with four targets in three point corrections (the last, `point_3`, has a radius of 40 mm, above the 30 mm floor of the crop margin); its fixture `snap/result.json` (8.9 kB, no images) holds the definition, the moved targets of every run and the times, and is checked by `crates/dbsloc-pipeline/tests/warpdrive_snap_parity.rs` (R8). Run on 2026-12-08 with 4 ITK threads: the three runs of each mode are identical; WarpDrive's Snap took about 4.5 s (*Last correction*) and 49 s (*All corrections*) and lies 0.063 mm and 0.079 / 0.131 mm (mean / max) from the exact answer. R8 (owner decision 2026-12-09): ours against WarpDrive within max(that distance, 0.20 mm), mean over the moved targets and max. Results of 2026-12-09 (release build, 4 threads, crops as WarpDrive: fixed 79³, moving 83 × 86 × 82 voxels): *Last correction* 0.107 mm on wgpu (Intel Arc 140V, 0.83 s), 0.109 mm on the software adapter (9.7 s), 0.016 mm with the bundled ANTs 2.6.5 (4.3 s); *All corrections* mean / max 0.014 / 0.022 mm (4.8 s), 0.016 / 0.028 mm (109 s) and 0.009 / 0.019 mm (50 s). A second sub-case `warped` (2026-12-09) puts the subject under a smooth grid transform (three sine terms of 1.0–1.5 mm, 2 mm grid) that the affine node observes, as WarpDrive's subject observes its loaded warp, so Slicer hardens non-linearly and our Snap resamples: WarpDrive 0.167 mm (*Last correction*) and 0.330 / 0.554 mm (*All corrections*) from the exact answer, its runs again identical; ours against WarpDrive 0.060 mm and 0.015 / 0.031 mm on wgpu (Arc 140V), 0.074 mm and 0.018 / 0.043 mm on the software adapter, 0.054 mm and 0.017 / 0.026 mm with ANTs 2.6.5. WarpDrive took about 4.8 s and 43 s there.

```bash
cargo test --release -p dbsloc-pipeline --test warpdrive_snap_parity -- --include-ignored --nocapture   # the wgpu test needs an adapter; the ANTs test finds antsRegistration as the pipeline does
```

Case `tools` (2026-12-09, about 31 s): each step is replayed alone from WarpDrive's record and field before it. Landmarks within 0.01 mm for every tool (largest 7.2e-3 mm, the targets of the modifiable point; draw to structure snaps on WarpDrive's own cut mesh, rule of `specs/19` §4.3); the fields after each step within the R7 bound, except the smudge (condition number 1.9e13), which is reported under R2's rule (ours 1.43 mm from WarpDrive on a 7.7 mm field; landmark residual ours 3.95 mm, WarpDrive 4.80 mm). The shrink ring runs the other way round in Slicer's left-handed axial frame, so the test compares landmark sets.

The Lead-Tutor replay (R9, not a case and not a fixture) runs with `replay`; it reads a finished cohort run and writes only under `--out`, never into this repository:

```bash
uv run python scripts/warpdrive_reference.py replay --run-root <cohort run> --experts <experts file> --out <folder>
```

Per subject, one at a time, in a copy of the run under `--out` (files of 1 MB and more hard-linked, the others copied): `dbsloc norm export-leaddbs` writes the automatic dense pair; six scripted point corrections (STN, GPi and thalamus on both sides, shifts of 1–4 mm, radius 10–20 mm, seeded) go to WarpDrive (`computeWarp`, its own `saveSourceTarget`, then `LeadDBSCall.applyChanges` in a hidden main window), and `dbsloc norm refine` imports the `source.json` / `target.json` WarpDrive saved; the native contacts are mapped through WarpDrive's baked inverse and compared with our refined template contacts, then both sides are scored with `scripts/leadtutor_cohort.py` and compared with the D9 rule. It stops before a subject when less than 6 GB is free (a subject needs about 1 GB while it runs).

```bash
cargo test -p dbsloc-pipeline --test warpdrive_parity -- --nocapture
cargo test -p dbsloc-viz --features warp-refine-embed --lib warpdrive_parity -- --nocapture
uv run pytest tests/test_warpdrive_reference.py   # regenerates rbf with Slicer (marker slicer; skipped without Slicer)
```

Positions in the JSON files are RAS millimetres, as Slicer reports them; the NIfTI fields hold LPS displacement vectors, as ITK writes them.
