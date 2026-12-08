# WarpDrive parity fixtures

Reference outputs of Lead-DBS WarpDrive (the SlicerNetstim extension of 3D Slicer) on synthetic landmarks and fields, for the parity tests of `specs/19_refine_normalization.md` §15. Written by `scripts/warpdrive_reference.py`; no patient data. SlicerNetstim is GPL-3.0 software: the harness runs it inside Slicer as the reference tool and contains none of its code.

## Reference software

| | Version | Checksum |
|---|---|---|
| 3D Slicer | 5.10.0, revision 34045, `Slicer-5.10.0-win-amd64.exe` from download.slicer.org, installed per user under `%LOCALAPPDATA%/slicer.org/Slicer 5.10.0` | installer SHA-512 `999ef46b0f1f505eac30a423313930fb463147692d1641f42635889279c0059b595d2486671cd81f03607d33aefbae6b697f05e5b5164e45fb22c48b9abd2268` (equal to the one the site publishes) |
| SlicerNetstim | git 4e3d55a, `34045-win-amd64-SlicerNetstim-git4e3d55a-2025-11-10.zip`, installed with Slicer's extension manager | SHA-512 `a66b672fb12ad4639754edddace51d7a7b9764139f6032d8466b713ef579d75855949495525e3d907145631122c54310643bf7c776d7c1974d1a81ee096c1f39` (as the extension server lists it) |

Slicer 5.12.4, the current release on 2026-12-07, was not used: the extension server has no SlicerNetstim build for it on Windows. `versions.json` holds the versions every result was made with.

## Running

```bash
uv run python scripts/warpdrive_reference.py                    # all cases, outputs under ../LeadTutor/warpdrive_ref/
uv run python scripts/warpdrive_reference.py --cases rbf,curve  # some cases
uv run python scripts/warpdrive_reference.py --fixtures         # also refresh this folder
```

The script finds Slicer through `DBSLOC_SLICER_BIN` (the `Slicer` launcher), else the newest per-user install with SlicerNetstim. `DBSLOC_WARPDRIVE_REF` changes the output folder. Each case starts its own Slicer (`--no-splash --ignore-slicerrc`, `--no-main-window` except for *bake*, which needs WarpDrive's main window) with half the logical cores, and takes one to three minutes.

## Cases

| Folder | What WarpDrive does | Checked by |
|---|---|---|
| `rbf` | `FiducialRegistrationVariableRBF` CLI on 14 landmark sets (12³ grid at 5 mm), including the systems that settle the SVD cutoff | `crates/dbsloc-pipeline/tests/warpdrive_parity.rs` (R1, R2) |
| `rbf_node` | `computeWarp` with markups nodes (text round trip, an unselected point), samples of the grid transform and its inverse | both test files |
| `grid` | a smudge-like grid transform read by VTK, its inverse, `createSphere` | `crates/dbsloc-viz/src/warpdrive_parity_tests.rs` |
| `curve` | smudge path and drawn line resampling, draw to following line | `warpdrive_parity_tests.rs` |
| `session` | point, shrink, modifiable point and smudge corrections through `applyCorrection` | `warpdrive_parity_tests.rs` (R7) |
| `bake` | `LeadDBSCall.applyChanges` (`CompositeToGridTransform`) on a synthetic base pair | `warpdrive_parity.rs` (R3, R4) |
| `frame` | `invertSourceTargetNodes` to the native frame and back (reads the base pair of `bake`) | `warpdrive_parity.rs` (R6) |

Optional case, not in the default run and without a fixture yet: `quicksyn` (`--cases quicksyn`) reads the SlicerANTs *QuickSyN* preset as WarpDrive's Snap takes it (`antsRegistration.PresetManager().getPresetParametersByName('QuickSyN')`, the last stage) and writes it to `result.json` with the SlicerANTs version, the preset's module file and `checks`, a comparison with the parameters pinned in `specs/19` §4.5 from the preset file of SlicerANTs commit `2a55324` (`all_ok` true when every value is found). It needs the SlicerANTs extension, which is not installed on the machine of package 2; Snap of WarpDrive itself (harness case (d), R8) is not scripted yet.

```bash
cargo test -p dbsloc-pipeline --test warpdrive_parity -- --nocapture
cargo test -p dbsloc-viz --features warp-refine-embed --lib warpdrive_parity -- --nocapture
uv run pytest tests/test_warpdrive_reference.py   # regenerates rbf with Slicer (marker slicer; skipped without Slicer)
```

Positions in the JSON files are RAS millimetres, as Slicer reports them; the NIfTI fields hold LPS displacement vectors, as ITK writes them.
