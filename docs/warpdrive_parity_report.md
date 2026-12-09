# Refine normalization against Lead-DBS WarpDrive: tools and Lead-Tutor replay

*Work package 12 of `specs/19_refine_normalization.md` (§15.1 harness case (c), §15.2 criteria R7 and R9), run on 2026-12-09. Reference: 3D Slicer 5.10.0 (revision 34045) with SlicerNetstim git 4e3d55a, driven by `scripts/warpdrive_reference.py`; ours: the `dbs-localizer` tree of branch `feat/warpdrive-case-c` (tests) and the release `dbsloc` of 2026-12-08 (replay; the refine, export and remap code is unchanged since). Machine: Windows 11, Intel Core Ultra (Arc 140V).*

## Summary

- **R7 passes.** Every WarpDrive tool, driven by synthetic mouse events in Slicer's slice views, gives landmarks that our tools reproduce within 0.01 mm (largest difference 7.2e-3 mm). The correction field fitted from our landmarks is within the R7 bound of WarpDrive's after every step but the last, a smudge whose system has a condition number of 1.9e13; that one is reported under R2's rule for ill-conditioned systems and named in the test.
- **R9 passes.** The same six scripted point corrections per subject, saved by WarpDrive (`LeadDBSCall.applyChanges`) and by `dbsloc norm refine`, give template contact coordinates that agree within 0.036 mm over 152 contacts of the 10 Lead-Tutor subjects (bound 0.05 mm). The Lead-Tutor scores of the two programs pass the D9 rule with WarpDrive as the reference (mean 1.864 mm ours, 1.869 mm WarpDrive; largest per-lead change 0.011 mm).

## R7: the tools (harness case (c))

Case `tools` opens WarpDrive in a hidden main window (owner decision O7) on a 20³ input grid at 2 mm, with *auto update* on, field spacing 2 mm, stiffness 0.1 and 0.25 mm per screen pixel, and sends mouse events to the axial (Red), sagittal (Yellow) and coronal (Green) views. After each step it saves the events with their RAS positions, the source and target lists as WarpDrive holds them and the correction field. Fixture: `tests/fixtures/warpdrive/tools/` (about 0.8 MB); test: `tools_match_warpdrive_effects` in `crates/dbsloc-viz/src/warpdrive_parity_tests.rs`.

The test replays each step alone: it starts from WarpDrive's record and field before the step (so a difference cannot carry over from an earlier step), turns the step's events into a correction with our tool code (`prepare`, `smudge_step`, `ring`, `curve_points`, `resample_count`, `snap_on_graph`), compares the landmarks and then fits the field from our landmarks and from WarpDrive's.

| Step | Tool | View | Landmarks after the step | Largest landmark difference (mm) | Field difference (mm) | Condition number |
|---|---|---|---|---|---|---|
| point_1 | point to point | axial | 1 | 0 | 1.3e-7 | 1.0 |
| Shrink_1 | shrink | axial | 13 | 1.5e-6 | 4.0e-5 | 4.2e5 |
| point_2 | point to point, modifiable corrections | sagittal | 14 | 7.2e-3 | 5.4e-3 | 3.5e5 |
| Expand_1 | expand | coronal | 26 | 1.2e-6 | 7.7e-5 | 3.5e5 |
| drawing_1 | draw to following line | axial | 33 | 6.3e-7 | 5.2e-4 | 1.3e13 |
| to_model | draw to nearest model | axial | 37 | 4.5e-7 | 1.7e-3 | 1.5e13 |
| from_model | draw from nearest model | axial | 41 | 9.2e-7 | 1.2e-2 | 1.5e13 |
| fixed | fixed point from the corrections table | axial | 42 | 0 | 1.6e-2 | 1.5e13 |
| smudge_1 | smudge | axial | 47 | 2.2e-3 | 1.43 (reported only) | 1.9e13 |

Notes:

- Every field difference but the smudge's is within max(R2 bound, 0.01 mm): `from_model` and `fixed` exceed 0.01 mm and stay within the R2 bound for their condition number (2 % of the largest field value). Fitting WarpDrive's own landmarks gives the same differences, so they come from the `float32` reference, not from our landmarks; the exception is `point_2`, whose 5.4e-3 mm follows from its 7.2e-3 mm target difference (WarpDrive's own landmarks: 5.3e-5 mm).
- The smudge (47 landmarks, κ 1.9e13) differs by 1.43 mm on a 7.7 mm field; our field meets its landmarks better (largest residual 3.95 mm against WarpDrive's 4.80 mm), which is the R2 condition for reporting only. `specs/19` §15.2 R2 now names this set (`tools` case, `smudge_1`).
- The shrink / expand ring holds the same 12 points as WarpDrive's, in another order in the axial view: Slicer's axial and sagittal slice frames are left-handed, so WarpDrive's ring runs clockwise on screen there, ours counterclockwise. The test compares landmark sets and names this one step.
- Draw to structure is checked as §4.3 defines it: the line snaps to the structure's contour along its surface. The test uses WarpDrive's own cut mesh (`vtkCutter` and `vtkContourTriangulator` on the model, saved with the step); our view builds the contour from the atlas mask (§4.3), which is not compared here.

## R9: the Lead-Tutor replay

`scripts/warpdrive_reference.py replay` reads the cohort run of 2026-11-14 (wgpu normalization, all 10 subjects) and writes only to a folder outside the repository. Per subject, one at a time:

1. A copy of the subject's derivatives (large files hard-linked, the rest copied); `dbsloc norm export-leaddbs` writes the automatic dense pair. Mapping the native contacts through its inverse reproduces the run's template contacts within 0.033 mm.
2. Six point corrections in template space, seeded per subject: one each near STN and GPi (centroids of the DISTAL Minimal atlas) and the thalamus (a fixed point, RAS ±13, −18, 4 mm) on both sides, target within 2 mm of the site, source 1.1–3.9 mm from the target, radius 10.4–20 mm.
3. WarpDrive: the corrections as markups, `computeWarp` on a 98 × 116 × 94 interaction grid at 2 mm made from the forward field, WarpDrive's own `saveSourceTarget` (its `source.json` / `target.json`), then `LeadDBSCall.applyChanges` (forward and inverse `CompositeToGridTransform`, the anchor image as native reference). Fit 0.5–0.8 s, save 28–36 s.
4. Ours: `dbsloc norm refine` imports the `source.json` / `target.json` WarpDrive saved (§10.3; every subject imported its six corrections), fits, writes the refined composites, re-applies two images and remaps the reconstruction (13.1–14.1 s).
5. The native contacts are mapped through WarpDrive's baked inverse and compared with our refined template contacts (`coords_mm_warped`); both sets of markers are scored against the expert markers with `scripts/leadtutor_cohort.py score` and compared with `compare --from-scores` (D9 rule).

| Quantity over 152 contacts, 10 subjects | Max (mm) | Mean (mm) |
|---|---|---|
| ours (pipeline) against WarpDrive | 0.036 | 0.010 |
| our exported dense pair against WarpDrive | 0.025 | 0.008 |
| WarpDrive's saved inverse against its own correction node | 0.026 | 0.006 |
| contact shift made by the corrections, ours | 2.93 | 1.69 |
| contact shift made by the corrections, WarpDrive | 2.94 | 1.69 |

Scores (mean over 20 leads, expert marker distance): automatic normalization 1.151 mm, ours after the corrections 1.864 mm, WarpDrive after the corrections 1.869 mm. The scripted corrections are arbitrary shifts, so both corrected arms score worse than the automatic one; R9 compares the two programs. D9 with WarpDrive as reference: mean −0.004 mm, largest per-lead change 0.011 mm, worst subject +0.001 mm, PASS. The replay also fails when a subject's contacts did not move by more than 0.1 mm in either program (smallest largest shift of a subject: 1.92 mm).

Likely sources of the remaining difference (largest 0.036 mm), not separated further: WarpDrive bakes the correction from its 2 mm interaction grid onto the native grid (0.026 mm against its own correction node), Slicer reads the automatic pair cubically and we read it linearly (D12), and our refined inverse comes from inverting the fitted field.

## Findings for the harness

- WarpDrive's saved fields carry NIfTI intent `displacement vector` (1006), whose x and y components ITK writes in RAS; our exports carry intent `vector` (1007) in LPS, as ANTs writes them. A reader must flip x and y for intent 1006 (`fastwarp_reg::transform::field_nifti` does). The replay's first run, which did not, showed a 3.9 mm difference that disappeared after the flip.
- `dbsloc norm refine` reads the markups files WarpDrive itself saves (Slicer markups JSON, LPS), which settles the markups layout of §10.3.
- The native reference given to `applyChanges` must be the anchor image the normalization started from (`coregistration/anat/…_desc-precoreg_T1w` in this run), as Lead-DBS passes it.
- A subject needs about 1 GB of free disk space while it runs; the replay stops before a subject when less than 6 GB is free.

## Reproducing

```bash
uv run python scripts/warpdrive_reference.py --cases tools --fixtures
cargo test -p dbsloc-viz --features warp-refine-embed --lib tools_match_warpdrive -- --nocapture
uv run python scripts/warpdrive_reference.py replay --run-root <cohort run> --experts <experts file> --out <folder>
```

The replay writes per subject `replay.json` (corrections, differences, timings), the refinement record and the refined reconstruction, the three score folders and `d9_warpdrive_vs_ours.txt`. It never uploads to Lead-Tutor and writes nothing into the repository.
