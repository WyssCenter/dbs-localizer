# 20 — Lead rotation (roll) detection without training

**Status:** normative draft (2026-12-03, owner request and decisions of the same date, §18); **not implemented** (work package 0, a convention check without code, done 2026-12-03, §10; work package 1, the metal parts in the catalogue, implemented 2026-12-03, §5). When implemented it replaces the estimator of `06` §10.3a–§10.5, extends the statuses and fields of `06` §10.6(c) and closes `06` §10.9; the stage contract of `06` (inputs §10.1, geometry §10.3, writes and template-space construction §10.6(a)(b), kept manual rolls, stage result §10.6(d)) stays in force. Sources: the literature survey of 2026-12-03 (§19); `specs/06`, `09`, `05`, `10`; our code (`crates/dbsloc-reconstruct/src/{orientation,electrode_catalog}.rs`, `crates/dbsloc-pipeline/src/{orientation_stage,methods_text,import,derivatives}.rs`); the Lead-DBS source, read under the owner decision of 2026-12-03 (GPL-3.0-only project; behaviour described in our own words, no code copied): `ea_diode_auto.m`, `ea_diode_main.m`, `ea_diode_medtronic.m`, `ea_diode_darkstar.m` and the lead meshes `templates/electrode_models/Medtronic_B33005/`; the Lead-Tutor cohort result of `06` §10.8; the CT headers and sidecars of the open-DBS copy (§16.3).
**Depends on:** `00` (stages §5.2, methods text §5.3, locks §6), `01` (raw post-op CT and its sidecar, names §7a), `03` (CT → anchor transform), `05` (reconstruction file §8, manual correction §9a), `06` (stage contract, conventions §3), `08` §11.1.6 (*Refine localization* view), `09` (electrode catalogue, level depths §10.1, segment azimuths §10.2), `12` (roll convention §11.5).

---

## 1. Purpose and scope

Directional DBS leads have segmented contact levels; their clinical use needs the **roll**, the rotation of the lead about its own axis. The `orientation` stage estimates it from the post-operative CT. This spec defines a new estimator that

- needs **no training data**: every parameter comes from lead geometry (the electrode catalogue), from scan physics, or from a calibration on the roll-independent parts of the same lead in the same scan (owner decision Q1, §18);
- supports **Medtronic SenSight B33005 / B33015** (first priority, Q2) and improves **Boston Scientific and Abbott** directional leads (second priority) by fusing the marker over all slices and adding the segment-level cue;
- returns a **roll likelihood** over 0–360°, with an interval, competing candidates and an explicit **"insufficient signal"** result instead of a confident wrong answer.

It is delivered in two layers that share one calibration and one output format: the **cue layer** (method `roll_fusion_v1`, §7), which matches angular intensity profiles and centres of mass against templates computed from a small physical slice model, and the **model fit** (method `roll_model_v1`, §8), which fits a 3-D forward model of the lead's metal to the raw CT voxels. The current method `diode_marker_v1` (`06` §10.4–§10.5) stays selectable for comparison and reproduction.

Out of scope: post-op MRI (the stage still skips it, `06` §10.1), 2-D X-ray and 3-D rotational fluoroscopy, machine-learning methods, Aleva directSTIM (no marker geometry, `09` §2.2), SenSight "M" variants with two extra bilateral hemisphere markers: they report `unsupported_model` for the roll until their marker geometry is measured (decision Q9, §18).

---

## 2. Current state and gaps

Method `diode_marker_v1` (`06` §10): axis refit, second angular harmonic of the CT around the lead in the single axial slice with the largest amplitude, half-plane choice by the centre of mass of voxels ≥ 2000 HU in one plane. Lead-Tutor result of 2026-11-14 (`06` §10.8), Lead-Tutor's metric `M_LT` (§16.2): Boston Scientific Vercise Directed, 10 leads, mean rotation error 13.3°; Abbott Directed 6172, 2 leads, mean 15.7°; Medtronic B33005, 6 leads, not oriented (`unsupported_model`). For scale: two Lead-Tutor experts agree to 4.7° on average and non-experts reach 20.3° (Madan et al., 2025).

| # | Gap | Consequence |
|---|---|---|
| G1 | Marker only; no cue from the segmented levels | The segment gaps are the most precise orientation feature on fluoroscopy (limits of agreement ±2.4° against ±9.4° for the marker alone, Reinacher et al., 2017) and DiODe uses them (Hellerbach et al., 2018) |
| G2 | One "best" slice, fixed radii, no fusion over slices | With 1 mm slices only 2–4 slices see a 3 mm marker; the result jumps with the slice phase |
| G3 | The second harmonic picks up any two-fold pattern, also the streaks of the other lead (dark band along the line joining the leads) and of bone | Systematic bias toward the inter-lead axis, strongest for small markers |
| G4 | Lead obliquity handled only by projecting directions along the lead | Error grows with the polar angle |
| G5 | Hard 2000 HU threshold for the centre of mass, one plane | Fragile for small markers and for kernels or HU scales that change blooming |
| G6 | No confidence model: `resolved` only needs the centre of mass within 60° of a candidate | A 3° answer and a 40° guess look the same |
| G7 | No SenSight support (`06` §10.9) | 6 of the 18 directional Lead-Tutor leads unscored |
| G8 | Scan physics (slice thickness, kernel, tilt) unknown and unused | Fixed parameters are miscalibrated on some scanners; one Lead-Tutor Abbott CT has 1.256 mm spacing and a 5.5° oblique slice normal |
| G9 | The native azimuth is reused in template axes without the warp's rotation about the vertical (`06` §10.6(b), as in Lead-DBS) | If the experts' convention differs, part of the 13° is bookkeeping, not detection: checked first, work package 0 (§10). Checked 2026-12-03: no bookkeeping error, convention kept (§10, outcome) |
| G10 | Marker geometry taken from Lead-DBS meshes, not checked against the manufacturers' drawings | Sets a floor on accuracy for any method |

---

## 3. Conventions and terms

- Side keys, `head`, `tail`, `u = unit(tail − head)` (proximal), the `y` marker toward **segment A**, `x = y × u` and the reported **roll** `roll_deg` (horizontal azimuth of `y` in anchor-native RAS, 0° anterior, positive toward −x, range (−180°, 180°]): `06` §3 and §10.6, unchanged.
- **CT world** is the RAS mm frame of the raw CT affine. `e1`, `e2` = unit first and second columns of the voxel → world affine, `n = unit(e1 × e2)` the **slice-plane normal**, `e3` = unit third column (stacking direction). **Gantry tilt** = angle between `e3` and `n` (0 for an affine without shear). **Slice spacing** `Δz = |col3 · n|` (col3 = third column, not normalised). (`06` §10.3 used `e3` as the slice normal; the two agree without shear.)
- **Polar angle** `α = acos(|u · n|)`.
- **Lead frame.** `a0 = unit(A − (A·u)u)` with `A = (0, 1, 0)` (CT world anterior); when that projection is shorter than 1e-6, `A = (1, 0, 0)`. `b0 = u × a0`. A **lead-frame angle** `ω` denotes the direction `w(ω) = cos ω·a0 + sin ω·b0` (positive about `+u` by the right-hand rule).
- **Internal roll** `θ`: segment A points along `w(θ)`. A part at **model azimuth** `φ` (`09` §10.2: from model +x, counter-clockwise seen from the proximal end, A at 90°) points along `w(θ + φ − 90°)`. For a vertical lead and a CT → anchor transform without rotation, `θ` equals `roll_deg`; in general `roll_deg` is obtained from `y = w(θ)` by the mapping of `06` §10.6(a) and §10.6(c). The mapping is continuous and monotone in `θ`, so intervals and candidates map one to one.
- **Axial coordinate** `s`: distance along `u` from the reconstructed `head`. A part at distance `z` from the tip apex (catalogue convention, `09` §2.2) lies at `s = z − z_1 + δz`, with `z_1` the apex-to-first-level distance (`09` §10.1) and `δz` the **axial shift** of the lead model against the reconstruction, estimated in §6 K2.
- **Roll-invariant part**: a metal part whose angular extent is a full circle at every `z` (tip contact, ring contact, shaft). **Directional part**: segment, marker, marker piece.
- **Roll-free slice**: a native CT slice whose slab (centre ± 2·σ_s along the lead, §6 K2) meets no directional part.
- Angles in degrees unless a formula needs radians; circular differences are taken in (−180°, 180°].

---

## 4. Inputs

| Input | Source | Required |
|---|---|---|
| Reconstruction file, electrode model per side, raw CT, CT → anchor transform, `overwrite_approved` | as `06` §2 and §10.1 | yes |
| Metal-part geometry of the model | catalogue (§5), embedded in `electrode_catalog.rs` | yes for `roll_fusion_v1` / `roll_model_v1`; a model without it is `unsupported_model` for those methods |
| CT sidecar | the JSON file with the stem of `postop_ct_raw` beside it (written by the import from the dcm2niix output, `01`, `import.rs`) | no |
| Run option `orientation_method` | §12 | no (default `auto`) |

**Scan metadata (owner decision Q4).** From the sidecar, when present, the stage reads `SliceThickness`, `SpacingBetweenSlices`, `ConvolutionKernel`, `Manufacturer`, `ManufacturersModelName`, `SeriesDescription`, `ImageType` and `GantryDetectorTilt`. Uses:

- `SliceThickness` sets the prior of the slice profile (§6 K2): FWHM = `SliceThickness` along `n`, Gaussian approximation `σ_n = SliceThickness / 2.355`, prior standard deviation 15 % of `σ_n`. Without it the prior is `σ_n = Δz / 2.355` with 50 %.
- Gantry tilt is taken from the affine (§3). A sidecar `GantryDetectorTilt` that differs from it by more than 1° adds the method-log note `tilt_mismatch`; the affine wins.
- Metal artefact reduction: when `ConvolutionKernel`, `SeriesDescription` or `ImageType` contains one of the tokens `iMAR`, `O-MAR`, `OMAR`, `SEMAR`, `SMART MAR`, `SmartMAR` or the word `MAR` (case-insensitive, whole token), the flag `mar_suspected` is set. The estimate still runs; the null test (§9) guards the result.
- `ImageType` containing `DERIVED`, `MPR` or `REFORMATTED` adds the flag `reformatted_series` (slices may not be native reconstruction planes, so the slice model of §7.2 is an approximation).
- All values read, and "none" when no sidecar exists, go to the method log (§11.2). A sidecar that cannot be parsed is a warning (§13), never an error.

---

## 5. Lead model: metal parts in the catalogue

Each directional model gets a list of **metal parts** in its catalogue row (`09` §2), emitted into `electrode_geometry.json` (schema 4) by `scripts/emit_electrode_geometry.py` and embedded in `electrode_catalog.rs` (`ElectrodeGeometry::metal_parts()`), with the drift test of the embedded geometry (`tests/test_electrode_geometry_export.py`, `09` §2 data flow) extended to it. **Implemented 2026-12-03 (WP1).** The measured numbers live in the catalogue source `scripts/data/electrode_metal_parts.json`; `scripts/emit_electrode_catalogue.py` copies each model's entry into the `metal` field of its catalogue row (and fails unless exactly the directional models have one), `dbsloc/electrodes/layout.py` builds the list (`ElectrodeLayout.metal_parts`), and the list holds the contacts in contact order, then the marker parts distal to proximal, then the shaft.

| Field | Meaning |
|---|---|
| `kind` | `tip`, `ring`, `segment`, `marker`, `marker_piece`, `shaft` |
| `z0_mm`, `z1_mm` | axial range, distance from the tip apex, `z0 < z1` |
| `r_in_mm`, `r_out_mm` | radial range from the lead axis |
| `arc0_deg`, `arc1_deg` | angular interval `[start, end]` in model azimuth (counter-clockwise from start to end) at `z0` and at `z1`; each end varies linearly in `z` between them; `[0, 360]` = full circle. `arc0` starts in `[0°, 360°)`, the end may exceed 360° (a segment at 330° is `[285, 375]`), the start of `arc1` lies within 180° of the start of `arc0`, and each width lies in `[0°, 360°]` |
| `knots` | optional: `[z_mm, start_deg, end_deg]` knots of a piecewise-linear interval (3 or more, depths increasing, the first `(z0, arc0)`, the last `(z1, arc1)`, each start within 180° of the start of `arc0`); between knots both ends vary linearly in `z`. Without `knots` the interval is linear between `arc0` and `arc1`; constant-arc parts have none. Used for the curved slanted edges of the SenSight marker pieces |
| `material` | `ptir` (platinum–iridium contacts and markers) or `conductor` (inner wires, weak) |
| `source` | provenance: catalogue rule, mesh file and its SHA-256, or manufacturer document |

`electrode_catalog.rs` `parse_catalog` rejects a part with a non-finite value, `z0 ≥ z1`, `r_in ≥ r_out` or `r_in < 0`, an arc or knot list outside the rules above, or a `shaft` that is not `conductor` (or a `conductor` that is not the shaft), and a directional model without parts; `MetalPart::arc_at(z)` gives the interval at a depth (between the knots when there are any), `MetalPart::is_full_circle()` marks a roll-invariant part (§3).

Rules:

- **Contacts** follow the catalogue: level depths `09` §10.1, contact length (tip length for a tip contact, which spans `0 … tip_length` from the apex), `segment_arc_deg` centred on the segment azimuths of `09` §10.2 (counter-clockwise or clockwise order per family), full circle for rings and tip contacts. Radii: `r_out` = half the manufacturer's lead diameter (for SenSight 0.68 mm from the manufacturer's lead diameter of 1.36 mm in the SenSight B33005 / B33015 implant manual (2021), while the catalogue keeps 1.3 mm for Lead-DBS parity, `09` §2.2; decision Q10; for the other models the catalogue `lead_diameter`); `r_in` measured in WP1 on the Lead-DBS contact meshes (table below; the same value on every contact of a model within 0.01 mm, checked by the script).
- **Shaft**: one `conductor` part, full circle, `r ∈ [0.20, 0.40]` mm (provisional), from the proximal edge of the most proximal level to 25 mm from the apex. Its amplitude is a calibration nuisance (§6 K2), so only its position matters.
- **Markers** are measured in WP1 by a development script, `scripts/measure_marker_geometry.py` (not shipped; reads a Lead-DBS installation folder given by `--leaddbs <dir>`; writes the numbers into the catalogue source with the mesh file name and SHA-256 as `source`), binning the outer surface of each marker mesh at 1° and 0.05 mm, and checked against the figures of the manufacturers' implant manuals. The meshes read are the TetGen files of Lead-DBS's `templates/electrode_models/<Model>/Contacts/` (`conN.1.node` vertex list, `conN.1.face` surface triangles, `conN.1.ele` tetrahedra; `conN.smesh` input surface), one set per contact or marker piece (for B33005 the marker pieces are `con9` and `con10`). Measuring dimensions from these files is allowed (they are facts about the lead; Lead-DBS is GPL-3.0 and so is this project): only numbers go into the catalogue, no mesh file or part of one is copied or bundled. Per 0.05 mm bin the occupied angular interval is the complement of the largest empty run; consecutive full-circle bins and consecutive partial bins form one part each, section boundaries lie on bin edges. Each 0.05 mm row is read at its bin centre from a slab 0.01 mm thick (the union over a whole bin would shift a slanted edge by half a bin). A partial part is piecewise linear in `z`: its end intervals are read from slabs just inside `z0` and `z1`, and while the model misses a row by more than 1° RMS or 2° at most (both ends of every row), the worst row becomes a knot, up to 9 knots; a part that needs more than its two ends gets `knots`. Radii are the extreme vertex radii, rounded to 0.005 mm, depths to 0.05 mm and angles to 1°. The source file records per marker part the error of its model over its rows (`fit_rms_deg`, `fit_max_deg`; not carried into `electrode_geometry.json`), and the script fails when the RMS error exceeds 1.5° or the largest error 3°. For a model with a manufacturer's outer diameter (SenSight) every part, marker pieces included, gets half of it as `r_out` (Q10, §18). A band-shaped marker whose mesh is a full ring, a window and a full ring therefore gives three `marker` parts; only the middle one is directional.

Measured on Lead-DBS's meshes on 2026-12-03 (all distances from the tip apex, mm; `r` = radial range):

| Model | Contact `r_in` | Marker parts |
|---|---|---|
| Medtronic B33005 | 0.40 (`r_out` 0.68) | two `marker_piece` parts, `r` 0.40–0.68 (mesh outer radius 0.65), slanted edges curved and given as 6 knots each (model error 0.31° / 0.26° RMS, 1.60° / 0.86° at most): **distal** `z = 12.0–14.3`, fixed end edge 255°, start 165° at 12.0, 185° at 12.825, 209° at 13.625, 223° at 13.975, 235° at 14.175, 249° at 14.3 (the wide end covers segment B's arc, `[165°, 255°]`); **proximal** `z = 14.5–16.8`, fixed start edge 45°, end 49° at 14.5, 59° at 14.575, 75° at 14.825, 91° at 15.225, 111° at 15.875, 134° at 16.8 (the wide end covers segment A's arc to within 1°) |
| Medtronic B33015 | 0.40 (`r_out` 0.68) | as B33005 shifted by +3.0 mm: distal `z = 15.0–17.3`, proximal `z = 17.5–19.8`, same end arcs and radii; the interior knots come from the B33015 mesh and differ from B33005's by sampling (one knot at 14.175 + 3 vs 17.225 mm, angles within 4°) (confirmed on the B33015 mesh; closes the B33015 item of `06` §10.9) |
| Boston Scientific Vercise Directed | 0.30; tip contact `r_in` 0 (solid) | `r` 0.30–0.65: full ring 9.5–10.0, window part 10.0–12.0 with arc `[14°, 166°]` (152°, centred on segment A), full ring 12.0–12.5 |
| Boston Scientific Cartesia HX | 0.325 | `r` 0.325–0.65: full ring 18.5–18.7, window part 18.7–21.3 with arc `[29°, 151°]` (122°, centred on A), full ring 21.3–21.5 |
| Boston Scientific Cartesia X | 0.325 | as Cartesia HX at 14.5–14.7, 14.7–17.3, 17.3–17.5 |
| Abbott Directed 6172 | 0.295 | `r` 0.295–0.635: full ring 10.0–10.25, window part 10.25–11.25 with arc `[14°, 166°]` (152°, centred on A), full ring 11.25–11.5 |
| Abbott Directed 6173 | 0.295 | as 6172 shifted by +3.0 mm (13.0–13.25, 13.25–14.25, 14.25–14.5) |
| Aleva directSTIM Directed | 0.57 | none (no marker mesh; contacts and shaft only). Known mesh offsets, not adopted (contacts follow the catalogue): Lead-DBS's segment meshes lie 0.031 mm more distal (`09` §7.13), their vertex centroids 4–5° clockwise of the catalogue azimuths, and their outer arcs are 75° wide against the catalogue's 85° |

Every marker spans `markerpos ± markerlen / 2` of the catalogue. Checks against the manufacturers' documents: the SenSight implant manual's statements quoted here (proximal marker aligned with segments 1a / 2a, distal with 1b / 2b) agree with the wide ends above; the manual's figures themselves were not available to WP1 (no local copy), so piece lengths and angles are not checked against them yet. Hunsche et al. (2024) describe the pieces' streaks as 120° apart: the wide ends sit on segments B and A (centres 210° and 89.5°, 120° apart), the fixed edges 150° (or 210°) apart. The SenSight marker pieces are wedge-shaped in the mesh: the inner surface covers only part of the piece's length, so the constant wall `[r_in, r_out]` of the model overstates the metal toward the narrow end; the simple model is kept for now. The band markers' window widths (152° / 122°) differ from the 140° of the `06` §10.7 phantom.

The geometry is data: a correction found later (for example from a photon-counting or micro-CT image) changes the catalogue, not the code.

---

## 6. Per-scan calibration (roll-independent)

All steps work on the CT region of `06` §10.1 (unchanged crop rule) in CT world, per side. Sampling is trilinear and clamped as in `06` §10.1. **Censoring**: a CT sample ≥ `HU_max − 1` (`HU_max` = 3071, or the largest value in the region when that is higher, for extended-scale scanners) is censored: in a least-squares fit it contributes a residual only when the prediction is below it.

**K1 Axis.** `06` §10.3a, with one change: slices whose intersection with the line lies within the axial range of a marker part extended by 0.5 mm on each side are left out (the marker's off-axis metal pulls the centroid by up to about 0.16 mm). Segment levels stay in (three equal segments have their centroid on the axis).

**K2 Axial profile: shift and axial blur.** Along the refitted axis, for `s` from `−z_1 − 2` mm to the proximal end of the last marker part + 2 mm in 0.1 mm steps: `a(s)` = mean CT value over a disk of radius `r_out + 0.5` mm perpendicular to `u` at `h + s·u` (grid 0.1 mm). The disk mean is roll-invariant for **every** part, because the metal cross-section area at a given depth does not depend on the roll. Model: `a(s) = b + c·(G_σa ∗ m)(s − δz) + d·(G_σa ∗ k)(s − δz)`, where `m(z)` is the `ptir` cross-section area at apex distance `z + z_1` divided by the disk area (a dimensionless metal fraction), `k(z)` the same for `conductor` parts, so that `b` and `c` are in HU (`c` is the CT value above `b` of a voxel completely filled with platinum–iridium, before clamping), `G_σa` a Gaussian of standard deviation `σa`. Fit by a grid over `δz ∈ [−1.5, 1.5]` mm (0.05 mm) and `σa ∈ [0.15, 1.5]` mm (0.05 mm), with `b, c, d` solved by non-negative least squares (censoring as above) at each grid point; quadratic refinement around the best grid point. `σ_δz` = Laplace standard deviation from the curvature of the residual sum of squares, scaled by the residual variance. Result: `δz`, `σ_δz`, `σa`, `b`, `c`. The effective slice profile along the lead is related by `σa² = (σ_n·cos α)² + (σ_xy·sin α)²` (with `σ_xy` from K3); `σ_n` is solved from it, combined with the sidecar prior of §4 by inverse-variance weighting, and floored at 0.15 mm. `σ_s = σa` is the slab half-width unit used in §3.

**K3 In-plane blur.** On native slices that cut a ring or tip contact within its middle third (axially), the radial profile around the intersection point: the mean over ω (1° steps) of the CT at `c_k + ρ·P(w(ω))` for `ρ = 0 … 4` mm in 0.05 mm, with the projection `P(w) = w − u·(w·n)/(u·n)` (the in-slice point whose projection along `u` onto the plane ⟂ `u` has radius ρ). Model: a ring annulus `[r_in, r_out]` convolved with an isotropic Gaussian `σ_xy`, plus baseline and scale, censored; grid over `σ_xy ∈ [0.15, 1.5]` mm (0.025 mm), median over the slices used. Fewer than 2 such slices: `σ_xy = 0.85 × in-plane pixel size` and the flag `calibration_limited`.

**K4 Foreign metal.** Per native slice in the region: voxels ≥ 2000 HU whose in-plane distance from this lead's axis point `c_k` is more than `r_out + 3` mm and less than 40 mm form the **foreign-metal mask** `F_k` (the other lead, extension wires, clips). Foreign metal is modelled in one place only, inside the slice model (§7.2 step 2), as fixed metal of unit density per voxel; it never depends on `θ`, and it is not subtracted anywhere else. Its streaks and their non-linear interaction with this lead's metal (the dark band along the line joining two leads, G3) are therefore part of every template.

**K5 Noise and environment.** On every roll-free slice `k` and for each profile band `β` of §7.1: the observed harmonics `Z_kβh`, `h = 1 … 8` (§7.3), and the templates `T^S_kβh`, `T^M_kβh` of the slice model (§7.2; on a roll-free slice they do not depend on `θ` and contain the foreign-metal streaks). Per band and harmonic the observed harmonics are fitted jointly by `A_S·T^S_kβh + A_M·T^M_kβh` (amplitudes `≥ 0`, shared by all roll-free slices of the lead, the same parameterisation as the cues) plus a straight line in `s` (the slowly varying environment that the slice model does not contain: bone, tilt, beam hardening). The line is subtracted at every slice before the cues; the amplitudes are only a check (method log). The residual variance per real component gives `σ²_βh`, floored at `(0.5 HU)²`. With fewer than 3 roll-free slices the line is replaced by a constant, and with none `σ²_βh` is taken from the profile at `ρ = 8–10` mm on the cue slices; flag `calibration_limited`.

Every calibration value goes to the method log. Nothing in K1–K5 depends on `θ`, and nothing is learned from other scans.

---

## 7. Cue layer (method `roll_fusion_v1`)

### 7.1 Sampling in the lead frame

A **profile** of slice `k` and band `β` is `P_kβ(ω_j) = mean over ρ ∈ β of CT(c_k + ρ·P(w(ω_j)))`, `ω_j = j°`, `j = 0 … 359`, with `c_k` the intersection of slice `k` with the refitted axis and `P` the projection of K3. Bands: **near** `ρ ∈ [r_out + 0.6, 2.5]` mm and **far** `ρ ∈ [2.5, 6.0]` mm, 0.25 mm steps. Slices whose `c_k` lies outside the volume or within 6 mm of its in-plane border are skipped.

### 7.2 Slice model (templates)

For a native slice `k`, pose (refitted axis, `δz`, `θ`) and calibration (`σ_xy`, `σ_n`), the slice model computes the lead's metal on a local grid in the slice plane (24 × 24 mm centred on `c_k`, 0.1 mm) and the foreign metal `F_k` (up to 40 mm away, K4) at the CT's own pixels:

1. **Metal fraction** `μ(x)`: the slab average of the metal occupancy of the lead parts (`ptir` = 1, `conductor` = 0.1), with 9 Gauss–Hermite points along `n` over the Gaussian slice profile `σ_n`; each point is mapped to the lead frame (`s`, radius, ω) and tested against the parts (§5). Foreign metal: each voxel of `F_k` counts as a square of its pixel size with value 1.
2. **Sinogram** `p(ψ, t)`: parallel-beam line integrals of all metal (the lead's grid and the voxels of `F_k`) over 360 view angles `ψ ∈ [0°, 180°)` and detector bins of 0.1 mm spanning both (path length in mm). The sinogram is linear in the metal, so the `F_k` part is computed once per slice and added for every `θ`.
3. **Measurement non-linearity** `q = p_sat·(1 − exp(−p / p_sat)) − p`: a one-parameter stand-in for beam hardening and photon starvation, the mechanism of metal streaks (De Man et al., 1999).
4. **Streak image** `S = FBP(q)`: filtered back projection with a ramp filter multiplied by the Gaussian transfer function of `σ_xy`, evaluated only where it is needed: at the sample points of §7.1 (and, in the model fit, at the voxels of its region, §8). Streaks of the other lead that reach this lead are therefore modelled however far away it lies within the 40 mm of K4.
5. **Blurred metal** `M = G_σxy ∗ μ`.

Templates: `T^S_kβ(ω; θ)` and `T^M_kβ(ω; θ)` are `S` and `M` sampled at the points of §7.1, and `T^S_kβh`, `T^M_kβh` their harmonics. They are computed exactly for `θ` on a 10° grid `θ_g`; for any other `θ` the template of the nearest grid value is rotated analytically, `T_h(θ) = T_h(θ_g)·exp(−i·h·(θ − θ_g))` (a profile shifted by `Δθ` in `ω` has its harmonic `h` multiplied by `exp(−i·h·Δθ)`), never interpolated between grid values (linear interpolation of complex coefficients shrinks and biases the high harmonics, `h` = 6–8). The rotation is exact for a lead perpendicular to the slices without foreign metal; otherwise its error is bounded by the change of the model over 5° of `θ`, which the unit tests of §16.4 check against an exact computation (difference of the best `θ` ≤ 0.2° on the `quick` set). This is the detector's own model and stays simple on purpose; the test simulator (§15) is a different, richer program.

### 7.3 Profile cue

For a set `K` of slices (a cue), the observed harmonics after the environment (K5) are `Z_kβh`, `h = 1 … 8` (`Z_h = (2/360)·Σ_j P(ω_j)·exp(−i·h·ω_j)`), whitened by `σ_βh`. With two non-negative amplitudes `A_S, A_M` shared by all slices of the cue:

`ℓ(θ) = ½·[R_0 − min over A_S, A_M ≥ 0 of R(θ, A_S, A_M)]`, `R(θ, A_S, A_M) = Σ_k Σ_β Σ_h |Z_kβh − A_S·T^S_kβh(θ) − A_M·T^M_kβh(θ)|² / σ²_βh`, `R_0 = R(θ, 0, 0)`,

solved in closed form per `θ` (two-variable non-negative least squares). `ℓ ≥ 0`; `ℓ = 0` is "no evidence". Slices enter with the weight their template gives them, which is the fusion over slices (G2); the foreign-metal streaks are in the templates (G3); obliquity is in the templates (G4). `dof` of the cue = number of real whitened values − 2. **Overdispersion** `τ = max(1, R(θ̂, Â_S, Â_M) / dof)` at the cue's own best `θ̂`; the cue contributes `ℓ(θ) / τ`.

### 7.4 Centre-of-mass cue

Planes perpendicular to `u` at `s` every 0.2 mm over a marker part's axial range (after `δz`), grid ±3 mm at 0.1 mm. Soft weights `w = clamp((I − τ_lo) / (τ_hi − τ_lo), 0, 1)`, `τ_lo = b + 0.4·c'`, `τ_hi = b + 0.8·c'`, `c' = min(c, HU_max − b)` (K2). Per plane `i` the weighted centroid offset `v_i` (⟂ `u`) minus the mean offset `v_ref` of the same computation on planes through roll-invariant parts (axis residual). Prediction `μ_i(θ)`: the same computation on the rendered model (metal occupancy blurred by `σ_xy` in the plane and `σa` along `u`, scaled by `c`, plus `b`, clamped at `HU_max`); because the planes are perpendicular to `u` it is computed once at `θ = 0` and rotated by `θ`. Noise `σ_v` = standard deviation per component of the offsets on the roll-invariant planes, floored at 0.01 mm. Neighbouring planes are correlated, so the weight is `N_eff / N` with `N_eff = max(1, span / (2.5·σa))`:

`ℓ_COM(θ) = (N_eff / N)·Σ_i [|v_i|² − |v_i − μ_i(θ)|²] / (2·σ_v²)` (relative to a prediction of zero offset).

Overdispersion as in §7.3 with `dof = 2N_eff − 1`.

### 7.5 Cues per family

**Boston Scientific, Abbott** (`δz` fixed at K2):

| Cue | Slices / planes | Information |
|---|---|---|
| `marker_profile` | slices whose slab (centre ± 2σ_s) meets the marker | axis of the marker, mainly harmonic 2 (period 180°) |
| `segment_profile` | slices whose slab meets a segmented level | segment "star": harmonics 3 and 6 (periods 120° and 60°); with harmonic 3 it alone separates θ from θ ± 120°, and combined with the 180° marker axis it leaves one solution |
| `marker_com` | planes through the marker | half-plane of the marker (period 360°); the primary resolver of the 180° ambiguity (Dembek et al., 2021; Kurtev-Rittstieg et al., 2020) |

**Medtronic SenSight B33005 / B33015** (joint roll and axial fit): the cues are `piece_profile_distal`, `piece_profile_proximal` (slices meeting each piece), `piece_com_distal`, `piece_com_proximal` (planes through each piece) and `segment_profile` (the two segmented levels: the second and third levels from the distal end, 0-based level indices 1 and 2 of `09` §10.1). Because a piece's arc moves along `z` (about 35° over the distal piece), a 0.5 mm axial error biases a single-slice direction by about 8°, so `δz` is estimated jointly: `L(θ, δz)` is computed on the grid `δz ∈ δz_K2 ± max(3σ_δz, 0.3)` mm in 0.05 mm steps, and

`L(θ) = log Σ_δz exp(L(θ, δz) + log N(δz; δz_K2, max(σ_δz, 0.1)²))` (marginalised; `δz` at the maximum is reported).

The axis-parallel fixed edge of each triangle, which gives a sharp, z-invariant streak (Hunsche et al., 2024), is part of the piece templates; no separate edge cue. **Piece consistency**: the per-piece likelihoods (profile + centre of mass of that piece, at the reported `δz`) each give a direction; their difference must lie within ±25° of the difference predicted by the part model at that `δz` (about 120°), else flag `marker_pieces_inconsistent`. Lead-DBS's SenSight method (`ea_diode_medtronic.m`) takes, per piece, the plane with the largest centre-of-mass distance from the axis and averages the two directions minus 60°, with a plausibility window of 100–140°; it is not validated in the literature, and our joint model replaces the "largest distance" choice by the axial fit.

### 7.6 Fusion

**Dependence between cues.** Cues that read the same axial block of the CT are not independent: `marker_profile` and `marker_com` (Boston / Abbott) and, per SenSight piece, `piece_profile_*` and `piece_com_*` form one **block** each; `segment_profile` is its own block (other slices). A block's log-likelihood is `ℓ_block(θ) = (ℓ_a(θ)/τ_a + ℓ_b(θ)/τ_b) / (1 + r̂)`, where `r̂ ∈ [0, 1]` is the dependence of the two cues under noise, measured on roll-free blocks of the same axial length: for each such block `j` and each of 36 directions `d` (10° steps), `g_jd` = the profile cue's own whitened statistic for roll `d`, `Σ_k Σ_β Σ_{h=1,2} Re(Z_kβh·conj(T^S_kβh(d))) / σ²_βh` (harmonics 1 and 2, those that carry the marker's information, with the marker templates at roll `d`), and `v_jd` = the centre-of-mass offset along the marker direction at roll `d` (both noise only, since the block is roll-free); `r̂ = max(0, Σ g_jd·v_jd / sqrt(Σ g_jd² · Σ v_jd²))`. With fewer than 4 roll-free blocks, `r̂ = 1` (fully dependent, the conservative choice).

`L(θ) = Σ_blocks ℓ_block(θ) / T` (for SenSight after the marginalisation), with a global temperature `T ≥ 1` (default 1). If the interval check S4 (§16.4) fails on the synthetic development set, `T` is raised to the smallest value that passes it, separately per family; `T` is a constant of §9 and never set on Lead-Tutor. The **signal of a cue** is `2·max ℓ_c / τ_c`. **Cue disagreement**: a cue with signal ≥ 9 whose own normalised likelihood `exp(ℓ_c / τ_c)` puts less than 1 % of its mass within ±20° (taken modulo the cue's period: 180° for `marker_profile`, 120° for `segment_profile`, 360° otherwise) of the fused best roll sets the flag `cue_disagreement`. No weights are fitted: each term is a calibrated log-likelihood.

---

## 8. Model fit (method `roll_model_v1`)

A forward model of the whole lead in the native voxel grid, fitted to the raw CT (Hunsche et al., 2025, fit a grey-value lead model to photon-counting CT; this generalises the idea to conventional CT with a streak model).

**Prediction.** For voxel `v` in native slice `k`: `I(v) = b_k + s·M(v) + κ·S_k(v)`, clamped at `HU_max`. `M(v)` is the metal fraction of the parts at pose `Π = (θ, δz, ε1, ε2, η1, η2)` (roll, axial shift, lateral offsets ⟂ `u`, two small axis tilts), integrated over the voxel's in-plane Gaussian `σ_xy` and slice profile `σ_n` by supersampling (0.05 mm in the lead frame); `S_k` is the streak image of §7.2 (this lead's parts and `F_k`) evaluated at the voxels of the region. `b_k` (per slice), `s` and `κ` are linear and solved in closed form at each evaluation; `σ_xy`, `σ_n` come from §6 and `p_sat` from the constants of §9, all frozen.

**Region.** Voxels whose centre lies within 6 mm of the axis, for `s` from `−z_1 − 1` mm to the end of the last marker part + 2 mm.

**Cost.** `C(Π) = Σ_v ρ_H((I_obs(v) − I(v)) / σ_noise)` with the Huber function `ρ_H` (threshold 2), censored samples as in §6, `σ_noise` = robust standard deviation of the CT in the background shell `ρ ∈ [8, 10]` mm on roll-free slices.

**Search.** `θ` on a 2° grid, for each value the other pose parameters optimised locally (bounded: `|δz − δz_K2| ≤ 1` mm, `|ε| ≤ 0.5` mm, `|η| ≤ 3°`) by Gauss–Newton with continuation from the neighbouring `θ`; then the best three local minima refined at 0.25°. Start values from the cue layer when it ran.

**Profile likelihood.** `L_B(θ) = −(C*(θ) − C*_min) / (2·τ_B·λ)`, `C*(θ)` = minimum over the other parameters. `λ = max(1, 2π·σ_xy² / (pixel area)) · max(1, 2.355·σ_n / Δz)` corrects for correlated noise (voxels per resolution element); `τ_B = max(1, 2·C*_min / N_eff,vox)` is the overdispersion, `N_eff,vox = N_vox / λ`.

**Null model.** The same fit with every directional part replaced by a full ring of equal metal volume (no `θ`); `2ΔL_B = (C_null − C*_min) / (τ_B·λ)` is the signal of §9.

**Cross-check.** When the cue layer ran and is not `low_signal`, and its best roll differs from the model fit's by more than max(15°, 3 × the larger of the two 68 % half-widths), the flag `cue_disagreement` is set and the cue layer's best roll is added as a candidate.

**Non-convergence.** If the local optimiser fails at the best `θ` (no decrease in 50 iterations or a bound active on `δz`), the flag `model_fit_unconverged` is set and the cue-layer result is reported: `method` = `roll_fusion_v1` (used), `method_requested` = `roll_model_v1` (§11.1). The lock compares the requested method, so the fallback does not make every later run re-estimate (§12).

---

## 9. Likelihood, candidates, interval and status

Both layers end with a log-likelihood `L(θ)` on the 1° grid of `θ ∈ [0, 360)` (flat prior over roll; leads are often far from their intended roll, Dembek et al., 2019).

- **Posterior** `p(θ) ∝ exp(L(θ) − max L)`, normalised over the grid.
- **Best roll** `θ̂`: the grid maximum, refined by a parabola through it and its two neighbours.
- **Modes**: local maxima of `L` on the circular grid. Two maxima are merged when they are less than 15° apart or the lowest `L` between them is within 1.0 of the lower maximum. Each grid point belongs to the mode its steepest ascent reaches; the **mass** of a mode is the sum of `p` over its points. **Candidates** = modes with mass ≥ 0.01, at most 4, ordered by mass.
- **Per-mode intervals**: for each candidate, the posterior restricted to its own points and renormalised; its 68 % and 95 % intervals are the shortest circular arcs within the mode containing its best point with conditional mass ≥ 0.68 and ≥ 0.95, widths `width68_i`, `width95_i`. The reported `interval68_deg` / `interval95_deg` are those of the top candidate (written roll). Mode mass and mode width are separate quantities: mass says which candidate, width says how precisely.
- **Signal** `2ΔL = 2·(max L − L_null)`, with `L_null = 0` in the cue layer (all amplitudes zero) and the null model of §8 in the model fit.

**Status** (replaces the `resolved` / `ambiguous` rule of `06` §10.5 for the new methods):

| Status | Condition | Markers written |
|---|---|---|
| `low_signal` | `2ΔL < Λ_min`, or no candidate with mass ≥ 0.05 has `width95_i ≤ 60°` (the image does not localise any roll) | none: the side keeps the `x` / `y` markers the file had when the stage started (below); `roll_deg` is `null`, `best_guess_deg` is recorded |
| `resolved` | not `low_signal`; top candidate mass ≥ 0.95 and `width95_1 ≤ 30°`; no `cue_disagreement`, no `marker_pieces_inconsistent` | top candidate |
| `ambiguous` | not `low_signal` and not `resolved`: two or more candidates with mass ≥ 0.05, or one localised candidate that is wider or less certain than the `resolved` limits, or a flag above | top candidate; the others are offered by *Other candidate* |

**Kept markers of a `low_signal` side.** The side keeps the native and template-space `x` / `y` and contacts that the reconstruction file held when this stage run started: the default frame written by `reconstruct`, an earlier orientation result, or nothing else (a side with a reviewed manual roll is never estimated, `06` §10.6(c)). Their origin is recorded: `kept_markers_roll_deg` = the roll of those native markers (`06` §10.6(c) construction) and `kept_markers_source` = `reconstruct` (no earlier `meta.orientation` entry), or the `method` of the earlier `meta.orientation` entry (for example `diode_marker_v1`). `roll_deg` stays `null` so that no consumer mistakes the kept markers for an estimate; the GUI shows the status (§12). No low-confidence roll is applied without a user action (decision Q8).

`failed`, `not_directed`, `unsupported_model` and `manual` keep their meaning (`06` §10.6).

**Ambiguity rules.** Candidates are never dropped silently: every mode with mass ≥ 0.01 is reported. For Boston / Abbott the expected aliases are θ + 180° (marker axis) and θ ± 120° (segment star); for SenSight θ ± 120° (star), a swap of the two pieces (an axial error of about 2.4 mm, excluded by the K2 prior unless `σ_δz` is large) and the mirror image of a piece about its own centre (a wrong triangle orientation in the catalogue, which WP1 rules out). A run whose best candidate lies 180° (Boston / Abbott) or 120° (any) from a reviewed manual roll does not change a kept side (`06` §10.6(c), unchanged).

**Constants** (defaults; they may be set on the synthetic development set of §15, never on Lead-Tutor; every value used goes to the method log): `Λ_min = 25`, `p_sat = 0.5` mm, temperature `T = 1` (§7.6), localisation width 60° and mass 0.05 (`low_signal`), near / far bands of §7.1, mode merge 15° / 1.0, candidate floor 0.01, cue-disagreement signal 9 and window ±20°, piece tolerance ±25°, θ grid 1° (cue layer) and 2° / 0.25° (model fit).

---

## 10. Roll in template space (work package 0)

Lead-Tutor scores the rotation in template space (Madan et al., 2025). We reuse the native azimuth unchanged as the template azimuth, as Lead-DBS does (`06` §10.6(b); decision of 2026-10-13). Before any detector work, work package 0 measures how much of the 2026-11-14 error is bookkeeping:

1. For each of the 12 Boston and Abbott leads of the 2026-11-14 run (run root and Lead-Tutor snapshot of that date, kept outside the repository), compute: our native `roll_deg`; the azimuth of our template `y` (it must equal the native one by construction; any difference is a bug); the **warp yaw** (the azimuth change of the segment-A direction pushed through the Jacobian of the native → template warp at `head`); the **anchor yaw** (rotation about S between our anchor after pre-coregistration and the anchor image header before it, `02` §6.1); the **CT yaw** (rotation about S between the raw CT frame and the anchor).
2. Lead-Tutor's metric: Lead-Tutor's answer holds error vectors for `head` and `tail` and an unsigned rotation error, but no error vector for `x`. The metric was therefore identified from Lead-Tutor's answers to the four uploads of the cohort (2026-10-04, 2026-10-12, 2026-10-15, 2026-11-14; 3–4 distinct `x` directions per lead): the metric `M_LT` of §16.2, with one unknown per lead (the expert's unsigned azimuth `|a_e|`), reproduces all 48 answers within 0.005°, while the signed horizontal azimuth difference, the angle in the plane perpendicular to the expert lead and the 3-D angle between the `x` directions miss by 8–9° RMS. Every hypothesis of step 3 is scored with `M_LT`; with it the 1° agreement check passes for all 12 leads.
3. Hypotheses: the experts' azimuths follow (H1) the physically warped direction, (H2) the raw CT frame, (H3) the anchor before pre-coregistration, or (H0) our convention. For each, rebuild our template `x` accordingly and recompute the mean error under `M_LT`. A hypothesis **explains** part of the error when it lowers the mean by at least 3° and by more than the same correction with the signs of the yaws shuffled (all 2¹² sign patterns; it must beat 95 % of them).
4. Outcome: a report in `docs/rotation_wp0_report.md` with aggregate numbers only (no per-lead expert-derived values: the expert markers stay outside the repository). If a hypothesis explains part of the error, the template-space roll convention changes to it before WP3 (decision Q7: correctness over Lead-DBS parity; this amends the decision of 2026-10-13 and `06` §10.6(b)), with a migration note for records written before the change (`docs/PHASE_HISTORY.md`, `CHANGELOG.md`, and a warning when such a record is read: its template `x` / `y` follow the old convention until the orientation stage or a re-warp rewrites them); otherwise the error is taken as detection-limited.

**Outcome (2026-12-03, `docs/rotation_wp0_report.md`).** Step 1: the template `x` / `y` carry the native azimuth exactly (1e-13°); warp, CT and anchor yaw average 5.2°, 5.3° and 3.5° (maxima 13.3°, 15.7°, 10.5°). Step 3 (12 leads, H0 mean 13.7° under `M_LT`): H1 12.0° (−1.8°, beats 78 % of sign patterns), H2 14.1° (+0.3°, 57 %), H3 11.5° (−2.3°, 95.6 %; changes from unrounded means; subject-bootstrap 95 % CI of the drop 0.2–3.7°). No hypothesis explains part of the error, so the convention of `06` §10.6(b) stays, there is no migration, and the T1 / T2 reference stays 13.3° (Boston Scientific) / 15.7° (Abbott); the `diode_marker_v1` error is taken as detection-limited. Observation, not used for any choice: the H3 correction correlates with the signed `M_LT` error (r = 0.71, permutation p = 0.009, 9 of 12 leads improve), but the best-fitting scale is ≥ 2 rather than the 1 a convention difference predicts, and Lead-DBS precoregisters the anchor rigidly to the template before reconstruction as we do (`02` §6.1).

Lead-Tutor is otherwise held out (§16.2); work package 0 uses it only for conventions and sets no detector constant.

---

## 11. Outputs

### 11.1 Reconstruction file

`meta.orientation[<k>]` (`06` §10.6(c)) for the new methods:

| Field | Content |
|---|---|
| `status` | `resolved`, `ambiguous`, `low_signal` (new), `not_directed`, `unsupported_model`, `failed`; kept entries `manual` |
| `method` | the method that produced the result: `roll_fusion_v1`, `roll_model_v1` (or `diode_marker_v1`, `manual`) |
| `method_requested`, `method_version` | the method the run asked for after resolving `auto` (§12), and the estimator version string of that method (bumped whenever its algorithm or a constant of §9 changes) |
| `roll_deg` | top candidate (`null` for `low_signal` and the other non-estimated statuses) |
| `candidates_deg`, `candidate_mass` | all candidates (1–4), same order (`diode_marker_v1`: its two candidates, no mass) |
| `interval68_deg`, `interval95_deg` | `[lo, hi]` in the `roll_deg` convention; the arc runs from `lo` increasing to `hi` and may pass ±180° (then `hi < lo`) |
| `signal` | `2ΔL` (§9) |
| `axial_shift_mm` | `δz` (K2, or the SenSight joint estimate) |
| `best_guess_deg` | `low_signal` only: the best roll, not applied |
| `kept_markers_roll_deg`, `kept_markers_source` | `low_signal` only: roll and origin of the markers kept (§9) |
| `candidate_width95_deg` | per candidate, `width95_i` (§9), same order as `candidates_deg` |
| `polar_angle_deg`, `software`, `message` | as `06` §10.6(c) |
| `flags` | those of `06` plus `cue_disagreement`, `marker_pieces_inconsistent`, `calibration_limited`, `mar_suspected`, `reformatted_series`, `model_fit_unconverged` |

`marker_slice_mm`, `harmonic_amplitude` and `com_offset_mm` are written by `diode_marker_v1` only. Native and template-space markers, contacts, the `reference` block and the MATLAB twin are written exactly as `06` §10.6(a)(b) and `05` §8.10.

### 11.2 Method log

`reconstruction/log/sub-<id>_desc-orientationmethod.json` (new name in `derivatives.rs`, `fn orientation_method_log`), written with the reconstruction file through `.partial-<name>` and a rename. Per estimated side: method and constants; the CT file name and the scan metadata used (§4, or `"none"`); calibration K1–K5 (`σ_xy`, `σ_n`, `σa`, `δz`, `σ_δz`, `b`, `c`, the roll-free template amplitudes of K5, noise per band and harmonic, the dependence `r̂` per block, the temperature `T`, number of roll-free slices, fraction of censored voxels); per cue its name, slices or planes, signal, `τ` and own best roll; the posterior curve (arrays `theta_deg` 0…359, `roll_deg`, `log_likelihood`); candidates, masses, intervals, signal; for the model fit the pose, cost, null cost and iterations; timings; flags and warnings. No stage reads it; the *Refine localization* view plots the curve from it (§12).

### 11.3 Stage result, log, methods text

`ok:orientation:<n>/<d>` as `06` §10.6(d); `n` counts `resolved`, `ambiguous` and kept sides, not `low_signal`. Log line per side: `[orientation] <right|left>: <status> (<method>, roll <r>°, 95 % interval <width95_1>°)`, or `[orientation] <right|left>: low_signal (<method>; roll not determined, best guess <g>°)`. Methods text (`00` §5.3, `methods_text.rs`): for the new methods, "The rotation (roll) angle of the directional contact segments was estimated for <sides> by fitting a geometric and physical model of the lead's metal parts to the native post-operative CT image, calibrated on the rotation-independent parts of the same lead and without training data; the result was reported with a 95 % credible interval." plus, for a `low_signal` side, "For <side> the image did not determine the roll." References: this spec's citations of DiODe (Hellerbach et al., 2018; Dembek et al., 2021) and, for SenSight, Hunsche et al. (2024).

---

## 12. Method selection, command line and GUI

- **Run option** `RunOptions.orientation_method`: `"auto"` (default; a missing key means the default), `"diode_marker_v1"`, `"roll_fusion_v1"`, `"roll_model_v1"`; other values are rejected when the options are parsed (`orientation_method: expected auto, diode_marker_v1, roll_fusion_v1 or roll_model_v1, got '<value>'`). Set by the runner JSON and the server API. **No CLI flag and no GUI control** (`AGENTS.md` "Command line stays simple"; same pattern as `brainshift_mask`, `18` §10).
- **`auto`** resolves per family through one table in `orientation.rs`, changed only when a method passes the acceptance of §16 for that family: initially Boston / Abbott → `diode_marker_v1`, SenSight → `unsupported_model`; after WP4 SenSight → `roll_fusion_v1`; after WP5 Boston / Abbott → `roll_fusion_v1`; after WP6 each family → `roll_model_v1` where it passes and is better on the synthetic set. An explicit method on a family it does not support gives `unsupported_model` with message `method <m> does not support <model>`.
- **Lock**: a run re-estimates the sides not kept by a manual review when its requested method (after resolving `auto`) or that method's version differs from `method_requested` / `method_version` recorded in `meta.orientation` (as a method change in `00` §6.1). The method actually used (`method`) is not compared, so a model-fit fallback to the cue layer (§8) is stable across runs.
- **CLI**: no new command. `dbsloc reco show` adds status, roll, 95 % interval and candidates per side.
- **GUI** (*Refine localization*, `08` §11.1.6, updated in WP7): the status line shows the roll with "± <width95_1 / 2>°" (the top candidate's own interval); *Other candidate* cycles through `candidates_deg` (enabled with 2 or more); `low_signal` shows "Roll not determined from the image" and a button *Use best guess*, which sets `best_guess_deg` as a manual roll edit that the user then saves or accepts (`05` §9a); a small plot of the posterior over roll from the method log, hidden when the log is missing.

---

## 13. Errors and warnings

The messages of `06` §10.1–§10.6 stay. New:

| Case | Result |
|---|---|
| model without metal parts, new method requested | status `unsupported_model`, `message` `electrode model "<name>" has no metal-part geometry (specs/20 §5)` |
| sidecar present but unreadable | `dbsloc: warning: orientation: cannot read the CT sidecar <path>: <error>; scan metadata not used` |
| calibration K2 or K3 has no usable sample | defaults of §6 and flag `calibration_limited`; never an error |
| no slice meets a directional part inside the volume | status `failed`, `message` `no CT slice through the marker or segment levels lies inside the volume` |
| model-fit optimiser fails | flag `model_fit_unconverged`, cue-layer result (§8) |
| method log cannot be written | `dbsloc: warning: orientation: cannot write the method log <path>: <error>`; the reconstruction file is still written |
| invalid `orientation_method` | option parse error of §12 |

---

## 14. Performance targets

Release build, the reference machine of `04` §5.4, 8 threads (rayon), CPU only (a GPU path only if these targets are missed, decision Q14), per lead, Lead-Tutor-like CT (0.4–0.5 mm pixels, 1 mm slices):

- calibration K1–K5: ≤ 0.5 s;
- cue layer (`roll_fusion_v1`), SenSight with the `δz` grid included: ≤ 3 s median, ≤ 6 s max;
- model fit (`roll_model_v1`): ≤ 20 s median;
- whole stage for two leads, including reading the CT region and writing: ≤ 10 s with the cue layer, ≤ 45 s with the model fit; peak memory ≤ 1 GB.

Timings go to the method log.

---

## 15. Test simulator (`dbsloc-ctsim`)

A CT simulator for **testing only** (owner decision Q4): synthetic CTs with exact ground truth, to develop and accept the detector without patient ground truth.

**Independence (inverse-crime rules).**

1. Separate crate `crates/dbsloc-ctsim` (GPL-3.0-only, `publish = false`); a development dependency of tests and of its own developer binary only. `tests/test_licensing.py` (or a cargo-metadata test) checks that `dbsloc-pipeline` and `dbsloc-reconstruct` do not depend on it and that it does not depend on them (it reads the electrode catalogue only for the model names; contact depths, diameters and marker positions are re-derived from the manufacturers' manuals, rule 2).
2. Different geometry source: the detector's parts are measured on the Lead-DBS meshes (§5); the simulator never uses those meshes or the catalogue's part list. It builds its own meshes from the **manufacturer-published dimensions** (lead and contact diameters, contact lengths and spacings, segment count and arc, marker position and length as stated or shown in the implant manuals and product literature: Boston Scientific Vercise Directed / Cartesia, Abbott Infinity directed leads 6172 / 6173, Medtronic SenSight B33005 / B33015 implant manual 2021; each value with its source in the simulator's geometry file), with features the detector does not model (rounded edges, a helical conductor, insulation). Marker shapes that the manufacturers give only as figures are drawn from those figures, not from Lead-DBS files. These built-in meshes are never derived from Lead-DBS files. Every case draws a **random geometric perturbation** within manufacturing-scale tolerances (dimensions ±0.05 mm, segment and marker arcs ±5°, marker axial position ±0.2 mm, marker-to-segment alignment ±3°), recorded in `truth.json`; the `full` set adds larger stress perturbations (marker arc ±10°, axial ±0.3 mm). CI (`quick`) uses exactly these built-in meshes; no test needs a Lead-DBS installation.
3. Different physics: polychromatic, fan beam, finite detector rows, Poisson noise, reconstruction kernels; the detector's model is mono-parameter, parallel beam.
4. Written by a different subagent than the detector, from this section only.

**Physics.**

- Materials: platinum–iridium 90/10 (21.5 g/cm³), polyurethane insulation (1.2 g/cm³), soft tissue / water, cortical bone (1.92 g/cm³), air; mass attenuation coefficients from the NIST XCOM database (Berger et al., 2010; a US government work, public domain), embedded as a table at 1 keV steps; the table's source and licence are recorded in `REUSE.toml` and `NOTICE` when it is committed.
- Spectrum: our own tungsten-anode 120 kVp spectrum from Kramers' law (photons per keV ∝ `(E_max − E)/E`, `E_max` = 120 keV, 1 keV bins from 10 keV), filtered by an inherent filtration of 2.5 mm aluminium equivalent with the XCOM coefficients of aluminium. The tungsten characteristic lines, the anode heel effect and a bowtie filter are deliberately left out (they change the effective energy slightly but not the streak mechanism); a bowtie may be added later as an option. Computed, so no third-party spectrum table and no runtime dependency (decision Q11).
- Geometry: third-generation fan beam per axial slice; source–isocentre 595 mm, source–detector 1085 mm, 900 channels of 1.0 mm, 1152 views per rotation (defaults). Each reconstructed slice integrates 9 sub-slices over a trapezoidal slice sensitivity profile with FWHM = slice thickness, averaging **transmitted intensities** before the logarithm (partial-volume and exponential edge-gradient effects). Gantry tilt by tilting the sub-slice planes about the left–right axis; the written affine then has the corresponding shear.
- Noise: Poisson counts with `I0` photons per ray (1e5–1e6), floor of 1 count before the logarithm (photon starvation); detector blur `σ_det` across channels.
- Reconstruction: fan-beam filtered back projection, kernels `soft` (ramp × Hann 0.5), `standard` (ramp × Hann 0.8), `bone` (ramp, no window); full projections, back projection on a region of interest only (both leads plus margin; FBP reconstructs any region from full projections) on a 0.40–0.50 mm grid; water calibration to HU; clamp to [−1024, 3071] or an extended scale (option); stored as `int16` NIfTI.
- Phantom: head ellipsoid with a 6 mm bone shell and brain at 40 HU; two leads (any catalogue directional or ring model, mirror or independent poses), targets about ±12 mm from the midline, polar angle and its azimuth, roll, insertion depth from the case; optional extra metal (a clip, a second lead nearby).

**Outputs per case**: a raw CT NIfTI with its affine; a sidecar like dcm2niix's (`SliceThickness`, `SpacingBetweenSlices`, `ConvolutionKernel`, `Manufacturer` = `dbsloc-ctsim`); `truth.json` (model, side, head and tail in CT world, `θ` and `roll_deg`, polar angle, all settings, seed, simulator version); a reconstruction file with the true head and tail perturbed by the case's reconstruction error (default ±0.3 mm laterally, ±0.5 mm axially) and an identity CT → anchor transform, so the `orientation` stage runs end to end. Deterministic for a seed (ChaCha8 per case).

**Self-validation** (the simulator must pass these before it judges the detector): water cylinder at 0 ± 5 HU; two platinum rods give a dark band along the line joining them (mean at least 100 HU below the background in the band); measured slice profile FWHM of a thin tilted plate within 10 % of the setting; edge spread of a bone edge matches the kernel's 50 % modulation transfer within 15 %; blooming diameter (FWHM) of a simulated ring contact compared with the Lead-Tutor CTs (report only; done in WP5, see *Implementation*). **Cross-check** (decision Q12): once, a few cases (a platinum rod pair and one lead at polar 0° and 40°) are also simulated with TIGRE (BSD licence; Biguri et al., 2016) from the same phantom, monochromatic and polychromatic, and the streak profiles compared; the result goes into the validation report (WP8). TIGRE is not a dependency of the repository.

**Sets.**

| Set | Content | Where |
|---|---|---|
| `quick` | 24 cases: Vercise Directed, Abbott 6172, B33005, a ring lead; rolls 3 values; polar 10° and 40°; 1 mm slices, `standard`; reduced protocol (576 views, region of interest 40 × 40 mm, 20 slices) | `check.yml` test tier, budget ≤ 2 min for simulation plus detection on the CI runner; if it exceeds that, the set moves to `full.yml` and `check.yml` keeps 4 cases |
| `full` | every directional catalogue model with marker parts × rolls 0–345° in 15° steps plus a random offset × polar 0–60° in 10° steps, default protocol (1.0 / 1.0 mm, `standard`, no tilt, `I0` 3e5); plus one-factor sweeps at 6 rolls × polar 0°, 30°, 50°: slice thickness / spacing 0.625 / 0.625, 1.25 / 1.25, 2.0 / 1.0, 2.0 / 2.0 mm; kernels `soft`, `bone`; tilt 15°; `I0` 1e5; inter-lead distance 15 and 30 mm; marker perturbations of rule 2; reconstruction errors ×2 | `full.yml` (pytest marker `slow`) and on demand |
| `null` | a ring lead processed as each directional model (forced model) | `full` |

A bench driver (developer binary `dbsloc_ctsim bench` behind the feature `dev-tools`) runs the detector over a set and writes per-case errors and the verdicts of §16.4 as JSON and a Markdown table.

**Implementation (WP2, 2026-12-03; review fixes the same day).** Crate `crates/dbsloc-ctsim` (library; developer binary `dbsloc_ctsim` with `list`, `simulate`, `validate`, `bench` behind the feature `dev-tools`). `tests/test_licensing.py` (`test_ctsim_is_a_test_only_crate`) checks rule 1, including the simulator's own development and build dependencies.

- *Geometry* (`src/geometry.rs`, every value with document, locator and basis `stated` / `figure` / `secondary` / `assumed`, copied into `truth.json`): Medtronic SenSight B33005 / B33015 implant manual 2021 (Table 1; marker pieces from Figures 1 and 3: 3.4 mm above electrode 3, two pieces of 2.4 mm, 0.1 mm apart, triangular, 72° at the wide end; each piece has one axis-parallel fixed edge: the distal piece's at 255° (Figure 3), widest distally and extending clockwise from it over segment b; the proximal piece's at 45°, widest proximally and extending counter-clockwise over segment a; the 210° between the fixed edges is Hunsche et al. (2024), Figure 3 reads 37 ± 10°), Medtronic 3387 / 3389 implant manual 2019 (the ring lead), Boston Scientific Vercise implant manual 92328632-10 (Tables 22–24: 1.3 mm, 1.5 / 0.5 mm, dome tip contact of Vercise Directed, 1.0 mm tip of Cartesia X / HX; marker from the drawings: rings 0.5 mm, window 2.0 mm (Directed) or 5.0 mm (X, HX); Cartesia re-measured on the Table 23 / 24 drawings: 6.0 mm dark marker whose proximal end is the stated distal length 20.5 / 24.5 mm), Abbott Infinity IFU ARTEN600102241 A (Table 6: 1.29 mm, 1.5 mm, 0.5 / 1.5 mm; marker from the X-ray images of Table 1: 1.4 mm above electrode 4, bands 0.3 mm, window 1.0 mm) and a secondary review for the Abbott segment width (1.15 mm, 102°). Segments B and C follow A counter-clockwise (Boston, Medtronic) or clockwise (Abbott, `09`), seen from proximal. Features the detector does not model: metal walls, a fluid-filled stylet lumen, an 8-filar helical conductor coil, 0.05 mm edge rounding, polyurethane body. Rasterised at 0.025 mm in the lead frame and ray-marched.
- *Assumptions swept by the `full` set* (the manuals do not state them): metal wall 0.25 mm (default, the middle of the swept 0.15–0.35 mm); solid arc of the window marker, Boston 150° (swept 120–180°; Figure 11 and the Table 18 drawing show it wider than the window but give no angle), Abbott 90° (low confidence: the Table 1 X-ray gives 68° from the face-on projected width and 93° from the edge-on one; swept 60–150°). The `full` set adds the one-factor sweeps `wall 0.15`, `wall 0.35` and `marker arc <deg>` (4 values per family, window markers only); `CaseSpec.geometry` carries the values.
- *Choices this section leaves open* (UNSPECIFIED here, set by the simulator, recorded in `truth.json` / the protocol): lumen radius 0.2 mm, coil radius 0.32 mm / wire diameter 0.05 mm / filar pitch 0.96 mm, fillet 0.05 mm; Abbott tip length 1.0 mm (not stated by Abbott); trapezoid profile plateau 0.6 T, base 1.4 T (FWHM = T); `σ_det` = 0.4 channel, discrete Gaussian applied to the water-corrected line integrals (applied to intensities it turned the dark band between two platinum rods into a bright one, because the simulator has no scatter); 2 aperture samples per channel near metal and inclusions; quarter-detector offset 0.25 channel; **spectrum (amends the Physics bullet): energy-integrating detector weights `E · N(E)` and 7 mm aluminium in total (the stated 2.5 mm inherent plus an assumed 4.5 mm added, inside the 6–9 mm of clinical tubes)**, effective energy about 70 keV; water beam-hardening precorrection of the line integrals; Hann window = cutoff × detector Nyquist; head ellipsoid semi-axes 75 / 95 / 85 mm (scalp), 70 / 90 / 80 (bone), 64 / 84 / 74 (brain, 40 HU); targets (±inter-lead/2, −12, −6) ± 1 mm, trajectory azimuth anterior ± 15°; slab from the lowest lead tip to the highest marker top plus a margin of 2 mm (`quick`, which therefore has about 16–24 slices instead of 20) or 5 mm (default), a fixed slice count anchored on the marker top; `null` = 7 forced models × polar 0 / 20 / 40 / 60°; reconstruction error drawn uniformly in a disc of 0.3 mm and ±0.5 mm axially per point.
- *Self-validation* (`dbsloc_ctsim validate`, default protocol, run in `check.yml`): water 0.0 HU (limit ±5); platinum rod pair band −347 HU below background (limits ≤ −100 HU and the band not darker than air; the band comes mostly from photon starvation and depends steeply on the rod radius: 0.45 mm −112 HU, 0.6 mm −1084 HU; below 0.45 mm it turns slightly bright, because platinum's K edge at 78.4 keV softens the beam behind thin platinum and there is no scatter); slice FWHM 1.04 / 2.00 mm for 1 / 2 mm (±10 %); 50 % MTF of a bone edge against window × aperture × blur × linear interpolation: soft 0.236 / 0.215, standard 0.333 / 0.318, bone 0.613 / 0.627 mm⁻¹ (±15 %); ring-contact blooming FWHM 1.8 mm unclamped, 3.6 mm on the stored scale (report only). **Moved to WP5:** the comparison of the blooming with the Lead-Tutor CTs needs the leads' positions in the native CT from our reconstructions (anchor space plus the CT → anchor transforms) and a measurement rule (which contact, profile direction, window, slice orientation); it is reported as aggregates only, never per subject. **Decision (2026-12-03):** the platinum rods of the rod-pair check are solid, 0.5 mm in radius.
- *End-to-end roll sense*: a noise-free test simulates two vertical Cartesia X leads at ±12 mm with θ = 60° (right) and 150° (left), not mirror images of each other, checks `truth.roll_deg` = θ, and checks that the centre of mass of the marker metal in CT voxels points to `truth.roll_deg` within 15°. A sign error of θ or a left–right flip of the voxels against the affine (which moves each lead onto the other's position with a mirrored roll) gives errors of 90° or more.
- *Bench* (`dbsloc_ctsim bench <set> <out> --dbsloc PATH [--invariance N] [--reference BENCH.json]`): S1–S5 as §16.4; S6 on every N-th case (default 10): crop, storage order of i reversed (RAS ↔ LAS), CT affine plus reconstruction and truth rotated 10° about S (roll + 10°), and the mirror pair of `06` §10.7 (the case re-simulated noise-free and without perturbation, the left lead mirroring the right one in head position, trajectory, roll and reconstruction error; the lead itself keeps its handedness — segment order, SenSight pieces, coil — because a mirrored lead is no real device; the left roll is compared with minus the right roll of the same case, a missing roll on either side counting as 180°, so the 1° limit holds for this noise-free pair only), each within 1°; S7 the slope of the signed error and the correlation of the unsigned error with each recorded perturbation, and the mean error per sweep factor; S8 against the bench JSON of another method (method names from `meta.orientation[k].method`). A case that cannot be simulated is recorded as failed (`simulation_error`) and the bench goes on; a `resolved` or `ambiguous` side without `roll_deg` counts as an error of 180°. Each lead result carries its perturbation and geometry values.
- *Runtime* (4 threads, dev profile with `opt-level = 3` for the crate; release the same): `quick` case about 3.2 s, all 24 in 77 s, so above the 2-minute budget for simulation plus detection on a 4-vCPU runner: `check.yml` runs one case per model (4 cases), the self-validation and the roll-sense test. A default-protocol case of the `full` set takes 5–12 s, 9.3 s on average (18 cases measured), a `null` case 6 s; `full.yml` runs the whole `quick` set and every 330th `full` case (10 of 3 300) and every 14th `null` case (2 of 28) as ignored tests, about 3 min on 4 threads here, so well under 10 min on the runner; the whole sets through `dbsloc_ctsim bench` on demand.

---

## 16. Data, benchmark and acceptance

### 16.1 Development data

Development and every constant of §9 use the synthetic sets only (owner decision Q6). No external ground-truth partners for now and no contact with the Cologne group (Q5).

### 16.2 Lead-Tutor (held-out benchmark)

The Lead-Tutor cohort (Madan et al., 2025): 10 Boston Scientific Vercise Directed leads (5 subjects), 2 Abbott Directed 6172 leads (1 subject; 1.256 mm slices, 5.5° oblique slice normal), 6 Medtronic B33005 leads (3 subjects; 1.0 mm slices, 0.41–0.47 mm pixels). The reference is the rotation error Lead-Tutor reports against its experts' Lead-DBS localizations (expert floor about 4.7°), not physical truth; our default result need not match Lead-DBS (Q3). Rules:

- **Held out**: development and every parameter choice use the simulation only (§16.1). No constant, threshold or design choice is set from Lead-Tutor results; work package 0 uses Lead-Tutor only to choose the template-space convention (§10). Lead-Tutor is scored **once per method milestone** (WP4, WP5, WP6); every scoring is logged in `docs/PHASE_HISTORY.md` with its date, so the number of looks is known.
- **Failure is reported, not tuned away**: if a milestone fails rule T1, the result is reported as failed (validation report and `PHASE_HISTORY`) and the default does not switch. A redesign is a new method version (for example `roll_fusion_v2`, with a new `method_version`) developed on simulation, documented, and scored once on its own; no iterative tuning against Lead-Tutor.
- **Reference**: work package 0 kept the template-space convention (§10, outcome), so the reference of T1 and T2 is the 2026-11-14 run of `diode_marker_v1` as Lead-Tutor scored it: 13.3° (Boston Scientific, 10 leads) and 15.7° (Abbott, 2 leads), both `M_LT`.
- **Uncertainty**: every score is reported with a subject-level bootstrap 95 % confidence interval (resample subjects with replacement, 10 000 draws; for the mean error and for the difference to the reference). With about 6 subjects for Boston / Abbott and 3 for SenSight, T1 and T2 are descriptive confirmations; the primary evidence for a method is the synthetic acceptance (S1–S6).
- **Metrics.** With `a(v) = atan2(−v_R, v_A)` the horizontal azimuth of `v` from anterior in (−180°, 180°] and `x`, `head` the template markers of one submission:
  - `M_LT` (Lead-Tutor's metric, identified in work package 0, §10 step 2): `| |a(x − head)| − |a_e| |`, where `|a_e|` is the expert's unsigned azimuth. It compares unsigned angles from anterior, so it does not see on which side of the anterior–posterior line a marker points: a roll mirrored about that line scores 0°, and a 180° error (the wrong candidate) scores `|180° − 2·|a||`, near 0° for a lead whose segment A points laterally. `M_LT` is never larger than the true angular difference to the expert: **Lead-Tutor's score is a lower bound**.
  - `M_S` (strict): the signed roll difference `wrap(a(x − head) − a_e)` against the signed expert azimuth `a_e` of our expert-orientation file, for the leads where that file holds one and its `|a_e|` agrees within 1° with the one identified for `M_LT` (otherwise the lead has no `M_S` score). Candidate check: a lead with `|M_S| > 45°` is reported as a wrong candidate. The sign of `a_e` cannot be recovered from Lead-Tutor's answers; it comes from the expert-orientation file, whose derivation is recorded with it outside the repository.
- **Scoring** (decision Q15): offline; uploads to Lead-Tutor only when the owner asks (`AGENTS.md` *Lead-Tutor API validation*), and then the rotation errors Lead-Tutor reports are authoritative for `M_LT`. Offline `M_LT` uses, per lead, the `|a_e|` fitted by least squares to Lead-Tutor's saved answers to at least two uploads with distinct `|a(x − head)|` (largest residual ≤ 0.1°); with it the offline values equal Lead-Tutor's (within 0.005° on the 48 answers of 2026-10/11; the in-plane metric of the earlier offline scorer caused its disagreements on two leads). A lead whose `|a_e|` cannot be identified so is scored by an upload, when the owner allows it, or reported unscored. `scripts/leadtutor_cohort.py` gets a sub-command `rotation` that reads two runs or saved Lead-Tutor answers (reference, candidate) and prints the per-lead table with `M_LT` and `M_S` side by side (stating that `M_LT` is a lower bound), the candidate check and the verdicts of rules T1 and T2. Expert-derived markers and azimuths are never committed.

**Rule T1 (switch a family's default, §12; requires S1–S6 passed first).** Judged on `M_LT` against the reference (13.3° / 15.7°, above); `M_S` and its candidate check are reported beside it (descriptive, not pass criteria):

- Boston Scientific + Abbott (12 leads): mean `M_LT` error ≤ 9.0°; no lead above 20°. The per-lead change against the reference is reported (descriptive).
- SenSight (6 leads): at least 5 leads with a roll (`resolved` or `ambiguous`); over those, mean `M_LT` error ≤ 12° and no lead above 30°.

The wrong-candidate check (error > 45°) is not part of T1 or T2: `M_LT` cannot see it for laterally pointing leads and `M_S` exists only for some leads, so it is judged on the synthetic sets, where the true roll is known (S1–S3 cap errors > 45° at 0.5 %, 2 % and, for `resolved` results with error > 30°, 1 %; §16.4).

**Rule T2 (non-regression, the roll counterpart of the D9 rule).** For any later change to the estimator, against the last accepted run, judged on `M_LT`: mean error over the leads scored in both ≤ reference mean + 1.0°; every lead that had a roll in the reference has one in the candidate. Per-lead changes in `M_LT` and `M_S` (with the candidate check) are reported side by side (descriptive); wrong candidates are judged on the synthetic sets (T1).

### 16.3 open-DBS (extra check)

Checked on 2026-12-03 for directional leads: the local copy of open-DBS (doi:10.57760/sciencedb.26302, CC0; path from `DBSLOC_OPENDBS_DIR` as in `18` §14) holds 3 of the 14 subjects (DBS01–DBS03). Their Lead-DBS derivatives (`prefs/*_desc-uiprefs.mat`, `reconstruction/*_desc-reconstruction.mat`, MAT v7.3) name **PINS Medical L301** on both sides, a ring lead (`09` §7.6). So the local copy has **no directional lead**; the other 11 subjects are not downloaded and will not be for this purpose (decision Q13). Use: (a) negative control: the stage reports `not_directed`, and the forced-model run of the `null` set on these real CTs gives `low_signal`; (b) calibration on real protocols: GE Discovery CT750 HD (`STANDARD` and `BONEPLUS` kernels) and UIH uCT 760 (`H_SOFT_B`), all 0.625 mm spacing, 0.45–0.46 mm pixels, no tilt; their sidecars hold `ConvolutionKernel` but no `SliceThickness`, which exercises the no-prior path of §4. K2 / K3 values are reported, not judged.

### 16.4 Acceptance criteria

| # | Check | Pass |
|---|---|---|
| S1 | `full`, core envelope: polar ≤ 40°, slices ≤ 1.0 mm, no tilt, default noise | ≥ 90 % `resolved`; over `resolved` + `ambiguous` (top candidate): mean unsigned error ≤ 3° (Boston / Abbott) and ≤ 4° (SenSight), 95th percentile ≤ 8°, errors > 45° ≤ 0.5 % |
| S2 | `full`, extended: polar 40–55°, or slices 1.25–2.0 mm, or tilt 15° | over non-`low_signal` results: mean ≤ 6°, errors > 45° ≤ 2 % |
| S3 | `full`, outside: polar > 55° or 2.0 / 2.0 mm slices | `resolved` with error > 30° in ≤ 1 % of cases |
| S4 | interval calibration, S1 + S2 non-`low_signal`, per family and per envelope (S1, S2 separately) | the top candidate's 95 % interval (`interval95_deg`) covers the true roll in 90–98 % of cases, the 68 % interval in 60–76 %; and the true roll lies in some candidate's 95 % interval in ≥ 95 % of `ambiguous` cases. Failing it raises the temperature `T` (§7.6), never narrows anything |
| S5 | `null` set and open-DBS forced runs | `low_signal` in ≥ 99 % |
| S6 | invariance | cropping, LAS / RAS storage, the CT affine rotated 10° about S, the mirror pair of `06` §10.7: roll within 1° of the unmodified case |
| S7 | marker perturbations (§15 rule 2) | reported: sensitivity of the error to each perturbation |
| S8 | comparison | `diode_marker_v1` on the same sets, reported |
| S9 | performance | §14 |
| T1 / T2 | Lead-Tutor | §16.2 |
| C1 | open-DBS | §16.3 (a) passes; (b) reported |

**Tests** (Rust unit and driver tests unless noted): lead-frame conventions (θ ↔ `roll_deg` for vertical, tilted and mirrored leads; model azimuth mapping of §3); part geometry from the catalogue (segment arcs and depths per family, SenSight pieces, B33015 shift) and the emitter drift test; K1 exclusion of marker slices; K2 recovers a known `δz` and `σa` on a rendered lead within 0.05 mm, also with censoring; K3 recovers `σ_xy` within 10 %; slice-model templates: a ring gives no angular harmonic, a single off-axis wire gives the known streak direction, a 3-fold object gives harmonics 3 and 6 only; profile-cue likelihood equals the closed form on a hand case; centre-of-mass rotation equivariance; posterior, modes, merging, intervals across ±180°, status table of §9; sidecar parsing (keys present, missing, unparsable, MAR tokens); run-option parsing; `auto` table; outputs of §11 and the method-log schema; methods-text sentences; the stage on `quick` cases end to end; template rotation against an exact computation (§7.2: best `θ` within 0.2°); the block dependence `r̂` (two identical cues give `r̂ = 1`, independent noise gives `r̂` near 0); per-mode intervals and the status rules of §9 on hand-made likelihood curves (one narrow mode → `resolved`, two narrow modes → `ambiguous`, a flat curve → `low_signal`); `method_requested` / `method_version` and the lock rule (a model-fit fallback does not trigger a re-run); kept markers of a `low_signal` side; the `06` §10.7 tests keep passing for `diode_marker_v1`.

---

## 17. Work packages, in order

| # | Package | Size |
|---|---|---|
| WP0 | Template-space carry-over check (§10), report; if a hypothesis explains part of the error, the convention change, its migration note (Q7) and the offline re-scoring of the T1 reference (§16.2). **Done 2026-12-03** (`docs/rotation_wp0_report.md`): no hypothesis explains part of the error (H3 closest, −2.3°, recorded as an observation), no convention change, reference 13.3° / 15.7° kept; Lead-Tutor's metric `M_LT` identified (§16.2) | S |
| WP1 | Metal parts in the catalogue (§5): measurement script, catalogue source, emitter schema 4, `metal_parts()`, tests; SenSight pieces and B33015 checked against the manual's figures. **Done 2026-12-03** (§5): parts measured on the Lead-DBS meshes, B33015 confirmed as B33005 + 3.0 mm, review fixes of the same day (rows read at bin centres, piecewise-linear slanted edges with knots, one SenSight outer radius, fit errors recorded with limits 1.5° RMS / 3° at most); the manual's figures were not available, so that check is open (§18) | S–M |
| WP2 | Test simulator `dbsloc-ctsim` (§15) with self-validation, sets `quick` / `full` / `null`, bench driver; record of the XCOM table's source in `REUSE.toml` / `NOTICE` when committed (Q11). **Implemented 2026-12-03** (§15 *Implementation*, review fixes the same day): self-validation passes; the open choices, the swept assumptions and the Lead-Tutor blooming comparison (moved to WP5) are listed there | M |
| WP3 | Detector core: lead frame, calibration K1–K5, slice model, profile and centre-of-mass cues, fusion, posterior / candidates / interval / status, outputs and method log, `orientation_method` and the `auto` table, error messages, `dbsloc reco show`, status strings in the GUI | M |
| WP4 | **SenSight** `roll_fusion_v1` (§7.5 joint fit): S1–S6 on the synthetic sets, then one Lead-Tutor benchmark (T1 SenSight part, scored offline; an upload only when the owner asks), then the `auto` switch | M |
| WP5 | **Boston / Abbott** `roll_fusion_v1` (multi-slice marker, segment star, soft centre of mass): S1–S6, Lead-Tutor T1, `auto` switch; the simulator's blooming compared with the Lead-Tutor CTs (§15 *Self-validation*, aggregates only) | M |
| WP6 | Model fit `roll_model_v1` (§8): forward model, search, null test, cross-check; S1–S6, Lead-Tutor T2 against WP4 / WP5, `auto` switch where better | L |
| WP7 | GUI: interval, candidate cycling, *Use best guess*, posterior plot (§12); `08` §11.1.6 | S–M |
| WP8 | Validation report `docs/rotation_report.md` (synthetic envelope, Lead-Tutor T1 / T2, open-DBS controls, comparison S8, TIGRE cross-check of the simulator) | S |

S ≈ up to 3 days, M ≈ 1–2 weeks, L ≈ 3–5 weeks, each with review. Every package ships its documentation (`AGENTS.md` "Docs change with the feature": `docs/RUN_REFERENCE.md`, the user guide, `docs/outputs.md`, `AGENTS.md` §12 row 8, `docs/STATUS.md`, `docs/PHASE_HISTORY.md`) and updates `06`, `09` §8 and `05` §8.9 to "implemented" for what it delivers. Implementation runs in subagents (`docs/agent-rules/phase-c-subagents.md`); the simulator (WP2) and the detector (WP3–WP6) are written by different subagents.

---

## 18. Owner decisions and open questions

**Owner decisions (2026-12-03).**

| # | Topic | Decision |
|---|---|---|
| Q1 | Method family | Training-free: model-, physics- and geometry-based. Machine learning or deep learning is not the solution (§1) |
| Q2 | Priority | Medtronic SenSight first; then the Boston Scientific / Abbott accuracy upgrade with the marker fused over slices and the segment "dark star" cue (§7.5, §17) |
| Q3 | Reference | The default result need not match Lead-DBS. Lead-Tutor is the benchmark, with a D9-like rule for roll: rules T1 / T2 against the current 13.3° (Boston) and 15.7° (Abbott), kept by work package 0 (§10, §16.2) |
| Q4 | Metadata and simulation | DICOM metadata (slice thickness, kernel, gantry tilt and similar) may be used where available (§4). A CT forward simulator may be used for testing, independent of the detector's own forward model (§15) |
| Q5 | Partners | No external ground-truth partners for now; the Cologne group is not contacted |
| Q6 | Data | Lead-Tutor's 6 SenSight leads are a held-out benchmark; development on simulation; open-DBS as an extra check if it has directional leads (checked: the local copy has none, §16.3) |
| Q7 | Template-space convention | If work package 0 finds a bookkeeping error, the template-space roll convention changes (correctness over Lead-DBS parity), with a migration note for old records (§10). Work package 0 found none (2026-12-03): no change |
| Q8 | Insufficient signal | Keep the previous markers, set the status `low_signal` and show it; never apply a low-confidence guess silently (§9, §12: *Use best guess* is an explicit user action) |
| Q9 | SenSight "M" variants | `unsupported_model` for the roll until their marker geometry is measured; no guess (§1) |
| Q10 | SenSight diameter | The metal-part model uses the manufacturer's 1.36 mm (implant manual); the catalogue keeps 1.3 mm (§5) |
| Q11 | Simulator spectrum and geometry | Own Kramers-law tungsten-anode 120 kVp spectrum and NIST XCOM attenuation (public domain; recorded in `REUSE.toml` / `NOTICE` when the data are committed); no runtime dependency. Simulator geometry from manufacturer-published dimensions with its own meshes and random perturbation, never from Lead-DBS files (§15; amended after review the same day) |
| Q12 | Simulator cross-check | One-off comparison with TIGRE (BSD) on a few cases, documented in the validation report; not a dependency (§15, WP8) |
| Q13 | open-DBS | No further downloads for this purpose (ring leads); negative control only (§16.3) |
| Q14 | Compute | CPU (rayon) first; GPU only if the performance targets are missed (§14) |
| Q15 | Lead-Tutor uploads | Only when the owner asks; otherwise offline scoring with our expert file (§16.2) |
| Q16 | Vendor metal artefact reduction | Flag in the record and the method log (`mar_suspected`), still run (§4) |

Decisions Q7–Q16 were given by the orchestrator on 2026-12-03 within the owner's mandate.

**Decision of 2026-12-03 (WP1 review, orchestrator):** Q10 covers every SenSight metal part: contacts and marker pieces have `r_out` 0.68 mm; `r_in` stays the mesh value (0.40 mm), so the wall is 0.28 mm against the mesh's 0.25 mm.

**Open questions.**

- **WP1, manual figures.** Piece lengths, angles and the B33015 offset are checked against Lead-DBS's meshes only; a check against the figures of the SenSight implant manual needs a copy of it.

---

## 19. References

- Hellerbach A, Dembek TA, Hoevels M, et al. (2018) DiODe: directional orientation detection of segmented deep brain stimulation leads: a sequential algorithm based on CT imaging. *Stereotact Funct Neurosurg* 96(5):335–341. doi:10.1159/000494738.
- Dembek TA, Hellerbach A, Jergas H, et al. (2021) DiODe v2: unambiguous and fully-automated detection of directional DBS lead orientation. *Brain Sci* 11(11):1450. doi:10.3390/brainsci11111450.
- Kurtev-Rittstieg R, Achatz S, Nourinia A, Mittermeyer S (2020) Orientation of directional deep brain stimulation leads on CT: resolving the ambiguity. *bioRxiv*. doi:10.1101/2020.09.16.298653.
- Sitz A, Hoevels M, Hellerbach A, et al. (2017) Determining the orientation angle of directional leads for deep brain stimulation using computed tomography and digital x-ray imaging: a phantom study. *Med Phys* 44(9):4463–4473. doi:10.1002/mp.12424.
- Reinacher PC, Krüger MT, Coenen VA, et al. (2017) Determining the orientation of directional deep brain stimulation electrodes using 3D rotational fluoroscopy. *AJNR Am J Neuroradiol* 38(6):1111–1116. doi:10.3174/ajnr.A5153.
- Hunsche S, Fedders D, Hellerbach A, Eichner M, et al. (2024) General algorithm applicability in determining DBS lead orientation: adapting 2D and 3D X-ray techniques for SenSight™ leads. *Stereotact Funct Neurosurg* 102(2):120–126. doi:10.1159/000535716.
- Hunsche S, Hellerbach A, Eichner M, Panknin C, et al. (2025) Automatic detection of directional lead orientation in deep brain stimulation using photon-counting detector computed tomography: a phantom study. *Stereotact Funct Neurosurg* 103(1):55–62. doi:10.1159/000541151.
- Dembek TA, Hoevels M, Hellerbach A, Horn A, et al. (2019) Directional DBS leads show large deviations from their intended implantation orientation. *Parkinsonism Relat Disord* 67:117–121. doi:10.1016/j.parkreldis.2019.08.017.
- Dembek TA, Asendorf AL, Wirths J, Barbe MT, et al. (2021) Temporal stability of lead orientation in directional deep brain stimulation. *Stereotact Funct Neurosurg* 99(2):167–170. doi:10.1159/000510883.
- Henry KR, Miulli MM, Nuzov NB, Nolt MJ, et al. (2023) Variations in determining actual orientations of segmented deep brain stimulation leads using the DiODe algorithm: a retrospective study across different lead designs and medical institutions. *Stereotact Funct Neurosurg* 101(5):338–347. doi:10.1159/000531644.
- Madan S, Hart LA, Li N, Dembek TA, et al. (2025) Lead-Tutor: an open-access educational resource for deep brain stimulation electrode localizations. *Aperture Neuro* 5. doi:10.52294/001c.129658.
- De Man B, Nuyts J, Dupont P, Marchal G, Suetens P (1999) Metal streak artifacts in X-ray computed tomography: a simulation study. *IEEE Trans Nucl Sci* 46(3):691–696. doi:10.1109/23.775600.
- Kak AC, Slaney M (2001) *Principles of Computerized Tomographic Imaging*. SIAM (reprint of the 1988 IEEE Press edition). doi:10.1137/1.9780898719277.
- Berger MJ, Hubbell JH, Seltzer SM, et al. (2010) XCOM: photon cross sections database (NIST Standard Reference Database 8). doi:10.18434/T48G6X.
- Biguri A, Dosanjh M, Hancock S, Soleimani M (2016) TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. *Biomed Phys Eng Express* 2(5):055010. doi:10.1088/2057-1976/2/5/055010.
- Medtronic (2021) SenSight™ directional lead kit B33005 / B33015, implant manual, section "Orientation markers".
