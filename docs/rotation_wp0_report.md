# Rotation work package 0: template-space carry-over check

Work package 0 of `specs/20_rotation_detection.md` (§10, §17). Date: 2026-12-03. Aggregate numbers only: the expert markers and every per-lead value derived from them stay outside the repository (`specs/20` §10 step 4, §16.2).

## Question

Lead-Tutor scores the rotation of each lead in template space. We build the template `x` / `y` markers from the native azimuth of segment A, without the rotation of the native → template warp (`specs/06` §10.6(b), decision of 2026-10-13, as Lead-DBS's `ea_reconstruction2mni` does). Work package 0 asks how much of the Lead-Tutor rotation error of 2026-11-14 (Boston Scientific 13.3°, Abbott 15.7°) is bookkeeping rather than detection.

## Data

- The reconstructions of the cohort run of 2026-11-14 (`diode_marker_v1`), its CT → anchor transforms, precoregistration records and normalization composites, and the Lead-Tutor answer of that date; 12 leads: 10 Boston Scientific Vercise Directed (5 subjects), 2 Abbott Directed 6172 (1 subject).
- The Lead-Tutor answers to the three earlier uploads of the same cohort (2026-10-04, 2026-10-12, 2026-10-15), used only to identify how Lead-Tutor measures the rotation error (below).
- The native → template warp was evaluated with the bundled `antsApplyTransforms` through a coordinate image, the route of `point_warp.rs`; it reproduces the stored template `head` of every lead within 0.018 mm.

## Step 1: carry-over in our files

| Check | Result (12 leads) |
| --- | --- |
| `roll_deg` against the azimuth of the native `y` marker | equal to 1.1e-13° |
| Native azimuth recovered from the template `x` marker (its horizontal direction in the plane of `x` and the lead) against the native azimuth | equal to 1.7e-13° |
| Horizontal azimuth of the template `y` marker against the native azimuth | equal to 1.7e-13° |
| Template `x` perpendicular to the template lead | to 1.5e-15 |

There is no bookkeeping bug: the template markers carry the native azimuth exactly, as specified.

Size of the three rotations about S, as the horizontal azimuth change of the native segment-A direction (mean of the absolute value / maximum / signed mean):

| Rotation | Mean abs | Max abs | Signed mean |
| --- | --- | --- | --- |
| Warp yaw (Jacobian of the native → template warp at `head`) | 5.2° | 13.3° | −0.1° |
| CT yaw (raw CT world → anchor-native) | 5.3° | 15.7° | −0.7° |
| Anchor yaw (anchor header before → after precoregistration) | 3.5° | 10.5° | +2.0° |

A local affine fitted to the native and individually warped contacts gives the same warp yaw within about 2°.

## How Lead-Tutor measures the rotation error

Lead-Tutor's answer holds the head and tail error vectors and an unsigned rotation error, but no error vector for `x`, so step 2 of `specs/20` §10 (expert `x` = submitted `x` + error vector) cannot be done as written. Instead, the rotation metric was identified from the four uploads (each lead was uploaded with 3–4 distinct `x` directions). With `a(v)` = horizontal azimuth of `v` from anterior in (−180°, 180°] (`atan2(−v_R, v_A)`), the metric

```text
rotation error = | |a(x_submitted − head_submitted)| − |a(x_expert − head_expert)| |
```

with one unknown per lead (`|a|` of the expert) reproduces all 48 Lead-Tutor values (12 leads × 4 uploads) with a largest residual of 0.005°. Other candidate metrics fit much worse (mean RMS residual over leads): signed horizontal azimuth difference 7.9°, angle in the plane perpendicular to the expert lead 8.5°, three-dimensional angle between the `x` directions 8.9°, unwrapped signed difference 55°.

Consequences:

- Lead-Tutor compares unsigned angles from anterior, so it does not see on which side of the anterior–posterior line a marker points. Its value is a lower bound on the true angular difference: a roll mirrored about the anterior–posterior line scores 0°, and a 180° error (the wrong candidate) scores |180° − 2|a||, close to 0° for a lead whose segment A points laterally.
- With the metric known, Lead-Tutor's rotation error of any template `x` can be computed offline exactly from the per-lead expert `|a|`. The disagreements of the earlier offline scorer on two high-misfit Boston Scientific leads (`specs/20` §16.2) came from its in-plane signed metric; with this metric the offline values equal Lead-Tutor's.
- The expert's own side (sign of `a`) cannot be recovered from Lead-Tutor's answers. If the expert marker lies on the same side as ours for every lead, the true mean error equals Lead-Tutor's 13.7°; on the opposite side it would be 86.4° (2 of 12 leads would stay within 45°), so the same-side reading is the plausible one, but it is not proven.

## Step 3: hypotheses

Each hypothesis replaces our template `x` by the one the experts would have used, and the result is scored with Lead-Tutor's metric (all 12 leads; the 1° agreement filter of step 2 passes for every lead). H1 pushes the native segment-A direction through the warp Jacobian at `head`; H2 and H3 rebuild the template marker from the segment-A azimuth in the raw CT frame or in the anchor frame before precoregistration. Sign test: all 2¹² sign patterns of the per-lead corrections. Subject-level bootstrap, 10 000 draws (6 subjects).

| Hypothesis | Mean error (all / Boston / Abbott) | Drop vs H0 | Bootstrap 95 % CI of the drop | Beats sign patterns | Explains (≥ 3° and > 95 %) |
| --- | --- | --- | --- | --- | --- |
| H0, our convention | 13.7° / 13.3° / 15.7° ¹ | — | — | — | — |
| H1, physically warped direction | 12.0° / 12.3° / 10.4° | 1.8° | −1.2 to 4.8° | 78 % | no |
| H2, raw CT frame | 14.1° / 14.7° / 10.9° | −0.3° | −4.3 to 3.0° | 57 % | no |
| H3, anchor before precoregistration | 11.5° / 11.0° / 13.8° | 2.3° | 0.2 to 3.7° | 95.6 % | no (drop below 3°) |

¹ Subject-level bootstrap 95 % CI of the H0 mean: 11.2–16.3°. Drops are computed from the unrounded means, so they can differ by 0.1° from the difference of the rounded means shown.

H3 comes closest: its correction correlates with the signed error (r = 0.71, permutation p = 0.009, 9 of 12 leads improve), but the scale factor that fits best is at least 2, not the 1 a pure convention difference predicts, and Lead-DBS precoregisters the anchor rigidly to the template before reconstruction as we do (`ea_precoreg`), so the experts' native frame is the precoregistered one. The association is recorded as an observation; per `specs/20` §16.2 it sets no constant.

## Decision

No hypothesis explains part of the error under the rule of `specs/20` §10 step 3. The template-space roll convention stays as it is (`specs/06` §10.6(b)); there is no migration and no re-scoring of the reference: the T1 / T2 reference stays 13.3° (Boston Scientific) and 15.7° (Abbott). The error of `diode_marker_v1` is taken as detection-limited.

## Spec changes

`specs/20` was amended the same day: §10 step 2 describes the metric identification above (Lead-Tutor returns no `x` error vector), and §10 records this outcome. §16.2 defines Lead-Tutor's metric `M_LT` (a lower bound on the true error) and a strict metric `M_S` (signed roll difference against our expert-orientation file, with a candidate check), which the planned `rotation` scorer reports side by side. Rules T1 / T2 are judged on `M_LT`. The wrong-candidate check (error > 45°) is judged on the synthetic sets S1–S3, because `M_LT` cannot see it for laterally pointing leads.
