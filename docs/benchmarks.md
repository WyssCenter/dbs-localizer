# Speed and accuracy against ANTs

FastWarp and ANTs register the same public brain MRI with the same recipe; the benchmark scores
both against expert labels and landmarks, compares their transforms and times them. The code is
in `benchmarks/accuracy/` of the repository, and anyone can [run it](#running-it).

## Results

| Machine (GPU / CPU / OS) | Versions (FastWarp / ANTs) | Registration, FastWarp | Registration, ANTs | ANTs / FastWarp | Accuracy, FastWarp − ANTs |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 (Vulkan) / Core i9-13900K / Windows 11 | 0.3.0 / 2.6.5 | 1.6–2.2 s | 125.5–219.0 s | 70.6–100.0× | 95 % CIs within ±0.0005 Dice and ±0.007 mm |
| RTX PRO 6000 Blackwell Server (Vulkan) / EPYC Milan, 24 virtual cores / Ubuntu 24.04 | 0.3.0 / 2.6.5 | 2.0–3.3 s | 195.6–369.6 s | 85.8–112.1× | 95 % CIs within ±0.0007 Dice and ±0.009 mm |
| Arc 140V (Vulkan) / Core Ultra 7 268V / Windows 11 | 0.3.0 / 2.6.5 | 5.2–8.8 s | 521.3–936.3 s | 89.3–107.5× | 95 % CIs within ±0.0007 Dice and ±0.007 mm |

- Registration: median wall time, range over the three datasets; recipe `cohort`, 1 mm grid, 50
  registrations, all cores. FastWarp's wall time is the `register_syn` call with the images
  already read; ANTs' is the whole `antsRegistration` process with its start, reading and
  writing. ANTs / FastWarp is the median per-pair ratio of these wall times; of the engines' own
  totals it is 69.3–98.3× (RTX 4090), 85.3–110.1× (RTX PRO 6000) and 90.8–109.5× (Arc 140V).
- Accuracy: Wilcoxon signed-rank (smallest p 0.084 on the RTX 4090, 0.083 on the RTX PRO 6000,
  0.177 on the Arc 140V) and 95 % bootstrap CIs of the mean differences of the group-mean Dice
  and of HD95, ASSD and mean landmark error. On the RTX PRO 6000 the CIs of the mean and the
  median landmark error lie just above zero (0.0008 to 0.0088 mm and 0.0019 to 0.0173 mm;
  mean landmark error FastWarp 1.749 mm, ANTs 1.745 mm).
- A machine measured without ANTs leaves the ANTs columns empty.

Per dataset on the RTX 4090 machine, means over pairs (Dice: mean over the structures of a
group; the other machines are in the [detailed results](#detailed-results)):

| Dataset (pairs) | Metric | FastWarp | ANTs | 95 % CI of FastWarp − ANTs |
| --- | --- | --- | --- | --- |
| Mindboggle-101 (20) | Dice, cortical | 0.567 | 0.567 | −0.00043 to 0.00027 |
| | Dice, subcortical | 0.798 | 0.798 | −0.00011 to 0.00005 |
| 7 T deep nuclei (10) | Dice, deep nuclei | 0.732 | 0.732 | −0.00037 to 0.00035 |
| SNSX (20) | Landmark error, mean | 1.749 mm | 1.751 mm | −0.0062 to 0.0009 mm |

FastWarp's displacement fields differ from ANTs' by 0.07–0.13 mm RMS on the RTX 4090 and
0.06–0.13 mm on the RTX PRO 6000 (mean over pairs), less than a second ANTs run with another seed
differs from the first (0.25–0.34 and 0.18–0.33 mm). On the Arc 140V they differ by
0.06–0.20 mm, also less than a second ANTs run differs from the first there (0.20–0.33 mm). On
the Arc 140V, two 7 T pairs differ by 0.52 and 1.08 mm RMS, with a Dice of 0.985 and 0.992 between the label maps the two engines
warp, and the 7 T mean Dice still equals ANTs' (0.732).
Per structure, the mean Dice differs by up to 0.0008 (GPi_R) on the RTX 4090, 0.0012 (RN_L) on
the RTX PRO 6000 and 0.0018 (STN_L) on the Arc 140V. The speed-up depends on the GPU, the CPU
and the ANTs build ([time per step](#time-per-step)).

:::{dropdown} Run details: RTX 4090 machine
- 2026-12-10; Windows 11 Pro, Intel Core i9-13900K (24 cores, 32 threads), 64 GB RAM, NVIDIA
  GeForce RTX 4090 24 GB, driver 610.88, Vulkan; all cores, nothing else running. CPU name, core
  counts, RAM and driver version are from the machine, not from the records.
- fastwarp 0.3.0, the PyPI wheel checked against `benchmarks/fastwarp-pypi.txt`; ANTsPy 0.6.3;
  Python 3.13; benchmark commit 7696f38 (benchmark code as in tag v0.3.0); the commands of
  [Running it](#running-it) with the default pairs.
- ANTs 2.6.5, reporting `2.6.5-gfdce4d2`:
  [`ants-2.6.5-windows-2022-X64-VS2019.zip`](https://github.com/ANTsX/ANTs/releases/download/v2.6.5/ants-2.6.5-windows-2022-X64-VS2019.zip),
  SHA-256 `2cfb09f9bfd796720819054711f493abd750dd3245875caaa5d04000d3a98c3d`.
:::

:::{dropdown} Run details: RTX PRO 6000 machine
- 2026-12-10 to 2026-12-11; GPU node of a SLURM cluster, a KVM virtual machine: Ubuntu 24.04.5
  LTS (Linux 6.8.0), AMD EPYC Milan (24 virtual cores, one thread each), 181 GiB RAM, NVIDIA RTX
  PRO 6000 Blackwell Server Edition 96 GB, driver 580.196.07, Vulkan; the job held the GPU and
  all 24 cores. OS, core counts, RAM and driver version are from the node
  (`/etc/os-release`, `lscpu`, `free`, `nvidia-smi`), not from the records.
- fastwarp 0.3.0, the PyPI wheel checked against `benchmarks/fastwarp-pypi.txt`; ANTsPy 0.6.3;
  Python 3.12.3, as the cluster has no Python 3.13, with the other packages from the hashed
  export of the `benchmark` group; benchmark commit 4510559, later than 7696f38 of the RTX 4090
  run: the registration, evaluation and timing code is the same, and `report` also writes
  `results_rows.csv` and names the rigid + affine row as in the detailed results; the commands
  of [Running it](#running-it) with the default pairs.
- ANTs 2.6.5, reporting `2.6.5-gfdce4d2`:
  [`ants-2.6.5-ubuntu-24.04-X64-gcc.zip`](https://github.com/ANTsX/ANTs/releases/download/v2.6.5/ants-2.6.5-ubuntu-24.04-X64-gcc.zip),
  SHA-256 `9f6a2c8881d6c94ea17171c0502e55cb898ad9afd50e4e23fde9a8c0997aa04b`.
:::

:::{dropdown} Run details: Arc 140V machine
- 2026-12-10 to 2026-12-12; laptop on mains power, Windows 11 Business (build 26300), Intel Core
  Ultra 7 268V (8 cores, 8 threads), 32 GB RAM, Intel Arc 140V integrated GPU (shares the system
  memory), driver 32.0.101.9028, Vulkan; all cores, run overnight with the laptop otherwise
  unused. Core counts, RAM and driver version are from the machine, not from the records.
- fastwarp 0.3.0, the PyPI wheel checked against `benchmarks/fastwarp-pypi.txt`; ANTsPy 0.6.3;
  Python 3.13; benchmark commit 4510559, as on the RTX PRO 6000 machine; the commands of
  [Running it](#running-it) with the default pairs. The SNSX work folder was deleted after the
  first `run`, so `run`, `linear` and `post` ran again for SNSX before `run --engine ants_repeat`;
  the SNSX rows come from that second run.
- ANTs 2.6.5, the same Windows release and SHA-256 as on the RTX 4090 machine.
:::

### Time per step

Seconds per step, medians over pairs as ranges over the datasets; T1w only, the two-channel
T1w + T2w recipe is not timed. Registration wall time as defined above; method in
[Timings](#timings).

| Machine | Versions (FastWarp / ANTs) | Step | FastWarp (s) | ANTs (s) | ANTs / FastWarp |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 (Vulkan) / Core i9-13900K / Windows 11 | 0.3.0 / 2.6.5 | Registration, wall time | 1.6–2.2 | 125.5–219.0 | 70.6–100.0× |
| | | SyN stage | 0.73–1.05 | 114.8–202.4 | 144.9–192.9× |
| | | Linear stages | 0.74–0.91 | 5.8–8.9 | 8.0–9.7× |
| | | Rigid + affine, standalone fit (SNSX) | 0.87 | 8.68 | 10.0× |
| | | Forward and inverse field ({func}`~fastwarp.compose_field`) | 0.10–0.53 | 0.18–0.71 | 1.4–1.8× |
| | | Lanczos re-warp ({func}`~fastwarp.apply_transforms`) | 0.17–0.48 | 0.65–1.68 | 2.5–3.9× |
| RTX PRO 6000 Blackwell Server (Vulkan) / EPYC Milan, 24 virtual cores / Ubuntu 24.04 | 0.3.0 / 2.6.5 | Registration, wall time | 2.0–3.3 | 195.6–369.6 | 85.8–112.1× |
| | | SyN stage | 0.73–1.27 | 179.4–340.6 | 227.3–265.5× |
| | | Linear stages | 0.84–1.43 | 10.6–14.9 | 10.2–12.7× |
| | | Rigid + affine, standalone fit (SNSX) | 1.80 | 14.55 | 7.9× |
| | | Forward and inverse field ({func}`~fastwarp.compose_field`) | 0.27–1.05 | 0.42–1.62 | 1.5–1.7× |
| | | Lanczos re-warp ({func}`~fastwarp.apply_transforms`) | 0.38–0.85 | 1.22–3.15 | 2.5–3.8× |
| Arc 140V (Vulkan) / Core Ultra 7 268V / Windows 11 | 0.3.0 / 2.6.5 | Registration, wall time | 5.2–8.8 | 521.3–936.3 | 89.3–107.5× |
| | | SyN stage | 2.51–5.15 | 488.4–895.3 | 174.5–208.6× |
| | | Linear stages | 2.32–3.02 | 20.4–28.4 | 8.8–9.5× |
| | | Rigid + affine, standalone fit (SNSX) | 2.93 | 28.70 | 10.0× |
| | | Forward and inverse field ({func}`~fastwarp.compose_field`) | 0.19–1.00 | 0.31–1.21 | 1.2–1.6× |
| | | Lanczos re-warp ({func}`~fastwarp.apply_transforms`) | 0.38–1.01 | 2.67–8.17 | 5.2–7.9× |

With ANTsPy 0.6.3's bundled ANTs (v2.5.1.post95), ANTs took about 1.5 times as long on the RTX
4090 machine, so the speed-up was about 1.5 times larger. To time FastWarp on your own machine,
without ANTs and without downloading data, run `fastwarp bench` (see
[Command line](cli.md#bench)): it registers built-in synthetic volumes and prints the machine it
ran on.

## Detailed results

Every measure per machine, run and dataset; filter with the lists and sort with the column
headings. Accuracy, agreement and Dice rows are means over pairs; times, linear fits and
post-processing are medians. In agreement rows and in the distance and difference rows of linear
fits and post-processing, the FastWarp column compares FastWarp with ANTs and ANTs vs ANTs
compares two ANTs runs. The rigid linear fits put the template onto a subject and cannot scale,
hence their landmark error of 13 to 14 mm; the rigid multi-start may settle in another optimum
than ANTs' rigid fit.

```{raw} html
<div id="fw-results" class="fw-results" data-csv="_static/benchmarks/results.csv">
<p><a href="_static/benchmarks/results.csv">Download the results (CSV)</a></p>
</div>
```

## What is measured

Each pair is registered by FastWarp on the GPU and by `antsRegistration` on the CPU, from the
same files with the same recipe. Per pair and engine:

| Measure | What |
| --- | --- |
| Labels | Dice and Jaccard per structure; 95th-percentile Hausdorff distance (HD95) and average symmetric surface distance (ASSD); each averaged per group (cortical, subcortical, deep nuclei) |
| Landmarks | error (mm) per anatomical fiducial |
| Regularity | fraction of voxels with a Jacobian determinant ≤ 0 (folding); its minimum, 1st percentile, median and maximum inside the fixed brain mask |
| Agreement | RMS, mean, 95th percentile and maximum of the difference between the two engines' forward fields inside the brain mask; Dice between the label maps they warp; the same between two ANTs runs |
| Time | registration, linear fits and post-processing ([Timings](#timings)) |

`report` gives each engine's mean and SD, the mean paired difference FastWarp minus ANTs with a
95 % percentile bootstrap CI (10 000 resamples, fixed seed) and the two-sided Wilcoxon
signed-rank p. Pairs share subjects, so read CIs and p-values as descriptive.

## Datasets

Every file is downloaded from the address below and checked against a SHA-256 pinned in
`benchmarks/accuracy/pins.json`; none is stored in the repository. Licences were read on the
primary sources on 2026-11-12; quotes are verbatim.

| Key | Ground truth | Images | Subjects | Download | Default |
| --- | --- | --- | --- | --- | --- |
| `mindboggle` | manual cortical (DKT31) and subcortical labels | 1.5 T T1w, skull-stripped, 1 mm | 20 | 0.42 GB | yes |
| `deep7t` | manual STN, SN, RN, GPe, GPi masks | 7 T MP2RAGE T1w, skull-stripped, 0.7 × 0.64 × 0.64 mm | 10 | 2.85 GB | yes |
| `snsx` | 32 anatomical fiducials (AFIDs) | 7 T MP2RAGE T1w, 0.7 mm | 32 | 1.09 GB | yes |
| `lhscpd` | 32 anatomical fiducials (AFIDs) | 1.5 T contrast-enhanced T1w | 40 | 0.34 GB | optional |
| `ixi_t1`, `ixi_t2` | none (multimodal check, see [Multimodal check](#multimodal-check)) | 1.5 T T1w and T2w of one session | 10 | streamed, not stored | optional |

:::{dropdown} Mindboggle-101, OASIS-TRT-20 (cortical and subcortical labels)
- Source: Mindboggle-101 on OSF, <https://osf.io/nhtur/>: `OASIS-TRT-20_volumes.tar.gz`
  (<https://osf.io/download/tyvhs/>, 408 MB; only each `t1weighted_brain.nii.gz` is extracted)
  and `OASIS-TRT-20_DKT31_CMA_labels_v2/OASIS-TRT-20-<n>_DKT31_CMA_labels.nii.gz`
  (<https://osf.io/zevma/>, 20 files of about 350 kB).
- Images: 20 healthy adults of OASIS-1 (Marcus et al. 2007), 1.5 T MP-RAGE, skull-stripped,
  256 × 256 × 160 voxels of 1 mm, the grid of the labels.
- Ground truth: DKT31 cortical labels (31 regions per hemisphere), FreeSurfer's automatic labels
  "manually edited … to conform to the DKT protocol" (Klein and Tourville 2012), and 16
  subcortical structures that the provider calls "manually labeled" (protocol not documented).
  The automatic `aseg` part of `labels.DKT31.manual+aseg.nii.gz` is not used.
- Licence: README: "All labeled data, including nifti volumes (nii), vtk surfaces (vtk), and
  FreeSurfer files (mgh, etc.) for each scanned "GROUP" … are licensed under a by-attribution
  Creative Commons License" (<http://creativecommons.org/licenses/by/4.0>); "The manually labeled
  subcortical portions of the "WholeBrain" OASIS-TRT-20 labels are licensed under a similar
  Creative Commons License" (<http://creativecommons.org/licenses/by-nc-nd/4.0>);
  `README_subcortical_labels.txt`: "released under a different Creative Commons License
  (http://creativecommons.org/licenses/by-nc-sd/4.0)" (sic). The OSF component shows CC BY 4.0;
  we follow the stricter statement (subcortical labels non-commercial, no derivatives). OASIS-1:
  "OASIS data are provided for non-commercial, academic research purposes only"
  (<https://sites.wustl.edu/oasisbrains/>), acknowledgement "Data were provided [in part] by
  OASIS"; treat the images as non-commercial research data too.
- Cite: Klein A, Tourville J (2012), *Front Neurosci* 6:171, doi:10.3389/fnins.2012.00171;
  Marcus DS et al. (2007), *J Cogn Neurosci* 19(9):1498–1507, doi:10.1162/jocn.2007.19.9.1498.
:::

:::{dropdown} 7 T deep nuclei (STN, SN, RN, GPe, GPi)
- Source: Isaacs et al. (2020) on OSF, <https://osf.io/4nrku/>, `dataset/osf_dataset.tar.gz`
  (<https://osf.io/download/59kjv/>, 2.85 GB). Only the 7 T part (122 MB) is extracted:
  `<id>_7T_WB_MP2RAGE_STD_BET.nii.gz`, the brain mask `<id>_7T_WB_INV2_e1_M_STD_BET_mask.nii.gz`
  and `Masks/<structure>/calc/<id>_7T_<structure>_<L|R>_AA-BI_conj.nii.gz`.
- Images: 10 healthy young adults, 7 T MP2RAGEME, T1w on 234 × 320 × 320 voxels of
  0.7 × 0.64 × 0.64 mm; the masks share that grid (one sequence, no registration between
  contrasts). The 3 T part is not used: its masks lie on a separate T2\*-weighted scan.
- Ground truth: STN, SN, RN, GPe, GPi, left and right, drawn by hand by two raters; `AA-BI_conj`
  holds the voxels both included.
- Licence: data availability statement: "All anonymized data and analysis scripts are available
  from https://osf.io/4nrku/, under the terms of the Creative Commons Attribution License and
  complies with the rules of the General Data Protection Regulation (EU) 2016/679." The OSF
  project shows no licence.
- Cite: Isaacs BR et al. (2020), *PLoS One* 15:e0236208, doi:10.1371/journal.pone.0236208.
:::

:::{dropdown} SNSX: AFIDs on 7 T images (landmarks)
- Source: OpenNeuro ds004470 version 1.0.1,
  <https://openneuro.org/datasets/ds004470/versions/1.0.1> (its snapshot links).
- Images: 32 healthy adults (20–70 years), 7 T MP2RAGE T1w, 224 × 342 × 342 voxels of 0.7 mm,
  background set to zero by the provider.
- Ground truth: the 32 AFIDs fiducials (Lau et al. 2019) in `derivatives/afids_groundtruth`
  ("Placed each point within 3D Slicer, in subject space"), the mean of three placements; rater
  accuracy within 1–2 mm (Taha et al. 2023).
- Template: MNI ICBM 2009c nonlinear asymmetric, 1 mm, from TemplateFlow
  ([`tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz`](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz),
  [`..._desc-brain_mask.nii.gz`](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz)),
  with the AFIDs of `tpl-MNI152NLin2009cAsym_res-01_desc-groundtruth_afids.fcsv` in
  <https://github.com/afids/tpl-MNI152NLin2009cAsym> (commit `a44e5a7`, placed on an image with
  the same MD5). Template licence: "Permission to use, copy, modify, and distribute this
  software and its documentation for any purpose and without fee is hereby granted, provided
  that the above copyright notice appear in all copies." AFIDs: "All anatomical landmark
  coordinate data released here (i.e., *.fcsv extension) are under a CC-BY-4.0 license"
  (<https://github.com/afids/afids-data>).
- Licence: CC0 1.0 Universal (`LICENSE`; `"License": "CC0"` in `dataset_description.json`); no
  data-use agreement.
- Cite: Lau JC et al. (2020), *Hum Brain Mapp* 41:4500–4517; Taha A et al. (2023), *Sci Data*
  10:449, doi:10.1038/s41597-023-02330-9; Lau JC et al. (2019), *Hum Brain Mapp* 40:4163–4179,
  doi:10.1002/hbm.24695; Fonov V et al. (2011), *NeuroImage* 54:313–327,
  doi:10.1016/j.neuroimage.2010.07.033.
:::

:::{dropdown} LHSCPD (optional) and IXI (optional, multimodal check)
- LHSCPD: OpenNeuro ds004471 version 1.0.1 (CC0, same AFIDs layout as SNSX), 40 patients with
  Parkinson's disease before deep brain stimulation surgery, gadolinium-enhanced 1.5 T T1w. Not
  in the default run, as contrast enhancement makes the images unlike the template. Cite Abbass M
  et al. (2022), *Brain Struct Funct* 227:393–405, and Taha et al. (2023).
- IXI: <https://brain-development.org/ixi-dataset/>, `IXI-T1.tar` and `IXI-T2.tar`
  (<https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/>), streamed; only the T1w and
  T2w of the first ten Guy's Hospital subjects (Philips 1.5 T, whole head) are extracted.
  Licence: "This data is made available under the Creative Commons CC BY-SA 3.0 license"
  (<https://creativecommons.org/licenses/by-sa/3.0/legalcode>). IXI publishes no checksums: to
  pin, stream each archive twice (`pin --dataset ixi_t2`) from two networks or on two days over
  valid HTTPS and take the SHA-256 only when both agree. Until then the pins are placeholders
  that `fetch` refuses.
:::

:::{dropdown} Considered and not used
| Dataset | Why not (or how to add it) |
| --- | --- |
| LPBA40 (40 subjects, 56 manually labelled structures; Shattuck et al. 2008) | Download from LONI after registering and accepting the LONI Research License; no anonymous download to pin. |
| IBSR18 (18 subjects, manual subcortical and cortical labels) | NITRC requires a log-in for the download ("The tool/resource administrator has requested that you log in to download this file", checked 2026-11-12); licence "Free for non-commercial use only". |
| CUMC12, MGH10 (Klein et al. 2009) | No current primary download location found. |
| AFIDs-OASIS, AFIDs-HCP | The fiducials are CC BY 4.0, but the images need the OASIS or HCP data-use agreement. |
| Hammers adult atlases (30 subjects, 95 regions including substantia nigra) | Registration and licence agreement at brain-development.org. |
| CIT168, ATAG, MNI PD25 | Templates with probabilistic or template-space labels; no individual subjects with their own manual labels. |
| Mindboggle `labels.DKT31.manual+aseg` subcortical part | FreeSurfer's automatic `aseg`, not manual. |
| The 3 T part of the Isaacs et al. (2020) archive | Masks on the grid of a separate T2\*-weighted scan, not of the T1w. |
| AHEAD (Alkemade et al. 2020), MASSP training data (Bazin et al. 2020) | Not checked in depth; the 7 T set above covers the same structures with an anonymous download. |
:::

## Running it

Python 3.13 (ANTsPy has no 3.14 wheels yet) and a GPU; the `benchmark` dependency group adds
`scipy` and `matplotlib` to the `ants` group. Run from a clone; for results you report, check
out a release tag. `--no-config` below skips the repository's `[tool.uv]` settings (the
unpinned constraint `scipy>=1.15`, which `--require-hashes` rejects, and the `exclude-newer`
cutoff); the hashes are still required.

```bash
git clone https://github.com/WyssCenter/fastwarp && cd fastwarp
export UV_PYTHON=3.13
uv sync --locked --no-install-project --group benchmark
# FastWarp of this checkout (needs the Rust toolchain of rust-toolchain.toml):
uv run --no-sync maturin develop --uv --release
# or the released wheel from PyPI, checked against its pinned hashes:
uv pip install --no-config --require-hashes --no-deps --only-binary :all: -r benchmarks/fastwarp-pypi.txt
uv run --no-sync python -c "import fastwarp; print(fastwarp.__version__, fastwarp.gpu_info())"
```

Without `--ants-dir` the benchmark runs the ANTs bundled with ANTsPy. To run ANTs 2.6.5 as in
the [results](#results), download its release for your system from
<https://github.com/ANTsX/ANTs/releases/tag/v2.6.5>, check its SHA-256 (see the run details),
and point `--ants-dir` at its `bin` folder. Data and work folders must be outside the
repository, in paths without spaces.

```bash
B="uv run --no-sync python -m benchmarks.accuracy"
D="--data $HOME/fastwarp-bench/data --work $HOME/fastwarp-bench/work"
A="--ants-dir $HOME/fastwarp-bench/ants-2.6.5/bin"
$B list                                          # datasets, sizes, default pair counts
$B fetch --data $HOME/fastwarp-bench/data        # download, verify, extract (4.4 GB)
$B run --quick $D $A --ants-version 2.6.5        # one pair per dataset
$B plan --work $HOME/fastwarp-bench/work         # time left, from the --quick pairs
$B run $D $A --ants-version 2.6.5                # registrations, both engines
$B run --engine ants_repeat $D $A --ants-version 2.6.5   # ANTs again, another seed
$B linear $D $A                                  # linear fits (snsx)
$B post $D $A                                    # fields, re-warp
$B evaluate $D
$B report --work $HOME/fastwarp-bench/work
```

- Options (see `--help`): `--dataset KEY`, `--pairs N`, `--recipe`, `--engine` (`fastwarp`,
  `ants`, `ants_repeat`), `--threads N`, `--adapter NAME`, `--iso-mm` (default 1.0),
  `--retry-failed`, `--gzip` (`post`), `--no-surface` (`evaluate`), `--keep-archives`
  (`fetch`).
- Every step resumes, and a changed recipe or grid redoes a pair. An error in one pair is
  recorded and the others go on; `evaluate` retries failed pairs on its next run. A lock file
  stops two runs from sharing a work folder.
- `environment.json` and every record hold the versions (FastWarp, ANTs, ANTsPy, NumPy, SciPy,
  Python), OS, GPU, CPU and cores, thread settings, the benchmark's git commit, recipe and grid.
- `evaluate` writes per-pair CSVs and `report` the tables (`summary.md`, with the machine) and
  their CSVs under `<work>/results/<recipe>/`; `multimodal` writes `<work>/results/multimodal/`.
- `report` also writes `results_rows.csv`, the rows of the [detailed results](#detailed-results).

On the RTX 4090 machine `run` and `run --engine ants_repeat` took about 2.3 h each and the
other steps about 30 min; on the RTX PRO 6000 machine 3.9 and 3.8 h and about 50 min; on the
Arc 140V laptop `run` and `run --engine ants_repeat` took about 10 h each and the other steps
about 50 min. Nearly all of it is ANTs.
Without `ants_repeat` there is no ANTs vs ANTs agreement, and the run takes about half as
long. Run on a machine that does nothing else, without `--threads`. Disk: 1.6 GB of data,
4.5 GB at the peak (the 7 T archive is deleted after extraction unless `--keep-archives`),
about 60 MB of transforms per pair; `post` writes about 1 GB per 7 T pair and deletes it. RAM:
about 4 GB; a pair that does not fit the GPU (`fastwarp.fits_gpu`) is skipped.

## Method details

### Pairs and inputs

- Pairs: `mindboggle` and `deep7t` register subjects onto each other, as in Klein et al. (2009),
  in rings: subject *i* onto subject *i + k* (natural order) for *k* = 1, 2, …; the default
  *k* = 1 gives 20 and 10 pairs, every subject fixed once and moving once. `snsx` and `lhscpd`
  register each subject onto the MNI 2009c template and move the template's fiducials into the
  subject through the forward transform (error in mm, subject space); default the first 20
  subjects, `--pairs 32` for all of SNSX.
- Inputs: the fixed image is cropped to its non-zero voxels plus 10 (skull-stripped datasets),
  the fixed and moving images are resampled linearly to 1 mm isotropic when their spacing
  differs, and both engines read these same files, so they register on the same grid. Labels,
  masks and landmarks stay the original files. T1w only; no bias-field correction or histogram
  matching; winsorising to the [0.005, 0.995] quantiles in both engines.

### Recipe

`--recipe cohort` (default) is `fastwarp.cohort_recipe(1)`, FastWarp's default; ANTs runs the
identical schedule (`--verbose 1` only prints the stage times), pinned by
`tests/test_benchmark_recipes.py`:

```{literalinclude} _includes/ants-cohort-command.txt
:language: text
```

| `--recipe` | What both engines run |
| --- | --- |
| `syn-sh` | `antsRegistrationSyN.sh -t s` of ANTs 2.6.5 below its "large image" size: `cohort` with `SyN[0.2,3,0]` and CC radius 2 (`SYNGRADIENTSTEP=0.2`, `CCRADIUS=2`, lines 23 and 26 of `Scripts/antsRegistrationSyN.sh` at tag `v2.6.5`; older versions used 0.1 and 4) |
| `cohort-mi` | `cohort` with dense Mattes MI, 32 bins, in the SyN stage: `MI[fixed,moving,1,32]` for `CC[fixed,moving,1,4]` |
| `antspy-syn`, `synquick-s` | `ants.registration(fixed, moving)` with its defaults or with `type_of_transform="antsRegistrationSyNQuick[s]"`, through `fastwarp.ants.registration` and through ANTsPy in a child process, both with `write_composite_transform=True` and seed 20260910; no `--ants-dir` and no `linear` step |

`--engine ants_repeat` registers each pair with ANTs again with seed 20260911; `evaluate`
compares the two ANTs runs like FastWarp with ANTs (`ants_vs_ants_*` in `agreement.csv`) and
refuses when they used different ANTs versions.

ANTs runs as a child process, one at a time and never alongside FastWarp, in double
precision: ANTsPy's bundled `antsRegistration`, or another installation with `--ants-dir`
(`--ants-version 2.6.5` refuses any other version). With more than one thread ANTs is not
repeatable even with a fixed seed; FastWarp is deterministic on one GPU.

### Multimodal check

IXI has no labels, so each T2w, aligned rigidly to its T1w once (ANTsPy `Rigid`, Mattes MI,
seed 20260910), is registered onto the MNI 2009c T1w template with `cohort-mi` (`--dataset
ixi_t2`) and compared with the `cohort` registration of the T1w (`--dataset ixi_t1`):
`multimodal` reports the field difference (RMS, mean, 95th percentile, maximum) inside the
template's brain mask against the same engine's T1w warp (`vs_own`, paired) and each engine's
(`vs_ants`, `vs_fastwarp`, means only).

### Evaluation

Both engines' outputs go through the same ANTsPy calls:

- labels and structure masks are warped onto the cropped native grid of the fixed labels with
  `nearestNeighbor` (7 T masks one by one); only structures in the fixed reference are scored,
  a lost structure gets Dice 0 (`missing_<group>` in `pairs.csv`), a group's value is the mean
  over its structures;
- the forward composite becomes one displacement field (`antsApplyTransforms -o [field.nii.gz,1]`);
  a fixed landmark *p* moves to *p* + *u*(*p*) with trilinear interpolation, as in
  `antsApplyTransformsToPoints` (`.fcsv` RAS converted to LPS); landmark files must share all
  labels;
- the Jacobian determinant uses central differences in physical units; surface distances use
  6-connected boundary voxels and the Euclidean distance transform; HD95 is the larger directed
  95th percentile, ASSD the mean of both directions.

### Timings

Every record holds its machine and software (`environment`). `report` gives medians and quartiles
over pairs; ANTs / FastWarp is the median of per-pair ratios over pairs that ran on the same
machine, software and thread setting.

| Step | FastWarp | ANTs |
| --- | --- | --- |
| `run`: `linear_s`, `syn_s` | the engine's stage times | `Elapsed time (stage n)` of the `--verbose 1` log: stages 0 and 1, stage 2 |
| `run`: `total_s` | opening the GPU, resampling, preprocessing, both stages, warping the moving image, writing the transforms | `Total elapsed time`: the stages and their set-up, without reading or writing |
| `run`: `wall_s` | the `register_syn` call, images already read | the whole process (ANTsPy recipes: also starting Python) |
| `linear` | one `fastwarp.linear_session`: preparation (opening the GPU, uploading, centre of mass), rigid, affine from the rigid result, and a rigid multi-start (0°, ±15° about x and z, two best refined) | a rigid-only process, then an affine-only one from its result; each stage's `Elapsed time`; no multi-start |
| `post` | `compose_field` of `Composite.h5` and `InverseComposite.h5`; `apply_transforms` with `lanczosWindowedSinc` | `antsApplyTransforms --float 1` |

A missing log line leaves a value empty (reason in `timings.note`); nothing is estimated.
`linear` also reports each fit's landmark error and its distance from the ANTs fit over the
fixed brain mask (the multi-start against the ANTs rigid fit). `post` gives both tools the same
composites (FastWarp's), so its differences, about 1e-5 mm, compare the tools, not the
registrations; it reads the inputs once, untimed, times reading and writing uncompressed
`float32` `.nii` (`--gzip` adds `.nii.gz` rows), then compares and deletes the outputs.

**Threads.** By default both engines use all cores: the steps remove the limiting variables
(`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`, `NSLOTS`, `ITK_NUMBER_OF_THREADS_ENV_LIST` and the names
it lists, `RAYON_NUM_THREADS`, `RAYON_RS_NUM_CPUS`) and record the caller's values. `--threads N`
sets `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=N` for ANTs and `RAYON_NUM_THREADS=N` for FastWarp's
CPU work; timings with different settings are reported apart.

## Supply chain

- Downloads are HTTPS only, redirects included, into a `.part` file (or, for IXI, a staging
  folder the archive is streamed into) that is moved into place only when size and SHA-256
  match the pin; a mismatch deletes it and stops. A broken download resumes with an HTTP range
  request; a server that restarts from the beginning stops the fetch.
- Archives are extracted member by member: only the selected members, only regular files, names
  and paths checked to stay inside the data folder; links and devices are refused; no
  permissions are taken from the archive.
- `pins.json` was made by streaming every file through SHA-256 and comparing with the hashes the
  hosts publish (OSF file metadata; the git-annex keys `SHA256E-s<size>--<sha256>` of the
  OpenNeuro version 1.0.1). `fetch` refuses a `"sha256": null` placeholder. `pin --dataset KEY`
  prints the SHA-256 and size of unpinned files, to be checked against the host and written into
  `pins.json` by hand; `pin --all` re-checks every pin.

## References

- Avants BB et al. (2008). Symmetric diffeomorphic image registration with cross-correlation.
  *Med Image Anal* 12:26–41, doi:10.1016/j.media.2007.06.004.
- Klein A et al. (2009). Evaluation of 14 nonlinear deformation algorithms applied to human brain
  MRI registration. *NeuroImage* 46:786–802, doi:10.1016/j.neuroimage.2008.12.037.
- The dataset citations are listed with each dataset above.
