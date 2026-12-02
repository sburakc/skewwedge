# Data card: skewwedge data archive, version 1.0.1

> Zenodo record: https://doi.org/10.5281/zenodo.24660186 (version 1.0.1; all versions: https://doi.org/10.5281/zenodo.24657622). Licence: CC BY 4.0 (`LICENSE-DATA.md`). Code: MIT (`LICENSE`). Citation: `CITATION.cff`.

## Summary

The archive holds the data of the article *Diffraction of a Skew-Incident Plane Wave by a Wedge With Different Face Impedances:
A Posteriori Tests and Finite Element Verification*: the error survey of FEM-PML over 1 000 cases (600 exact cases and 400 general
wedges with two impedance faces), its pilot run of 100 cases, the benchmark cases behind Tables 1 to 4, the validation of FEM-PML and
of the exact library, the data of the near-field and map figures, and 48 additional general cases with low face impedance,
0.05 ≤ |Z±|/Z0 ≤ 0.85. It has 67 files and 69.0 MB (62 data files, `DATA_CARD.md`, `LICENSE-DATA.md`, `MANIFEST.json`, `SHA256SUMS`, `conversion_check.json`).

The fields were computed with three independent methods: the exact classes (`skewwedge.exact`, mpmath), the spectral solver
(`skewwedge.spectral`, double precision) and FEM-PML (`skewwedge.fem`, NGSolve). The code that reads and recomputes the data is the
repository `skewwedge` (`README.md`).

## Conventions

- Lengths in wavelengths (λ = 1). Angles in radians, except names ending in `_deg`. No frequency is used.
- Faces at φ = ±Φ; `upper` is the face φ = +Φ and `lower` the face φ = −Φ. A face is given by θ with sin θ = Z0/Z (`theta_upper`,
  `face_upper`, ...), by `Z_over_Z0` where stated, or by the string `"PEC"`.
- Incident wave [E_z, Z0 H_z] = [e0, h0] exp(j k_t ρ cos(φ − φ0)) exp(−j k_z z), k_t = k sin β, time factor exp(jωt). Class 1
  (normal incidence) is scalar with one component (`polarization` E or H).
- `amplitude` is the normalization a0 of the article. A field difference ε is max over the points of max(|e − e_ref|, |h − h_ref|)/a0.
- Complex numbers are stored as [real, imaginary] pairs in JSON and as complex128 in npz.
- FEM-PML settings: `base` = degree p = 12, mesh size 0.3λ, 60 refined rings at the edge, PML from R_i = 2.25λ, thickness 1.5λ,
  strength A = 3; in the survey (`settings_rule` = `A_scaled`) A is scaled as 3/sin β. The budget runs are `p_1` (p = 11), `pml`
  (A multiplied by 0.8), `L40` (40 rings) and `h025` (mesh size 0.25λ). The budget δ_F is the largest change of the field among them,
  measured as ε (`delta_F7` on the 7 plan points, `delta_F_dense` on all 41 points; `dF7`, `dF_dense` per run).

## File formats

| Extension | Content |
|---|---|
| `.json` | one JSON document |
| `.jsonl.gz` | gzip-compressed JSON lines; one line per record: `{"file": <record name>, "data": <record>}` |
| `.npz` | numpy archive; array names `<record name>/<array>`; `<record name>/meta` is a JSON string with the run diagnostics |

The record names keep the case number of the plan: `case_0123`, `fem_0123`, `fem_0123_p_1`, `eps41_0123`, `reference_0123`
(exact cases), `zz_0123` (general cases), `dz_0012` (low-impedance cases).

## Contents

| File | Records | Size (MB) | Content | Article |
|---|---|---|---|---|
| `survey/plan.json` | 1 000 cases | 1.34 | sampling plan: definition, seed 20261127, Sobol dimension, and every case with its parameters and its 7 plan points | Table 5 |
| `survey/plan_redraw.json` | 1 | < 0.01 | independent regeneration of the plan from the rules of the text: largest differences 0 | Table 5 |
| `survey/status.jsonl.gz` | 1 000 | 0.58 | status of each case (`valid`, `weak`, `out_of_scope_solver`), reasons, δ_F, Leontovich residual | Table 6 |
| `survey/fem_summary.jsonl.gz` | 1 000 | 3.52 | FEM-PML field at the 7 plan points (`y7_e`, `y7_h`), transition boundaries, budget terms, run diagnostics | Table 6 |
| `survey/fem_fields.jsonl.gz` | 5 000 | 5.57 | raw FEM-PML fields of the five runs of each case (`base`, `p_1`, `pml`, `L40`, `h025`) on the 7 and 34 points | Table 6 |
| `survey/fem_far_fields.npz` | 600 | 39.38 | FEM-PML field of the exact cases on ρ = 3λ … 7λ (41 radii) and angles with step ≤ 5° (`rho`, `phi`, `e`, `h`) | Sec. 6 |
| `survey/exact_reference.jsonl.gz` | 600 | 1.45 | exact field at the 7 plan points and exact diffraction coefficient (`D_e`, `D_h`); precision and timing | Table 6 |
| `survey/spectral_reference.jsonl.gz` | 400 | 1.30 | general cases: input, a posteriori tests (a)(b)(c), spectral field at the 41 points (`u_e`, `u_h`), difference from FEM-PML (`eps41`, `ratio41`), perturbed inputs (`negative`) | Sec. 6.3 |
| `survey/eps41.jsonl.gz` | 600 | 2.22 | exact cases: error ε of FEM-PML at each of the 41 points (`eps41_point`), with the reference taken from the exact library at the 7 plan points and from the spectral solution elsewhere | Table 6, map figure |
| `survey/summary.json`, `survey/eps41_summary.json` | 1 + 1 | 0.05 | statistics of the survey (counts, medians, percentiles, largest values by group) | Table 6 |
| `survey/spectral_summary.json` | 1 | 0.12 | statistics of the spectral solver against FEM-PML in the 400 general cases | Sec. 6.3 |
| `survey/spectral_on_exact_cases.jsonl.gz` | 2 | 0.18 | spectral solver in 428 exact cases (a posteriori tests, size of the system) and the field on the faces with the adaptive contour | Sec. 6.3 |
| `survey/spectral_timing.json` | 1 | < 0.01 | wall and CPU time of the five largest systems (one process, one thread) | Sec. 4 |
| `survey_pilot/*` | 100 cases | 5.06 | pilot run with constant PML strength A (status, FEM summaries, raw fields, far fields of 61 exact cases, summary) | Sec. 6.3 |
| `benchmarks/table1_exact_classes.json` | 1 | 0.01 | largest differences between the spectral solver and the exact classes (spectrum, field) | Table 1 |
| `benchmarks/table1_D_exact_classes.json` | 1 | 0.04 | the same for the diffraction coefficient | Table 1 |
| `benchmarks/table1_class4.json` | 1 | 0.12 | Class 4 (unit impedance): spectrum, D, a posteriori tests, field, Leontovich residual | Table 1 |
| `benchmarks/table2_general.json`, `table2_general_extra.json`, `table2_settings.json` | 3 | 0.02 | general wedges C1 to C4, Y1, Y2: spectral solver against FEM-PML, settings | Table 2 |
| `benchmarks/table3_values.json` | 1 | 0.01 | representative values of D and of the near field (C1, C3, X2a, X3a) | Table 3 |
| `benchmarks/table4_D_summary.json`, `table4_D_cases.jsonl.gz`, `table4_D_fem_far_fields.npz` | 1 + 12 + 56 | 3.92 | diffraction coefficient fitted from the FEM-PML far field against the spectral solver (C1 to C4 and 8 cases of the map); raw FEM-PML far fields of the base and budget runs | Table 4 |
| `benchmarks/table4_D_diagnostics.json` | 1 | 0.05 | limit of the fitted coefficient for large κ, reciprocity pairs | Table 4, Sec. 6.2 |
| `benchmarks/D_pec_half_plane.json` | 1 | < 0.01 | D from FEM-PML against the exact PEC half-plane (61 angles, E and H) | Sec. 6.2 |
| `benchmarks/case866_mirror.jsonl.gz` | 12 | 0.11 | analysis of the ill-conditioned half-plane case 866 (one PEC face, β = 16.5°) and of the edge exponents | Sec. 4 |
| `benchmarks/fem_validation.jsonl.gz` | 3 | 0.05 | FEM-PML against the exact classes: normal incidence with convergence (A), skew incidence with the discriminating test on incorrect spectra (B), general wedges and the coupled code path at normal incidence (C) | Sec. 5 |
| `benchmarks/exact_library_tests.jsonl.gz` | 5 | 0.03 | tests of the exact library: normal incidence, skew incidence, negative tests, the case of Nepa et al. (2007), summary counts | Sec. 3 |
| `benchmarks/solver_symbolic_reduction.json` | 1 | 0.01 | symbolic (sympy) identities of the reflection matrix of the functional equations and its reductions to the exact classes | Sec. 4 |
| `benchmarks/solver_settings_survey.json` | 1 | 0.35 | settings of the spectral solver in the 400 general cases and in the mirror problems of the 172 cases with a PEC face | Sec. 4 |
| `benchmarks/solver_settings_scan.json` | 1 | 0.29 | scan of 300 random general cases (seed 2026): automatic settings, a posteriori tests and self-convergence of the spectral solver | Sec. 4 |
| `benchmarks/class4_closed_form.jsonl.gz` | 3 | < 0.01 | Class 4: checks of the closed form, form without logarithms, Leontovich residual | Sec. 3 |
| `benchmarks/class4_fem.jsonl.gz` | 6 | 0.02 | Class 4: FEM-PML against the closed form and the spectral solver (three cases, constant and scaled A) | Sec. 5 |
| `figures/near_field_C1.json` | 1 | 0.04 | field of case C1 on the circle ρ = λ (spectral solver) | near-field figure |
| `figures/map_points41.json` | 1 | 0.16 | budget and error of the exact cases on the 41 points | map figure |
| `low_impedance/*` | 48 cases | 0.97 | plan, status, FEM summaries (field at the 41 points), raw fields, summary, comparison of the settings with the 400 general cases of the map (`map_comparison.json`) and four exact half-plane checks at low impedance (`exact_checks.jsonl.gz`) | Table 6 (low \|Z\|) |
| `aposteriori_tests/abc_benchmark_cases.json` | 1 | 0.09 | tests (a), (b), (c) on the general cases C1 to C4 and on the negative controls N1 to N11 (corrupted inputs, missing or spurious poles, violated edge condition, coarse discretization); thresholds | Sec. 4.2 |
| `aposteriori_tests/abc_scope_limits.json` | 1 | 0.01 | tests (a)-(c) at the limits of the scope (grazing incidence, nearly PEC or PMC faces, low-loss and purely reactive faces, large |Im θ±|, small skew angle, Φ from 0.3π to 0.999π) | Sec. 4.2, 6.4 |
| `aposteriori_tests/d_implementation_check.json` | 1 | 0.02 | test (d) on spectra with one known extra pole (implementation check) | Sec. 4.2 |
| `aposteriori_tests/d_false_alarm_summary.json`, `d_false_alarms.jsonl.gz` | 1 + 6 | 0.38 | test (d) on correct solutions: C1 to C4, the 300-case scan, the 400 general and 600 exact cases of the survey, the 48 low-impedance cases (false alarms) | Sec. 4.2 |
| `aposteriori_tests/d_cancelling_pole_sets.json`, `d_tight_sets.json`, `d_complex_pole_sets.json`, `d_complex_pole_check.json` | 1 + 1 + 1 + 1 | 0.85 | constructed spectra with sets of extra real or complex poles whose moments cancel: which sets pass tests (a)-(d) and the largest field error that can pass | Sec. 4.2 |
| `aposteriori_tests/d_simple_perturbations.json`, `d_continued_spectra.json` | 1 + 1 | 0.38 | test (d) on simple perturbations (extra pole, shifted incident pole, pole pair) and on spectra corrupted by analytic continuation | Sec. 4.2 |
| `aposteriori_tests/d_exact_library.jsonl.gz` | 2 | 0.15 | test (d) on spectra of the exact library (mpmath), correct and corrupted | Sec. 4.2 |
| `aposteriori_tests/d_constructed_counterexample.json`, `d_counterexample_c_scan.json` | 1 + 1 | 0.09 | spectra constructed against test (d) (zero residual at its sample points) and the scan of their amplitude c | Sec. 4.2 |

The section numbers refer to the submitted version of the article.

## Status and points of a case

- A case of the survey is `valid` if δ_F ≤ 10⁻⁶ on the 41 points, `weak` if 10⁻⁶ < δ_F ≤ 10⁻⁴ and `out_of_scope_solver` (called
  "out of scope" in the article) otherwise. Out-of-scope cases are stored but excluded from the statistics. Version 1 has 994 valid,
  4 weak and 2 out-of-scope cases. A case is also `out_of_scope_solver` if a computation fails or if the PML term of the
  budget alone exceeds 10⁻⁶; this rule applies to two cases of the pilot run (constant A) and to no case of the survey.
- The 41 points of a case are the 7 points of the plan (ρ/λ = 0.1, 0.3, 0.6, 1, 1.2, 1.6, 2; the third point lies on a face) and
  34 points on the circles ρ/λ = 0.1, 0.3, 1 and 2 with 7, 7, 13 and 7 equidistant angles that include the faces.

`examples/read_dataset.py` of the repository reads the archive and prints the main statistics; they agree with the article (median of
ε in the 599 exact cases of the statistics 6.6·10⁻⁹, 95th percentile 1.2·10⁻⁸).

## Integrity

- `SHA256SUMS`: SHA-256 digest of every other file of the archive. Run `sha256sum -c SHA256SUMS` (on macOS `shasum -a 256 -c SHA256SUMS`)
  in the unpacked folder.
- `MANIFEST.json`: per file the number of records, the size and the number of checked values.
- `conversion_check.json`: the names of the data were translated from the internal names of the computation into English. Every file
  was read back and compared with its source: same structure, every number identical in type and value (6 020 579 numbers), every
  npz array identical byte by byte, 39 370 strings and 530 322 keys equal to their translation.

## Known limitations

- The FEM-PML budget δ_F is an indicator of the numerical error, not a strict bound.
- The a posteriori tests are necessary conditions with empirical thresholds.
- The survey covers |Z±|/Z0 ≥ 0.85 for the faces of the map and 0.05 ≤ |Z±|/Z0 ≤ 0.85 in the additional set; 0 < β ≤ π/2
  (the case π − β follows by the reflection z → −z).
- Timings and memory in the records were measured on one machine (Apple M5 Max) and depend on the load of the machine.

## Versions

- 1.0.1 (2026-11-29): `SHA256SUMS` no longer lists its own digest, and the file count above is corrected. The data files are
  identical to version 1.0.
- 1.0 (2026-11-29): first version.
