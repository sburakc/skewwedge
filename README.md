# skewwedge: skew-incident plane wave on a wedge with different face impedances

> Repository: https://github.com/sburakc/skewwedge. Code archive (release v1.0.1): https://doi.org/10.5281/zenodo.24734787. Data archive: https://doi.org/10.5281/zenodo.24660186. The Python import name is `skewwedge`.

This repository holds the code of the accompanying article (see `CITATION.cff`):
*Diffraction of a skew-incident plane wave by a wedge with different face impedances: a posteriori tests and finite element verification*. The data of the article (error survey of 1 000 cases, the cases of Tables 1 to 4, validation of FEM-PML and of
the exact library, data of the figures, 48 additional cases with low face impedance) are archived separately; see `DATA_CARD.md`.

## Problem and conventions

The edge of the wedge lies on the z axis. The faces are at φ = ±Φ, the field region is |φ| < Φ, and π < 2Φ ≤ 2π. The faces have
the surface impedances Z₊ and Z₋ (Leontovich condition). They enter the code through the angles θ± with

    sin θ± = Z0 / Z±,

where Z0 is the impedance of free space. A face can also be perfectly conducting (`"PEC"`). The incident plane wave is

    [E_z, Z0 H_z] = [e0, h0] exp(j k_t ρ cos(φ − φ0)) exp(−j k_z z),   k_t = k sin β,  k_z = k cos β,

with the angle β between the direction of incidence and the edge (β = π/2: normal incidence). The time factor exp(jωt) is
suppressed. All lengths are in wavelengths (λ = 1); no frequency is needed. The field is given by the Sommerfeld integral of the
spectrum S = [s_e, s_h], and the diffraction coefficient is D(φ) = e^{−jπ/4} [S(φ − π) − S(φ + π)] / √(2π), with the diffracted field
u_d ≈ D(φ) exp(−jκ)/√κ for large κ = k_t ρ. The article gives the full formulation.

## Contents

```
src/skewwedge/
  exact/       exact classes in arbitrary precision (mpmath): Maliuzhinets function, Class 1 (normal incidence, NormalIncidence),
               Classes 2 and 3 (skew incidence, SkewIncidence), Class 4 (unit impedance, UnitImpedanceMp / UnitImpedanceNp),
               Sommerfeld integrals of the field, closed-form references (PEC half-plane, plane reflection), a posteriori tests
  spectral/    spectral solver of the general wedge (numpy, double precision): vector Fredholm equation of the second kind (core.Wedge),
               field on the Sommerfeld contour (field), adaptive contour (adaptive_field), wedge with one PEC face (mirror),
               diffraction coefficient and far field (far_field), a posteriori tests (a)-(c) (aposteriori) and (d) (cauchy_test)
  fem/         FEM-PML second solver (NGSolve, high-order H1; independent of the exact and spectral solutions), extraction of D from
               the FEM far field (pole model with image poles), runner of one FEM solution in a separate process (run)
  survey/      sampling plan of the 1 000-case error survey (scrambled Sobol sequence, seed 20261127) and its shared settings
examples/      one-call examples (below)
tests/         quick self-tests
```

The four a posteriori tests of the article are (a) the residual of the functional equations, (b) a count of the poles in the basic
strip, (c) the growth of the spectrum at infinity (indicator G and edge exponent), all in `spectral/aposteriori.py`, and (d) the
pointwise Cauchy residual in the rectangle of test (b), in `spectral/cauchy_test.py`. The tests are necessary conditions with empirical
thresholds and a finite resolution. They do not bound the error of the field for an arbitrary spectrum. The article gives their
definitions, thresholds and measured limits.

## Installation

Tested with Python 3.13.13 and the versions in `requirements.txt` (macOS arm64). In the unpacked folder:

```
python3.13 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install .                # the package skewwedge; add [fem] for NGSolve: python -m pip install ".[fem]"
```

The exact and spectral parts need only numpy, scipy and mpmath. NGSolve is needed only for `skewwedge.fem` and `examples/fem_case.py`.

## Quick test (one core, about 6 s)

```
python tests/test_quick.py             # or: python -m pytest tests -q
```

It checks the spectral solver against Class 2, the residual of an exact class, the tests (a)-(c) and (d) and the two contours for case C1, a
wedge with one PEC face and the reproducibility of the survey plan.

## Examples

All times were measured on one core of an Apple M5 Max (macOS).

| Command | What it does | Time |
|---|---|---|
| `python examples/spectral_case.py` | case C1: spectrum, near field at (λ, 0), D(0), a posteriori tests; checks the values of Table 3 | 0.2 s |
| `python examples/exact_classes.py` | Classes 2, 4 and 1 against the spectral solver (differences 10⁻¹⁵ level) | ≈ 40 s |
| `python examples/fem_case.py [nthreads]` | FEM-PML for C1 (367 634 degrees of freedom) against the spectral solver at (λ, 0); needs NGSolve | 14 s, 3 GB |
| `python examples/read_dataset.py ARCHIVE` | reads the data archive and prints the main statistics of the error survey | < 1 s |
| `python examples/map_case.py ARCHIVE [no]` | recomputes the spectral solution and the a posteriori tests of a general case of the survey and compares them with the stored record | ≈ 1 s |

`ARCHIVE` is the unpacked data archive (the folder that holds `survey/`, `survey_pilot/`, `benchmarks/`, `aposteriori_tests/`, `figures/` and `low_impedance/`).

Minimal use of the spectral solver:

```python
import numpy as np
from skewwedge.spectral.core import Wedge
from skewwedge.spectral import field, far_field, aposteriori, cauchy_test

k = Wedge(Phi=3*np.pi/4, beta=np.radians(50), phi0=0.7, upper=0.9 + 0.3j, lower=0.5 - 0.2j, e0=1.0, h0=0.3 - 0.6j)
e, h = field.field(k, 1.0, 0.0)                 # total field [E_z, Z0 H_z] at rho = lambda, phi = 0
D = far_field.D_direct(k, np.array([0.0]))      # diffraction coefficient [D_e, D_h]
print(aposteriori.aposteriori(k, k.S_strip)["summary"])      # tests (a)-(c)
print(cauchy_test.cauchy_test(k, k.S)["E_d"])                # test (d), passes if <= 1e-9
```

`upper` and `lower` are θ₊ and θ₋ (complex), or `"PEC"` for the lower face.

## Reproducing results of the article

- **Tables 1 to 4**: the stored inputs and outputs are in `benchmarks/` of the data archive; `examples/spectral_case.py`,
  `examples/exact_classes.py` and `examples/fem_case.py` recompute the main entries.
- **Error survey (Tables 5 and 6, map figure)**: `skewwedge.survey.plan.generate()` returns the 1 000 cases of the plan. For a case
  `d`, `skewwedge.survey.common.fem_problem(d)` and `common.get_settings(d, label, "A_scaled")` give the input of a FEM-PML run
  (`skewwedge.fem.run`), and `skewwedge.spectral.core.Wedge` gives the spectral solution. The batch drivers of the survey are not
  part of this repository; their outputs are the data archive.
- **Validation of FEM-PML and of the exact library, figures**: the stored results are in `benchmarks/` and `figures/` of the data
  archive (`DATA_CARD.md` lists which file belongs to which part of the article).
- **A posteriori tests (Sec. 4.2)**: the stored results of tests (a) to (d), of the negative controls and of the constructed spectra
  are in `aposteriori_tests/` of the data archive; `skewwedge.spectral.aposteriori` and `skewwedge.spectral.cauchy_test` recompute them.

## Licences and citation

- Code: MIT (`LICENSE`).
- Data: CC BY 4.0 (`LICENSE-DATA.md`).
- Please cite the article given in `CITATION.cff`.
