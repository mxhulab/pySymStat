# pySymStat Development Guide

## Layout and commands

pySymStat uses a `src` layout: the package is in `src/pySymStat/`, examples are
in `demo/`, documentation is in `doc/`, and the numerical experiment suite is
in `test/`. Packaging and the `localize` console entry point are declared by the
root `pyproject.toml`. Python `>=3.7` is required.

```bash
python -m pip install -e .
python -m pip install build
python -m build
localize -h
python demo/demo_conversion.py
python demo/demo_symmetry.py
```

The `demo/` scripts are focused executable examples. `test/run.sh` is a
long-running numerical experiment pipeline, not a unit-test runner: execute it
from `test/` after extracting/providing its expected data, and inspect the
generated summary. There is no configured pytest, lint, formatting, or typing
command. For focused changes, run the corresponding demo plus direct numerical
round-trip/invariance checks before the full experiment suite.

Do not commit generated distributions, egg metadata, extracted/generated test
data, caches, swap files, or documentation builds.

## Numerical representation

- Public quaternion helpers use scalar-first quaternions with component axis
  first: shape `(4, ...)`. Vector helpers use `(3, ...)`; set-level mean and
  variance APIs accept row-major samples shaped `(N, 4)` or `(N, 3)`.
- `q` and `-q` represent the same rotation. Distance, averaging, conversion,
  and symmetry logic must preserve this double-cover invariance.
- `quat_mult(q2, q1)` composes rotations so applying `q1` and then `q2` matches
  the product. `quat_rotate` applies the active rotation `q v q^-1`. Preserve
  broadcasting and always return floating-point arrays of the documented shape.
- Euler conversion follows RELION's Rot/Tilt/Psi convention in degrees.
  `euler_to_quat`/`quat_to_euler` operate on `(3, ...)`, while projection
  direction conversion uses Rot/Tilt `(2, ...)` and unit vectors `(3, ...)`.
  Test equivalence through matrices/vectors because Euler angles are non-unique.
- Normalize inputs/outputs where an algorithm requires unit quaternions or unit
  vectors. Guard clipping and tolerances near antipodal, identity, and polar
  cases; avoid exact floating-point equality.

## Distance, mean, and symmetry

`distance.py` implements arithmetic/geometric distances on `SO(3)` and `S2`,
including broadcast and pairwise modes plus quotient-space actions. Preserve
symmetry, zero self-distance, quaternion-sign invariance, output shape, and the
meaning of returned closest group element/representative.

`meanvar.py` implements means and supervised/unsupervised variances, plus
symmetry-aware `mean_variance_*_G` routines. Arithmetic means must remain unit
normalized and invariant to sample order and quaternion sign. Geometric means
are not implemented by the base mean helpers; do not silently substitute an
arithmetic result.

`symmetry/Symmetry` supplies group elements, Cayley/inverse tables, and real
irreducible representations for cyclic, dihedral, tetrahedral, octahedral, and
RELION icosahedral conventions. Changes must keep group closure, identity,
inverse, representation, and serialization verification intact.

The symmetry-aware mean/variance solver constructs a non-unique game (NUG) in
`NUG.py` and uses PICOS-backed optimization. Preserve objective scaling,
index-to-group-element correspondence, representative reconstruction, solver
tolerances, and deterministic interpretation of equivalent optima. Compare
costs and invariants with tolerances instead of requiring one exact group-index
solution.

`localize` reads/writes RELION STAR metadata to locate symmetry-related
subparticles. Preserve column names, angle units, coordinate/origin conventions,
symmetry convention, stable row ordering, and the Angstrom meaning of `--eps`.
