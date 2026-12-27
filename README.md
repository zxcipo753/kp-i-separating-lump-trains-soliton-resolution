# Orbital stability of separating KP-I lumps in the mass norm and an obstruction to finite soliton resolution

**Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669)) and **Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485))  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
December 28, 2026

[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Companion checks](verify.py)

## Results

The main theorems are on page 2. Theorem 1.1 treats any fixed finite list of fundamental KP-I lumps, including transverse boosts. In one common direction the velocities must be strictly increasing and the initial centers must have sufficiently large ordered gaps. After independent translations, the forward estimate controls both the profile error and the velocity errors. For energy solutions, the estimate in the mass norm requires only small initial L² error, with no upper bound on the initial energy. The energy norm has its own estimate.

Theorem 1.2 rules out, on a dense Gδ set of real energy data, a sum of finitely many pairwise separating fundamental lumps with fixed parameters, one free solution and a remainder tending to zero in L². This holds even on sequences with time tending to infinity in modulus. The proof adds a small, distant lump to create another simple zero of the conserved determinant. Free radiation contributes no zeros in the limit.

The mass statements also apply to strong limits of energy solutions as specified in Section 1. Section 9 gives local compactness in space for rough approximants. The paper leaves open collisions, bound clusters, general soliton resolution and a unique strong flow for arbitrary L² data. Appendix A concerns a separate line-wave problem.

## Reproduction

From the directory containing the seven files, check the distributed files before rebuilding.

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -B verify.py
/opt/homebrew/bin/tectonic main.tex
```

The manifest covers the six other files. Recompiling can change PDF metadata and the resulting checksum. The article has an inline bibliography and needs no external figures.

Run Python with assertions enabled. The standard-library tests cover rational Lax and lump identities, wheel ranks for lengths 2 through 7, three-frequency products, finite residue quadratures, spectral weights, projected volumes and line-wave identities. Length 2 is a negative control for the rank test.

With NumPy available, a further computation approximates the transverse evolution by a finite Fourier grid, a Cayley step and QR factorization. It compares determinant moduli at five parameters for the unit-speed lump and for the sum of speed-1 and speed-4 lumps at three gaps. These tests do not establish the analytic limits, coercivity or time evolution in the theorems.

## Citation

[CITATION.cff](CITATION.cff) describes the companion software and links to the [project repository](https://github.com/zxcipo753/kp-i-separating-lump-trains-soliton-resolution). For the mathematical results, cite the preprint by title, authors and date above.

## Lean 4 companion archive (partial formalization)

Version `1.0.1` adds the Stage-1 Lean 4 companion archive `kp-i-lumps-lean4-v101.tar.gz`, verified across four independent kernel gates without custom axioms (48 audited root declarations; see `SCOPE.md` inside the archive).
