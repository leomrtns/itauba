# Implementation provenance, licences and references

Itauba's source and documentation are offered under the [MIT licence](../LICENSE). The implementation was written from mathematical descriptions for this repository. No source from the archived Specimage script, SciPy, scikit-learn, a GPL numerical library or other third-party algorithm implementation is incorporated. Scientific citations acknowledge mathematical ideas; they do not grant permission to copy a program.

## Inspected repositories

| Repository and inspected revision | Use and licence assessment |
| --- | --- |
| [leomrtns/specimage](https://github.com/leomrtns/specimage), `2bac0e2a49d90874cd85f0031c2f96fde02798a0` | Supported `src/specimage/` functions, tests and migration documentation were read to establish current behaviour and independent comparison targets. No top-level `LICENSE`/`LICENCE` file or package licence declaration was found at this revision. No source is copied. Historical code is not used as a validated specification. |
| [McIntosh-Lab/plspy](https://github.com/McIntosh-Lab/plspy) | Neuroimaging PLS correlation methods and their study designs were inspected to assess applicability. Itauba implements mean-centred spectral regression from published PLS1 mathematics. |
| [leomrtns/curupixa](https://github.com/leomrtns/curupixa) | MIT foundation dependency. Originally inspected at `4a21779d96b51cdfb73e41f9189d0ce41d599bd5`; normal source builds follow the current `origin/main`. The original Itauba QR, SVD and SplitMix samplers were consolidated there, with existing Curupixa entry points preserved. Itauba calls the shared implementation through adapters. Only `curupixa::core` is linked. |

Curupixa's dense one-sided Jacobi SVD is suitable numerical infrastructure for small and moderate matrices. Itauba uses an independently written dense Jacobi implementation with a thin decomposition rather than introducing a required dependency on Curupixa's larger library. Pivoted Householder QR handles full-rank least squares. AsLS uses its band structure directly. An optional LAPACK backend could improve throughput and numerical coverage for larger problems; this release does not provide one. Normal equations are not the polynomial/EMSC least-squares solver.

No AGENTS.md files were present in either inspected reference checkout. Reference repositories were left unchanged. Itauba's Git history records its own implementation and tests.

## Dependencies and development tools

The compiled runtime links Curupixa's portable foundation and the standard
mathematical library; it does not link BLAS, LAPACK or ATLAS. Itauba's public
headers remain C99-compatible; building the Curupixa foundation requires a C17
compiler. The optional Bayesian modules use the same backend. Omitting them
does not require replacing any numerical implementation. The example text
reader uses POSIX `getline`, outside the numerical library. GNU Make, CMake, a
compiler/linker and binutils are build tools; their licences do not relicense
the source they compile. The Make shared build uses ELF linker options. CMake
provides platform-specific targets and installation; Linux configurations are
tested in the cloud. Other platform CI results must be checked separately.

The native Python binding is an original MIT implementation of the CPython C
API. The GPL-licensed genefam-dist `native-tree-api` branch was inspected as a
packaging/interface example; its implementation was not copied. CPython retains
its PSF licence. scikit-build-core, CMake and the Python packaging tools are
build dependencies, not numerical runtime libraries, and retain their own
licences.

Optional independent test tooling uses NumPy (BSD-3-Clause) and SciPy
(BSD-3-Clause, with separately recorded bundled component notices). These tools
are not linked into Itauba. Their installed distributions retain their own
licence files. NumPy is not required to import or use the Python package.
GitHub Actions used in CI retain their own repository terms; they do not become
library source dependencies. Curupixa's installed licence/notices accompany
the bundled foundation in Python distributions.

The licence assessment concerns the inspected revisions and the dependencies actually used. MIT compatibility with a GPL program does not permit copying that program into an MIT-only source distribution. No GPL implementation was used to construct this runtime.

## Mathematical references

The following references identify the methods and relevant modelling context. Bibliographic identifiers are given so that editions and articles can be located independently. Direct publisher/preprint verification was attempted in the cloud on 1 December 2026; the environment's egress proxy returned CONNECT 403 for `doi.org`, `arxiv.org` and `www2.imm.dtu.dk`, including after an escalated retry. Those pages were therefore not inspected during this implementation. The supplied identifiers are preserved; they should not be read as a claim that inaccessible publisher pages were retrieved.

1. Savitzky, A. and Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry* **36**, 1627–1639. [doi:10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047). Local polynomial filtering and differentiation.
2. Eilers, P. H. C. and Boelens, H. F. M. (2005). *Baseline correction with asymmetric least squares smoothing*. Technical report. Asymmetric penalised least-squares baseline estimation. This report is commonly circulated without a journal DOI; the implemented index-based second-difference objective is stated explicitly in the signal guide.
3. Lieber, C. A. and Mahadevan-Jansen, A. (2003). Automated method for subtraction of fluorescence from biological Raman spectra. *Applied Spectroscopy* **57**, 1363–1367. [doi:10.1366/000370203322554518](https://doi.org/10.1366/000370203322554518). Context for iterative polynomial baseline subtraction; Itauba's precise clipped-target iteration is documented separately.
4. Andrew, A. M. (1979). Another efficient algorithm for convex hulls in two dimensions. *Information Processing Letters* **9**, 216–219. [doi:10.1016/0020-0190(79)90072-3](https://doi.org/10.1016/0020-0190(79)90072-3). Ordered lower-hull construction.
5. Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press. Grey erosion, dilation and opening are applied here to one-dimensional signals, with documented edge handling.
6. Martens, H. and Stark, E. (1991). Extended multiplicative signal correction and spectral interference subtraction: new preprocessing methods for near infrared spectroscopy. *Journal of Pharmaceutical and Biomedical Analysis* **9**, 625–635. [doi:10.1016/0731-7085(91)80188-F](https://doi.org/10.1016/0731-7085(91)80188-F). EMSC.
7. Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley. Median polish and robust additive effects.
8. Golub, G. H. and Van Loan, C. F. (2013). *Matrix Computations*, 4th edition. Johns Hopkins University Press. QR, SVD, rank and numerical least squares.
9. Lawson, C. L. and Hanson, R. J. (1974). *Solving Least Squares Problems*. Prentice-Hall; SIAM reprint (1995), [doi:10.1137/1.9781611971217](https://doi.org/10.1137/1.9781611971217). Constrained least-squares theory. Itauba's constrained solver is an original implementation, not a translation of their program.
10. Duchi, J., Shalev-Shwartz, S., Singer, Y. and Chandra, T. (2008). Efficient projections onto the l1-ball for learning in high dimensions. *Proceedings of ICML*. [doi:10.1145/1390156.1390191](https://doi.org/10.1145/1390156.1390191). Related projection methods for simplex-constrained fitting.
11. de Juan, A., Jaumot, J. and Tauler, R. (2014). Multivariate Curve Resolution (MCR). Solving the mixture analysis problem. *Analytical Methods* **6**, 4964–4976. [doi:10.1039/C4AY00571F](https://doi.org/10.1039/C4AY00571F). Constraints, interpretation and ambiguities of MCR.
12. Winter, M. E. (1999). N-FINDR: an algorithm for fast autonomous spectral end-member determination in hyperspectral data. *Proceedings of SPIE* **3753**. [doi:10.1117/12.366289](https://doi.org/10.1117/12.366289). Itauba performs the simplex search on general matrix observations.
13. Ren, H. and Chang, C.-I. (2000). Automatic spectral target recognition in hyperspectral imagery. *IEEE Transactions on Aerospace and Electronic Systems* **36**, 1232–1249. [doi:10.1109/7.892671](https://doi.org/10.1109/7.892671). Orthogonal-subspace target selection underlying ATGP.
14. Boardman, J. W., Kruse, F. A. and Green, R. O. (1995). Mapping target signatures via partial unmixing of AVIRIS data. *Summaries of the Fifth JPL Airborne Earth Science Workshop*. Context for projection-based pixel purity indices.
15. Schmidt, M. N., Winther, O. and Hansen, L. K. (2009). Bayesian non-negative matrix factorization. *Independent Component Analysis and Signal Separation*. [Author publication record supplied for this work](https://www2.imm.dtu.dk/pubdb/pubs/5734-full.html). Non-negative Bayesian factorisation with exponential priors and Gibbs updates.
16. Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing* **5**, 121–125. [doi:10.1007/BF00143942](https://doi.org/10.1007/BF00143942). Efficient Gaussian-tail simulation; the implementation is original.
17. Moores and colleagues. *Bayesian modelling and quantification of Raman spectroscopy*. [arXiv:1604.07299](https://arxiv.org/abs/1604.07299). User-supplied starting reference for joint spectral/background uncertainty; its publisher metadata could not be verified through the cloud egress policy. Itauba's actual model is specified and derived in the Bayesian guide.
18. Tan, V. Y. F. and Févotte, C. (2013). Automatic relevance determination in nonnegative matrix factorization with the β-divergence. *IEEE Transactions on Pattern Analysis and Machine Intelligence* **35**, 1592–1605. [doi:10.1109/TPAMI.2012.240](https://doi.org/10.1109/TPAMI.2012.240). A possible model extension; ARD is not implemented.
19. Gelman, A. and Rubin, D. B. (1992). Inference from iterative simulation using multiple sequences. *Statistical Science* **7**, 457–472. [doi:10.1214/ss/1177011136](https://doi.org/10.1214/ss/1177011136). Multiple-chain convergence diagnostics. Itauba's ordinary split R-hat is not the later rank-normalised diagnostic.
20. Steele, G. L., Lea, D. and Flood, C. H. (2014). Fast splittable pseudorandom number generators. *Proceedings of OOPSLA*, 453–472. [doi:10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195). Mathematical SplitMix64 state transition and mixing constants used by the explicit local generator.
21. Box, G. E. P. and Muller, M. E. (1958). A note on the generation of random normal deviates. *Annals of Mathematical Statistics* **29**, 610–611. [doi:10.1214/aoms/1177706645](https://doi.org/10.1214/aoms/1177706645). Normal variate transformation.
22. Marsaglia, G. and Tsang, W. W. (2000). A simple method for generating gamma variables. *ACM Transactions on Mathematical Software* **26**, 363–372. [doi:10.1145/358407.358414](https://doi.org/10.1145/358407.358414). Gamma rejection construction.
23. Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American Statistical Association* **74**, 829–836. [doi:10.1080/01621459.1979.10481038](https://doi.org/10.1080/01621459.1979.10481038). Local regression and robust LOWESS reweighting.
24. Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik* **10**, 177–183. [doi:10.1007/BF02162161](https://doi.org/10.1007/BF02162161). Natural cubic smoothing splines; Itauba implements the mathematical banded formulation independently.
25. Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering* **82**, 35–45. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552). Linear Gaussian filtering.
26. Rauch, H. E., Tung, F. and Striebel, C. T. (1965). Maximum likelihood estimates of linear dynamic systems. *AIAA Journal* **3**, 1445–1450. [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166). Backward smoothing recursions.
27. Nascimento, J. M. P. and Bioucas-Dias, J. M. (2005). Vertex component analysis: a fast algorithm to unmix hyperspectral data. *IEEE Transactions on Geoscience and Remote Sensing* **43**, 898–910. [doi:10.1109/TGRS.2005.844293](https://doi.org/10.1109/TGRS.2005.844293). SNR-dependent VCA projection geometry applied here to general matrices.

28. Baek, S.-J., Park, A., Ahn, Y.-J. and Choo, J. (2015). Baseline correction using asymmetrically reweighted penalized least squares smoothing. *Analyst* **140**, 250–257. [DOI 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B)
29. Zhang, Z.-M., Chen, S. and Liang, Y.-Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. *Analyst* **135**, 1138–1146. [DOI 10.1039/B922045C](https://doi.org/10.1039/B922045C)
30. Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression. Biased estimation for nonorthogonal problems. *Technometrics* **12**, 55–67. [DOI 10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
31. Geladi, P. and Kowalski, B. R. (1986). Partial least-squares regression. A tutorial. *Analytica Chimica Acta* **185**, 1–17. [DOI 10.1016/0003-2670(86)80028-9](https://doi.org/10.1016/0003-2670(86)80028-9)
32. Wold, S., Sjöström, M. and Eriksson, L. (2001). PLS-regression. A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems* **58**, 109–130. [DOI 10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439(01)00155-1)

The later smoothing, Kalman, extraction and uncertainty modules are original C implementations. Their names do not imply that experimental legacy programs were copied or that all variants in the literature have identical numerical behaviour. In particular, Itauba's iterative FIPPI variant and Bayesian asymmetric likelihood are specified explicitly in their guides. Draw propagation applies the caller's calculation to supplied draws and is not a new posterior model.

Module guides give the objective, constraints, edge conventions and stopping rules actually implemented. Algorithms sharing a historical name can differ in these details; validation compares the documented numerical contract rather than asserting universal equivalence between packages.
