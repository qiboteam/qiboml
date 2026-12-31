# SANAD Quantum V1.2 — comparative benchmark report

**Contributor:** SANAD Technologies (Majdi Shokri)

**Scope:** documentation-only report of a locally evaluated proprietary optimizer compatible with the Qiboml fixed-Hamming-weight VQE interface. No optimizer implementation or confidential mathematical details are included.

## Evaluation protocol

- Identical Hamiltonians, initial states, stopping accuracy, and circuit accounting for all compared methods.
- Six problem families: XXZ spin chains of 4, 6, 8, and 10 qubits, and degenerate-spectrum cases of 4 and 6 qubits.
- 144 paired energy-target instances (24 initializations per family), including 36 fresh initializations.
- Absolute energy-error threshold: 0.00159; maximum 240 circuit executions per run.
- NumPy Hamming-weight statevector backend; Qibo 0.3.7. Native compatibility checked against Qiboml commit `bf6a9073b37de7995a112e69b814a101b0faa6c9`.
- Exact ground-state energy is used exclusively by the benchmark evaluator, not supplied to the optimizer. Hamiltonian products include counted analytic gradient access. These are simulation resource counts, not physical-device timing or cost estimates.

## Aggregate results

| Measure | Conventional two-stage Lanczos | SANAD Quantum V1.2 |
| --- | ---: | ---: |
| Reached energy target | 144/144 | 144/144 |
| Median circuit executions | 13 | 10 |
| Median Hamiltonian products | 22 | 19 |
| Median final energy error | 0.00016336 | 0.00016336 |

SANAD reduced the median number of circuit executions by **23.1%** and median Hamiltonian products by **13.6%**. In paired circuit-count comparisons, SANAD recorded **138 wins, 6 ties and 0 losses**. These percentages compare pooled medians, not the median percentage change across individual paired instances.

A matched enhanced Lanczos control achieved the same circuit and Hamiltonian-product counts as SANAD in all paired cases. Therefore, the result is a comparison against conventional two-stage Lanczos, not a claim of superiority over all Lanczos variants.

### Phase-noise sensitivity

Twelve additional paired instances used a deterministic effective Hamiltonian corresponding to independent phase flips with probability 0.05. All reached the target; median circuit counts were 10 for the conventional two-stage baseline and 8 for SANAD. This is not a physical-device or finite-shot noise test.

### Local integration validation

The four-method regression comprised 624 optimizer runs across 156 paired instances. The Qiboml-compatible private integration reproduced the frozen simulation results, including circuit counts and final energy errors. A targeted local optimizer/API suite recorded 60 passes and 17 skips; the full upstream CI matrix has not been completed.

## Review and limitations

This is a contributor-reported, simulation-only benchmark, not an independently verified leaderboard result, official optimizer integration, hardware validation, or claim of upstream endorsement. Full implementation and confidential mathematical material are intentionally withheld. SANAD Technologies welcomes discussion of a controlled independent benchmark evaluation under mutually agreed terms.

This documentation-only proposal does not change Qiboml runtime code, introduce dependencies, or request a source-code merge.
