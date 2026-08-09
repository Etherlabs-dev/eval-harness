# Failure Modes and Controls

| Failure mode | Control implemented | Verification |
|---|---|---|
| Threshold optimized on final test labels | Select on validation; test once | Test-label mutation cannot change threshold |
| Scaling fitted before split | Split first; fit `Amount` scaler on train | Fitted mean equals raw train mean |
| SMOTE contaminates evaluation | Resample training partition only | Training-only provenance and tests |
| Non-deterministic splits/models | Explicit seed 42 and single-thread model configs | Repeated split tests and pinned config |
| Missing/malformed data | Required schema, numeric/finite values, both labels | Missing, empty, extra, nonnumeric, NaN/Inf tests |
| Metric crashes or silent nonsense | Shape/range/binary validation; explicit single-class ranking result | Known-array and edge-case tests |
| Ambiguous threshold ties | Highest threshold wins equal target score | Deterministic tie test |
| Partial result artifact | Atomic temporary write then replace | Serialization test |
| Dataset drift | SHA-256 plus row/column/class provenance | Machine-readable report |
| Dependency drift/supply-chain findings | Exact minimal pins, `pip check`, Ruff, `pip-audit` | Execution report and CI |
| Secret or dataset leakage | Git ignore rules and committed-file scan | Pre-publication audit |

## Remaining limitations

- A random stratified split does not test temporal drift or out-of-time generalization.
- Validation F1 is a generic operating objective; a real deployment needs review cost, fraud loss, capacity, and
  policy constraints.
- One validation split can still produce threshold variance. Repeated or nested validation would provide stronger
  uncertainty estimates.
- The public source lacks institution/account context and cannot establish live performance.
- Probability calibration is not evaluated.
- Docker is validated in Linux CI because Docker is not installed in the local macOS execution environment.

These are technical limitations, not production incidents or client outcomes.
