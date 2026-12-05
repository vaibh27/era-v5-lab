# Team 05-architecture

Put your work in a **topic folder**: `teams/05-architecture/<topic>/<file>`, for example `teams/05-architecture/harness/run.py`.
Team documents named in the week plan (for example `benchmarks_v1.md`) may sit directly in the team folder. The team lead decides the topic names. Do not make personal folders. Do not make new folders under `teams/`.
Open a pull request; the lead reviews and merges it. The pr-guard check must pass.

## Production readiness

- **R6, layer attention in the midpoint stack** (#1327): `production/R6.md`, tests in `tests/test_r6_lattn_reversible.py` (41, CPU), grouped by TSAI's eight gates. **Gate 2 uses `LayerAttention64`, a float64 copy of `lattn.py`:** the same source with its five `.float()` casts raised to `.double()`, built in the test file, because `lattn.py` computes its norms and softmax in fp32 by design. Every other test uses `lattn.py` as it is. KE2 runs the same tests on the production stack through `make_stack()` in `tests/r6_reference_stack.py`.
