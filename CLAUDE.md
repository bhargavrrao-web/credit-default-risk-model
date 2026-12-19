# Project rules (Claude Code)
- Goal: portfolio project; the owner must be able to explain every line. Simple code, comment the WHY.
- Work in phases; show a short plan first; after each phase run tests, give 5 bullets, then STOP and wait for "go on".
- Never invent results: every number in the README comes from a real run, else "TBD".
- No leakage: fit imputers/encoders/scalers only on training folds (sklearn Pipelines).
  Never tune on the holdout. Touch the holdout once, in Phase 6.
- Fixed random seeds (SEED = 42). Report CV as mean +/- std.
- Never commit data/raw or data/processed. Python 3.11+ syntax, type hints, ruff, pytest.
- Small commits with feat:/fix:/docs: prefixes.
- Scope: no deep learning, no AutoML, no extra datasets.
