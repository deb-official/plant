# Contributing

Issues and pull requests are welcome: bug reports, ports to new backbones or datasets, and new design paths.

## Adding a design path

Every variant of PLANT in this repository follows the same four rules, so that the default pipeline never changes
under anyone's feet:

1. **A switch, off by default.** New behaviour sits behind an environment variable or flag (see `PLANT_HEAD`,
   `PLANT_FIX`, `PLANT_L2R_FREEZE_LLM` in `scripts/multilabel_classify.py` and `scripts/learning2rank.py`). With the
   switch unset, outputs are bit-for-bit those of the code before the change.
2. **A test.** A CPU unit test in `tests/` that checks the switch does what its docstring says, and that unset means
   unchanged.
3. **A document.** One page in `docs/design-paths/` (what it is, how to run it, its status, its results with split and
   seeds, caveats), and a row in `docs/design-paths/README.md`.
4. **Results stated honestly.** Dev results are labelled dev. A comparison on test is fixed before the test is scored;
   negative results stay in the record.

## Before a pull request

```bash
pytest                  # unit tests (CPU)
pytest -m smoke         # the five stages on a tiny model (CPU, a few minutes)
```

Never add data, model outputs or anything derived from credentialed datasets (MIMIC-III, MIMIC-IV) to the repository.

## How this repository is maintained

- **One repository, one branch.** All development happens here, on `main`. Work in progress lives on short-lived
  branches and is merged once it is tested and documented.
- **Where things go.** Entry points in `scripts/`, the library in `xcube/`, runnable experiment sets in
  `experiments/`, guides and one document per design path in `docs/`, results on public data in `results/`, tests in
  `tests/`. [`docs/pipeline.md`](docs/pipeline.md) maps every concept to its code; keep it current when code moves.
- **This is the live version.** The repository documents what the current code does. When a stage, a loss or a
  protocol changes, update the guides in the same change.
- **Comparisons on test data** are fixed in a pre-registration under `docs/preregistrations/` before the test is
  scored, and the outcome is added to the same document.
- **Private working files.** A maintainer's clone may hold a `local/` folder (notes, drafts, site-specific job
  scripts). Git ignores it and nothing in it is ever committed. If your clone has one, read `local/README.md` first.
- **Nothing site-specific in tracked files:** no absolute paths, user names, cluster accounts or credentials. Runners
  take every location from the environment (`XCUBE_HOME`, `OUT_BASE`, `BASE`, ...).
