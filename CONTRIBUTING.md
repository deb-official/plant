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
