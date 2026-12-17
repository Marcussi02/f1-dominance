# AGENTS.md

F1 driver "peak dominance" ratings across eras (ridge regression: driver skill + car
strength), plus track-specific race predictions, shown in a Streamlit app.

## Before you start

Restate the task in your own words: the goal, the expected output, what is out of scope, and
open questions. Wait for confirmation if anything is unclear.

## Commands

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python -m f1model.pipeline --refresh   # rebuild the model and print results
streamlit run app/dashboard.py         # http://localhost:8501
```

## Done means

- `ruff check .` and `pytest -q` pass. CI runs both on every pull request.
- A model or metric change is checked against known history, not just a passing test:
  run the pipeline and confirm well-known results still hold (for example, champions of
  dominant seasons rank near the top). Show the before and after.
- Report what passed, what failed and what you did not test.

## Conventions

- `data/out/` is rebuilt by the `Update data` workflow. Do not hand-edit it.
- A "car" is entrant + constructor. Keep that definition unless asked to change it.

## Needs a human

Changes to the scoring method or to `.github/workflows/update-data.yml` (it pushes to `main`).
Open a pull request; do not merge it yourself.
