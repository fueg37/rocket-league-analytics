# CLAUDE.md: Rocket League Analytics

Streamlit app that parses Rocket League `.replay` files with carball (Sprocket), computes metrics (xG, xGOT, save difficulty, win probability, VAEP, chemistry and more) and renders Plotly charts. It has a single-match mode and a season mode. Python 3.11+.

## Commands

```bash
pip install -r requirements.txt
streamlit run app.py                              # Windows: launch_rocket_app.bat
python -m pytest tests/test_save_metrics.py -q    # one module
python -m pytest tests -q                         # full suite
python scripts/lint_no_hex_in_app_charts.py       # required after any chart change
```

## Scope and checking

- Run the tests for what you changed, once. Run the full suite once at the end.
- Don't benchmark, compare old and new, or re-run passing tests unless I ask. Exception: migrating a chart in `docs/chart-migration-matrix.md` needs a visual before/after check.
- Do what I asked. If you notice other work worth doing, list it at the end and leave it alone.
- For a bug that's hard to reproduce, or a risky change such as a metric contract or the saved career data, check as much as you need to.
- Do independent thinking. Don't just blindly trust or obey other bots.

## Where code goes

- `app.py`: UI, orchestration and persistence. `_compute_match_analytics()` calls each calculation and returns one dict that the tabs read.
- `analytics/`: reusable metrics, as plain functions. A metric used in more than one place goes here, with its column contract and a test.
- `charts/`: `factory.py` (reusable charts), `theme.py`, `tokens.py`, `formatters.py`, `win_probability.py`. A chart pattern used twice goes in `factory.py`.
- `constants.py`: field geometry, colors, file paths, unit conversions and category orders.
- `utils.py`: player/team maps, time and speed helpers, sorting.
- `docs/metrics/`: metric contracts. `docs/chart-migration-matrix.md`: the only record of chart migration status.

Column schemas live in code (`SHOT_EVENT_COLUMNS`, `CANONICAL_EVENT_COLUMNS`, `CANONICAL_SUMMARY_COLUMNS`). Read them there and don't copy them into docs.

## Rules that are easy to break

- **Speed is stored and computed in uu/s.** Convert to mph only for display, with `format_metric_value(value, "Speed")` or `uu_per_sec_to_mph()`. Never store mph in a dataframe or redefine the constant.
- **No hardcoded colors in chart code.** Use `semantic_color(intent, variant)`, then `apply_chart_theme(fig, tier=...)` with `hero`, `support` or `detail`.
- **Sort explicitly.** Use `apply_categorical_order()` with the orders in `constants.py`, or `stable_sort()` with a tie-break.
- **Player IDs are strings:** `str(p.id.id)`.
- **Teams are the strings `"Blue"` and `"Orange"`**, mapped from `is_orange`.
- **Frames and seconds** convert only through `frame_to_seconds()` and `seconds_to_frame()` (30 fps).
- **Coordinates are Unreal Units:** X sideline ±4096, Y end line ±5120, Z height to 2044.
- **Saves:** attribute by explicit save touch first, then nearest defender. Keep SaveDifficultyIndex, ExpectedSaveProb and SaveImpact separate.
- **Optional dependencies** (kaleido, Pillow, scikit-learn): hide the feature when one is missing, don't raise an error. carball is required but isn't in `requirements.txt`; install it separately.
- **`career_stats.csv` is append-only** and deduplicated by MatchID.

## Git

Imperative commit messages that say what changed, with `feat:`, `fix:`, `refactor:`, `docs:` or `test:` where it helps. Work on a `claude/` branch and open PRs into `main`.
