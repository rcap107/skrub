---
name: skrub
description: >
  Teaches coding agents to use skrub for exploring, cleaning, encoding, joining
  tables, and modeling tabular data in pandas or polars with scikit-learn. Use
  when a task involves dataframe preprocessing that must be fitted on training
  data and replayed on test/production data, replacing ad-hoc pandas or polars
  scripts with stateful transformers, handling high-cardinality strings,
  datetimes, or sessions, or building multi-table, leak-free, end-to-end
  tunable ML pipelines with skrub Data Ops.
---

# skrub: machine learning with dataframes

skrub supplies stateful, scikit-learn-compatible transformers for pandas and
polars dataframes, plus **Data Ops**, a lazy graph that records ordinary Python,
dataframe, and scikit-learn operations and replays them leak-free.

## Mental model

- **Transformers, not functions.** Anything learned from data (a dtype, a
  datetime format, a vocabulary, a scaler statistic, a join key mapping) must be
  a stateful transformer fitted on training data. A plain function applied to
  the full frame leaks test information and cannot be shipped.
- **Fit/transform is the unit.** `fit` on train, `transform` on test and on new
  data. Compose them in `sklearn.pipeline.Pipeline`; unselected columns pass
  through so column-wise steps chain cleanly.
- **skrub does not impute by default.** Numeric and datetime NaNs stay NaN;
  string and categorical encoders handle nulls themselves (e.g. `StringEncoder`
  treats them as an empty string, `ToCategorical` keeps nulls as missing in the
  categorical dtype, and the `OneHotEncoder` inside `TableVectorizer` adds a
  missing-value indicator). Add an imputer only for models that cannot handle NaNs,
  such as many linear models; `HistGradientBoosting` handles them natively, and
  `tabular_pipeline` inserts a `SimpleImputer` itself when the estimator needs
  one.
- **Data Ops generalize the pipeline.** A `DataOp` records operations lazily.
  `mark_as_X` / `mark_as_y` mark the split boundary: everything before it runs
  on the whole frame, everything after is fitted per training fold and replayed.
- **Tune where it is consumed.** Hyperparameter choices are declared inline with
  `choose_*`; the search space is inferred from the graph.

## Which tool for which job

| Job | Use | Do not hand-roll |
|---|---|---|
| Inspect a dataframe | `skrub.TableReport(df)`, `skrub.patch_display()` | `.info()` / `.describe()` loops |
| Check column associations | `skrub.column_associations(df)` | manual correlation matrices |
| Standardize dtypes, null strings, dates | `skrub.Cleaner(...)` | ad-hoc `pd.to_datetime` / `replace` |
| Select columns by dtype/name/stats | `from skrub import selectors as s` + `ApplyToCols` | hard-coded column lists |
| Encode a mixed table | `skrub.TableVectorizer(...)` | verbose `ColumnTransformer` |
| One-call baseline | `skrub.tabular_pipeline("classifier" \| "regressor" \| est)` | assembling imputer + scaler + encoder |
| High-cardinality / dirty strings | `skrub.StringEncoder`, `LLMEncoder`, `GapEncoder`, `MinHashEncoder`, `CatEncoder` | `pd.get_dummies` |
| Datetimes, sessions | `DatetimeEncoder(periodic_encoding=...)`, `SessionEncoder` | manual `.dt.*` and diff/cumsum |
| Heavy-tailed numerics | `SquashingScaler` | unclipped `StandardScaler` |
| Joining / aggregating extra tables | pandas/polars `merge`/`groupby` inside Data Ops (see `references/joining.md`) | skrub joiners or `deduplicate` (not recommended) |
| Multi-table, custom code, tuning | Data Ops (`var`, `.skb.apply`, `.skb.apply_func`, `choose_*`) | scripts outside the fitted model |

## API names to get right

- `skrub.tabular_pipeline(...)` is a **function**; there is no `TabularPipeline` class.
- `skrub.LLMEncoder` is the semantic text encoder; the old `TextEncoder` is gone.
  `StringEncoder` is the default high-cardinality encoder.
- skrub's joiners and `deduplicate` are **not recommended**; see
  [references/joining.md](references/joining.md).
- Use `skrub.selectors` functions: `s.numeric()`, `s.cols(...)`, `s.glob(...)`,
  not `s.select_numeric()`.
- `ApplyToCols(transformer, cols=...)`; the internal `ApplyToEachCol` is not public.
- Data Ops: `.skb.apply` (estimator) vs `.skb.apply_func` (plain function),
  `.skb.mark_as_X` / `.skb.mark_as_y`, `skrub.SkrubLearner`, `skrub.DataOp`.
- `SkrubLearner.fit` takes a **dict** environment (`learner.fit({"X": X, "y": y})`);
  use `.with_sklearn_interface()` for the usual `fit(X, y)`.
- `choose_from([...])` has **no `default=`** argument: its default is the first item.
- `skrub.to_datetime` (function) and `skrub.ToDatetime` (transformer) both exist.

## Core workflows

Baseline in one call:

```pycon
>>> import pandas as pd
>>> import skrub
>>> from sklearn.model_selection import cross_validate
>>> df = pd.DataFrame({"age": [20, 40, 60, 80, 25, 45, 65, 85],
...                    "city": ["a", "b", "a", "b", "a", "b", "a", "b"],
...                    "bought": [0, 0, 1, 1, 0, 1, 1, 0]})
>>> scores = cross_validate(skrub.tabular_pipeline("classifier"),
...                         df[["age", "city"]], df["bought"], cv=2)
>>> sorted(scores)
['fit_time', 'score_time', 'test_score']

```

Custom pipeline with selectors:

```pycon
>>> from sklearn.pipeline import make_pipeline
>>> from sklearn.preprocessing import StandardScaler
>>> from skrub import ApplyToCols, Cleaner, selectors as s
>>> prep = make_pipeline(Cleaner(), ApplyToCols(StandardScaler(), cols=s.numeric()))
>>> sorted(prep.fit_transform(df[["age", "city"]]).columns)
['age', 'city']

```

Data Ops for multi-table or graph-level tuning:

```pycon
>>> from sklearn.linear_model import LogisticRegression
>>> orders = skrub.var("orders", df)
>>> X = orders.drop(columns="bought").skb.mark_as_X()
>>> y = orders["bought"].skb.mark_as_y()
>>> plan = X.skb.apply(skrub.TableVectorizer()).skb.apply(LogisticRegression(), y=y)
>>> sorted(plan.skb.cross_validate(environment={"orders": df}, cv=2))
['fit_time', 'score_time', 'test_score']

```

## Leakage & safety checklist

1. Fit every stateful step on training data only; never call `fit_transform` on
   the full frame before splitting.
2. Use a dataframe-aware splitter for temporal or grouped data:
   `.skb.mark_as_X(cv=TimeSeriesSplit(...))` (or a custom splitter), not standard
   K-fold.
3. Do not tune choices that sit **upstream of X/y**: skrub clamps them to their
   default because they would change the validation rows.
4. Do not put row filters in the main graph expecting a fair comparison: they
   also apply at predict time and change the scored slice. Use a fit-only
   meta-estimator or `fit_kwargs={"sample_weight": ...}`.
5. Pass weights/overrides as Data Ops or choices so they are split with the data,
   not as fixed arrays.
6. During development pass `error_score="raise"` to searches and
   `cross_validate`, so bugs are not hidden as NaN trials.
7. Cache carefully: `skrub.set_config(cache=...)` does not invalidate when
   helper modules change; use `no_cache=True` for fast-changing nodes.
8. Use module-level callables (not lambdas) for anything that must be pickled or
   run with `n_jobs > 1`.

## Where to look next

- [references/exploring.md](references/exploring.md) — `TableReport`,
  `column_associations`, `patch_display` caveats, large-table switches.
- [references/cleaning-encoding.md](references/cleaning-encoding.md) — `Cleaner`,
  `TableVectorizer`, `tabular_pipeline`, and every encoder/scaler.
- [references/selectors.md](references/selectors.md) — selector algebra,
  `ApplyToCols`, `SelectCols`/`DropCols`, custom `SingleColumnTransformer`.
- [references/joining.md](references/joining.md) — how to join tables, and why
  not to use skrub's joiners or `deduplicate`.
- [references/data-ops.md](references/data-ops.md) — graph construction,
  execution/replay, learners, caching, export.
- [references/data-ops-tuning.md](references/data-ops-tuning.md) — `choose_*`,
  grid/randomized search, Optuna, nested CV.
- [references/data-ops-pitfalls.md](references/data-ops-pitfalls.md) — temporal
  splitting, row filters, cache and parallelism traps.

Generated API pages and guides: <https://skrub-data.org/stable/documentation.html>.
An `llms.txt` index is at <https://skrub-data.org/stable/llms.txt>.
Any documentation page has a Markdown source at
`https://skrub-data.org/stable/_sources/<docname>.md`.
