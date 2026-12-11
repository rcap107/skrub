# Data Ops pitfalls

These are graph-level traps that survive a working prototype. They are easy to
miss because nothing errors.

## Temporal data needs a time-aware splitter

Standard K-fold trains on future rows to predict past ones. Attach a splitter
where `X` is defined so skrub splits the actual dataframe:

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> import skrub
>>> from sklearn.linear_model import LogisticRegression
>>> from sklearn.model_selection import TimeSeriesSplit
>>> rng = np.random.default_rng(0)
>>> df = pd.DataFrame({"t": pd.date_range("2020-01-01", periods=40, freq="D"),
...                    "x": rng.normal(size=40)})
>>> df["target"] = (df["x"] > 0).astype(int)
>>> X = skrub.var("X", df[["x"]]).skb.mark_as_X(cv=TimeSeriesSplit(n_splits=3))
>>> y = skrub.var("y", df["target"]).skb.mark_as_y()
>>> plan = X.skb.apply(LogisticRegression(), y=y)
>>> plan.skb.cross_validate(environment={"X": df[["x"]], "y": df["target"]})["test_score"].shape
(3,)

```

A custom splitter's `split(X, y)` receives the real frame (timestamps, groups),
not a stripped array. For grouped data use a grouped splitter the same way.

## Use the built-in evaluation, not a hand-rolled loop

Prefer `.skb.cross_validate(environment=...)`, `.skb.eval(environment)`, and
`skrub.cross_validate(search, env)` over re-implementing folds. The graph applies
the fitted prefix exactly once per fold; a manual loop over an intermediate frame
often reproduces the split off-by-one or re-fits preprocessing differently. See
[evaluating and debugging](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/evaluating_debugging_data_ops.html)
and [nested cross-validation](https://skrub-data.org/stable/modules/data_ops/validation/nested_cross_validation.html).

## Row filters are the sharpest trap

- A row filter **before** `mark_as_X` / `mark_as_y` is clamped: skrub refuses to
  tune a choice that changes the rows used for validation.
- A row filter **inside** the graph after the split applies at predict time too.
  It drops test rows, and each candidate is scored on a different, possibly easier
  slice. This can look like a large improvement that does not generalize.
- To tune which rows the model trains on, wrap the estimator in a **fit-only**
  meta-estimator whose rule is a normal estimator hyperparameter, or tune
  `sample_weight` through `.skb.apply(..., fit_kwargs={"sample_weight": ...})` so
  predictions still cover every row. Keep `mark_as_X` on the full data.
- Pass weights and other fold-dependent values as Data Ops derived from `X`/`y`
  (a choice of such expressions also works) so they are split with the data; a
  fixed array has the wrong length inside a fold.

## Cache invalidation

`skrub.set_config(cache=".skrub_cache")` (or `SKB_CACHE`) memoizes nodes on disk.
A cached node is keyed on its **own** source and arguments, not on helper modules
it imports. Editing a helper keeps serving stale results. Options: pass a source
fingerprint as an argument, use `no_cache=True` on the fast-changing node
(`.skb.apply_func(..., no_cache=True)`, `.skb.apply(..., no_cache=True)`,
`@skrub.deferred(no_cache=True)`), or delete the cache directory. See
[caching](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/caching.html).

## Parallelism and memory

- Search trials run sequentially by default; adding workers multiplies peak
  memory because each worker may build its own feature table.
- On a cold cache, warm it with one sequential evaluation before trying more than
  one worker.
- When `timeout` is set **and** `n_jobs > 1`, skrub uses Optuna's *threaded*
  parallelization. Threads cannot safely drive a `ProcessPoolExecutor` used by an
  upstream step (it can deadlock at 0% CPU). Treat `timeout` and parallel trials
  as mutually exclusive when any node spawns processes.
- On macOS, code that uses `ProcessPoolExecutor` must guard its entry point with
  `if __name__ == "__main__":`, or it fails with `BrokenProcessPool`.

## Pickling and reproducibility

- Use module-level functions, not lambdas, for `apply_func`, `deferred`, or
  choice outcomes that must be pickled or run with `n_jobs > 1`.
- Give choices and named nodes unique names. Reusing a name in two reachable
  branches raises an error; construct the choice once and reuse the variable.
- During a search, keep choice names **out** of the `environment` dict. An
  override in `environment` pins that choice for every trial, even though
  `describe_param_grid()` still lists it.
- Use `error_score="raise"` while developing so bugs surface instead of becoming
  NaN trials.
- `.skb.subsample(n)` only affects previews unless you pass
  `keep_subsampling=True`; it is not a tunable row selector. See
  [subsampling](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/subsampling_data.html)
  and the
  [1140_subsampling example](https://skrub-data.org/stable/auto_examples/02_data_ops/1140_subsampling.html).

## Inspect before you trust

`plan.skb.describe_steps()`, `plan.skb.describe_param_grid()`,
`plan.skb.describe_defaults()`, `plan.skb.get_choices()`, and
`plan.skb.report(environment=...)` show the graph, the actual search space, and
per-node timings. Run them before a long search. See
[control flow](https://skrub-data.org/stable/modules/data_ops/basics/control_flow.html),
[customizing configuration](https://skrub-data.org/stable/guides/utilities/customizing_configuration.html),
and [tuning with optuna](https://skrub-data.org/stable/modules/data_ops/validation/tuning_with_optuna.html).
