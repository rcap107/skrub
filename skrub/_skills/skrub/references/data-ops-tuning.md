# Tuning Data Ops plans

Declare choices inline where they are consumed. skrub infers the search space
from the graph, so preprocessing parameters, optional steps, encoder settings, and
estimator selection are all tuned together. See
[hyperparameter tuning](https://skrub-data.org/stable/modules/data_ops/validation/hyperparameter_tuning.html).

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> import skrub
>>> from sklearn.linear_model import LogisticRegression
>>> from sklearn.ensemble import HistGradientBoostingClassifier
>>> rng = np.random.default_rng(0)
>>> df = pd.DataFrame({"x": rng.normal(size=60), "cat": rng.choice(["a", "b", "c"], size=60)})
>>> df["target"] = (df["x"] > 0).astype(int)
>>> env = {"X": df[["x", "cat"]], "y": df["target"]}
>>> X = skrub.X(df[["x", "cat"]])
>>> y = skrub.y(df["target"])
>>> model = skrub.choose_from({
...     "logreg": LogisticRegression(),
...     "hgb": HistGradientBoostingClassifier(
...         max_iter=skrub.choose_int(20, 40, n_steps=2, name="max_iter")),
... }, name="model")
>>> plan = X.skb.apply(skrub.TableVectorizer()).skb.apply(model, y=y)
>>> print(plan.skb.describe_param_grid())
- model: 'logreg'
- model: 'hgb'
  max_iter: choose_int(20, 40, n_steps=2, name='max_iter')

```

## Choice types and defaults

- `choose_from(outcomes, *, name=None)`: default is the **first** outcome. A dict
  lets you name outcomes for display. There is no `default=` parameter.
- `choose_bool`: default `True`; pass `default=False` to flip it.
- `choose_int` / `choose_float`: a number in a range; `log=True` spaces it
  geometrically and `n_steps=` discretizes it. Without `default`, the untuned
  value is the midpoint.
- `optional(value)`: a `[value, None]` choice used to toggle a pipeline **step**;
  `default=None` makes the step absent by default.
- Use `optional` to include/omit a step, and `choose_bool` to tune a boolean
  argument of a step that always runs.

Conditional choices with `.match({...})` avoid invalid combinations. Construct the
choice once and reuse it; two choices with the same name in reachable branches
raise an error.

```pycon
>>> from sklearn.decomposition import PCA
>>> use_pca = skrub.choose_bool(default=False, name="use_pca")
>>> pca = use_pca.match({True: PCA(n_components=1), False: None})
>>> conditional = (X.skb.apply(skrub.TableVectorizer()).skb.apply(pca)
...                .skb.apply(LogisticRegression(), y=y))
>>> print(conditional.skb.describe_param_grid())
- use_pca: [False, True]
>>> conditional.skb.describe_defaults()
{'use_pca': False}

```

See
[nesting choices / choosing pipelines](https://skrub-data.org/stable/modules/data_ops/validation/nesting_choices_choosing_pipelines.html).

## Grid versus randomized search

`.skb.make_grid_search(...)` exhausts the grid (`GridSearchCV`);
`.skb.make_randomized_search(n_iter=..., backend="sklearn" | "optuna", ...)`
samples it (`RandomizedSearchCV` or Optuna). Both return a `ParamSearch`
(`OptunaParamSearch` for Optuna) with `results_`, `best_learner_`, `best_score_`,
and `plot_results`; the API pages list all arguments.

Grid search **cannot** handle continuous numeric ranges. Give `n_steps=` or use a
randomized search instead.

```pycon
>>> search = plan.skb.make_grid_search(cv=2, error_score="raise")
>>> _ = search.fit(env)
>>> search.results_.shape
(3, 3)
>>> sorted(search.results_.columns)
['max_iter', 'mean_test_score', 'model']
>>> bool(search.best_score_ > 0)
True

```

```pycon
>>> rand = plan.skb.make_randomized_search(n_iter=2, cv=2, random_state=0, error_score="raise")
>>> type(rand).__name__
'ParamSearch'
>>> _ = rand.fit(env)
>>> rand.results_.shape
(2, 3)

```

To validate the tuned procedure itself, run nested cross-validation by passing a
search object to `skrub.cross_validate` (or use `.skb.cross_validate` on the
plan for a single level):

```pycon
>>> nested = skrub.cross_validate(rand, env, cv=2)
>>> sorted(nested)
['fit_time', 'score_time', 'test_score']

```

See
[nested cross-validation](https://skrub-data.org/stable/modules/data_ops/validation/nested_cross_validation.html)
and
[tuning and validating](https://skrub-data.org/stable/modules/data_ops/validation/tuning_validating_data_ops.html).

## Optuna backend

```pycon
>>> opt_search = plan.skb.make_randomized_search(  # doctest: +SKIP
...     backend="optuna", n_iter=20, cv=3,
...     study_name="my_study", storage="sqlite:///skrub_studies.db",
...     error_score="raise")

```

Pass `study_name` and `storage` to make a study resumable; without a name skrub
generates a new UUID each call. Use `sampler=` and `timeout=` to customize the
study. Optuna is an optional dependency. See
[tuning with optuna](https://skrub-data.org/stable/modules/data_ops/validation/tuning_with_optuna.html)
and the
[1131_optuna_choices example](https://skrub-data.org/stable/auto_examples/02_data_ops/1131_optuna_choices.html).

## Pitfall: choices upstream of X/y cannot be tuned

Any choice that is an ancestor of `mark_as_X` / `mark_as_y` is **clamped** to its
default (skrub warns), because tuning it would change which rows are used for
validation. Keep row selection and target construction outside the tunable part
of the graph, or expose the choice as an estimator parameter downstream of the
split. More on this in
[data-ops-pitfalls.md](data-ops-pitfalls.md).

API pages:
[choose_from](https://skrub-data.org/stable/reference/generated/skrub.choose_from.html),
[choose_bool](https://skrub-data.org/stable/reference/generated/skrub.choose_bool.html),
[choose_int](https://skrub-data.org/stable/reference/generated/skrub.choose_int.html),
[choose_float](https://skrub-data.org/stable/reference/generated/skrub.choose_float.html),
[optional](https://skrub-data.org/stable/reference/generated/skrub.optional.html),
[ParamSearch](https://skrub-data.org/stable/reference/generated/skrub.ParamSearch.html),
[OptunaParamSearch](https://skrub-data.org/stable/reference/generated/skrub.OptunaParamSearch.html),
[DataOp.skb.make_grid_search](https://skrub-data.org/stable/reference/generated/skrub.DataOp.skb.make_grid_search.html),
[DataOp.skb.make_randomized_search](https://skrub-data.org/stable/reference/generated/skrub.DataOp.skb.make_randomized_search.html).
