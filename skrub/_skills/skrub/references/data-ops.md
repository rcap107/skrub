# Data Ops: building and running a plan

Data Ops wrap ordinary Python, dataframe, and scikit-learn operations in a lazy
graph (a `DataOp`). You build the graph with normal code; skrub records it, then
fits stateful steps per training fold and replays them on new data. Start with
[what are data ops](https://skrub-data.org/stable/modules/data_ops/basics/what_are_data_ops.html)
and [building a plan](https://skrub-data.org/stable/modules/data_ops/basics/building_data_ops_plan.html).

## Inputs and plain operations

`skrub.var(name, value)` declares an input; `skrub.X(value)` and `skrub.y(value)`
are shorthands that also mark the split boundary. `skrub.as_data_op(obj)` wraps a
constant, and `skrub.deferred` defers a function call into the graph.

```pycon
>>> import pandas as pd
>>> import skrub
>>> df = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
>>> table = skrub.var("table", df)
>>> def drop_target(d):
...     return d.drop(columns="y")
>>> table.skb.apply_func(drop_target).skb.eval({"table": df}).columns.tolist()
['x']
>>> skrub.as_data_op(3).skb.eval()
3
>>> @skrub.deferred
... def add_one(x):
...     return x + 1
>>> add_one(skrub.as_data_op(10)).skb.eval()
11

```

Indexing, `.drop`, `.merge`, `.join`, `.groupby`, and arithmetic work directly on
a `DataOp` and are recorded lazily. `apply_func` is for plain functions;
`.skb.apply` is for **stateful** estimators. See
[direct access methods](https://skrub-data.org/stable/modules/data_ops/basics/direct_access_methods.html)
and
[DataOp](https://skrub-data.org/stable/reference/generated/skrub.DataOp.html).

## Applying transformers and estimators

`.skb.apply(estimator, y=..., cols=...)` fits a scikit-learn transformer or
predictor. A transformer applied to a dataframe is wrapped in `ApplyToCols`
unless `no_wrap=True`; pass `y=` for supervised models and `fit_kwargs=` for
things like sample weights. The API page lists every option.

```pycon
>>> import numpy as np
>>> from sklearn.linear_model import LogisticRegression
>>> rng = np.random.default_rng(0)
>>> big = pd.DataFrame({"x": rng.normal(size=40), "cat": rng.choice(["a", "b"], size=40)})
>>> big["target"] = (big["x"] > 0).astype(int)
>>> env = {"X": big[["x", "cat"]], "y": big["target"]}
>>> X = skrub.X(big[["x", "cat"]]).skb.subsample(5)
>>> y = skrub.y(big["target"]).skb.subsample(5)
>>> plan = X.skb.apply(skrub.TableVectorizer()).skb.apply(LogisticRegression(), y=y)
>>> sorted(plan.skb.cross_validate(environment=env, cv=2))
['fit_time', 'score_time', 'test_score']

```

How the split works: nodes before `mark_as_X` / `mark_as_y` run once on the whole
frame; everything after is fitted on each training fold and applied to the test
fold. Attach a dataframe-aware splitter with
`.skb.mark_as_X(cv=MySplitter())`; attach a metric with
`.skb.with_scoring("roc_auc")`. See
[applying different transformers](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/applying_different_transformers.html)
and
[applying ML estimators](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/applying_ml_estimators.html).

## Execution: eval, preview, learners

- `.skb.eval(environment)` runs the graph and returns the final value.
- `.skb.preview()` evaluates for interactive inspection while building.
- `.skb.subsample(n)` makes previews cheap; call it on the inputs (`X`, `y`) so
  previews are computed on a subsample. Real fits ignore it unless you pass
  `keep_subsampling=True`.
- `.skb.make_learner()` compiles the graph into a `SkrubLearner`; `.fit(env)` /
  `.predict(env)` take a **dict** environment.

```pycon
>>> learner = plan.skb.make_learner().fit(env)
>>> learner.predict(env).shape
(40,)
>>> split = X.skb.train_test_split(environment={"X": big[["x", "cat"]]}, random_state=0)
>>> sorted(split)
['X', 'X_test', 'X_train', 'test', 'train']
>>> plan.skb.eval(env, keep_subsampling=True).shape
(5,)
>>> sorted(plan.skb.get_data())
['X', 'y']

```

For libraries that expect `fit(X, y)`, wrap the learner:

```pycon
>>> xy = learner.with_sklearn_interface()
>>> type(xy).__name__
'XySkrubLearner'
>>> xy.fit(big[["x", "cat"]], big["target"]).predict(big[["x", "cat"]]).shape
(40,)

```

Cross-validation can be run from the plan (`.skb.cross_validate(environment=...)`)
or from a learner or search with `skrub.cross_validate(...)`. Both return a
dataframe of scores. See
[tuning and validating](https://skrub-data.org/stable/modules/data_ops/validation/tuning_validating_data_ops.html)
and the
[SkrubLearner API page](https://skrub-data.org/stable/reference/generated/skrub.SkrubLearner.html).

## Reusing, inspecting, exporting

- `.skb.describe_steps()`, `.skb.draw_graph()`, `.skb.report(environment=...)`
  inspect the graph; `.skb.report` also shows per-node timings and previews.
- `.skb.set_name("features")` names a node; `learner.truncated_after("features")`
  reuses an expensive fitted prefix.
- `.skb.freeze_after_fit()` computes a node once during fit and reuses it forever.
- `learner.get_named_params()` / `set_named_params(...)` transfer **named choices**
  between learners; `learner.describe_params()` is for inspection.
- Learners pickle: `pickle.dumps(learner)` / `pickle.loads(...)`.

```pycon
>>> import pickle
>>> isinstance(pickle.loads(pickle.dumps(learner)), skrub.SkrubLearner)
True
>>> feats = X.skb.apply(skrub.TableVectorizer()).skb.set_name("features")
>>> plan2 = feats.skb.apply(LogisticRegression(), y=y)
>>> learner2 = plan2.skb.make_learner().fit(env)
>>> learner2.truncated_after("features").transform({"X": big[["x", "cat"]]}).shape
(40, 2)

```

See
[using part of a plan](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/using_part_of_data_ops_plan.html)
and [exporting](https://skrub-data.org/stable/modules/data_ops/validation/exporting_data_ops.html).

## Caching

```pycon
>>> isinstance(skrub.get_config(), dict)
True
>>> with skrub.config_context(cache=False):
...     skrub.get_config()["cache"]
False

```

Enable disk memoization with `skrub.set_config(cache=".skrub_cache")` (or the
`SKB_CACHE` environment variable). Caching is keyed on a node's own source and
arguments, not on the helper modules it calls, so edits below a cached node can be
missed. Use `no_cache=True` on `.skb.apply_func`, `.skb.apply`, or
`@skrub.deferred` for fast-changing nodes. See
[caching](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/caching.html),
[subsampling](https://skrub-data.org/stable/modules/data_ops/ml_pipeline/subsampling_data.html),
and [customizing configuration](https://skrub-data.org/stable/guides/utilities/customizing_configuration.html).

A multi-table walkthrough is in
[1120_multiple_tables](https://skrub-data.org/stable/auto_examples/02_data_ops/1120_multiple_tables.html);
the sklearn-interface wrapper is in
[1170_sklearn_interface_learner](https://skrub-data.org/stable/auto_examples/02_data_ops/1170_sklearn_interface_learner.html).
API pages for the building blocks:
[var](https://skrub-data.org/stable/reference/generated/skrub.var.html),
[X](https://skrub-data.org/stable/reference/generated/skrub.X.html),
[y](https://skrub-data.org/stable/reference/generated/skrub.y.html),
[as_data_op](https://skrub-data.org/stable/reference/generated/skrub.as_data_op.html),
[deferred](https://skrub-data.org/stable/reference/generated/skrub.deferred.html),
[cross_validate](https://skrub-data.org/stable/reference/generated/skrub.cross_validate.html),
[DataOp.skb.apply](https://skrub-data.org/stable/reference/generated/skrub.DataOp.skb.apply.html),
[DataOp.skb.apply_func](https://skrub-data.org/stable/reference/generated/skrub.DataOp.skb.apply_func.html).
