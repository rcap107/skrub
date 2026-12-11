# Cleaning and encoding

## `Cleaner`: first, light-touch sanitization

`Cleaner` is meant to run early. It replaces common null strings (`"?"`, `"NULL"`,
…), drops uninformative columns, parses datetimes, and gives categoricals a
consistent dtype. Optional conversions are off by default: `parse_numbers=True`
parses strings that look numeric, `cast_to_float32=True` narrows numeric columns,
and `cast_to_str=True` turns the remaining non-numeric, non-categorical,
non-datetime columns into strings. It deliberately avoids heavy feature
engineering; that is `TableVectorizer`'s job.

```pycon
>>> import pandas as pd
>>> import skrub
>>> df = pd.DataFrame({
...     "num": [1, 2, 3, 4],
...     "price": ["1.5", "2.5", None, "4.5"],
...     "when": ["03 Jan 2020", "04 Jan 2020", "05 Jan 2020", "06 Jan 2020"],
...     "empty": [None, None, None, None],
... })
>>> cleaned = skrub.Cleaner(parse_numbers=True).fit_transform(df)
>>> cleaned.columns.tolist()
['num', 'price', 'when']
>>> cleaned["price"].dtype.kind, cleaned["when"].dtype.kind
('f', 'M')

```

The cast parameters are `parse_numbers`, `cast_to_float32`, and `cast_to_str`
(all `False` by default); the API page lists the full set. Column dropping uses
`DropUninformative`, whose parameters are `drop_null_fraction` (default `1.0`,
so only all-null columns are dropped) and `drop_if_constant` (default `False`).
See
[cleaning dataframes](https://skrub-data.org/stable/modules/default_wrangling/cleaning_dataframes.html)
and the [Cleaner API page](https://skrub-data.org/stable/reference/generated/skrub.Cleaner.html).

## `TableVectorizer`: one table to numeric features

`TableVectorizer` runs a `Cleaner` first, then sends each column to a
type/cardinality-appropriate encoder. It is the backbone of a single-table
pipeline; it does not impute or scale, because not every model needs that.

```pycon
>>> X = pd.DataFrame({
...     "amount": [1.0, 2.0, None, 4.0],
...     "city": ["a", "b", "a", "c"],
...     "when": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"]),
... })
>>> out = skrub.TableVectorizer().fit_transform(X)
>>> out.shape
(4, 8)
>>> "city_c" in out.columns
True

```

By default it one-hot encodes low-cardinality columns, uses `StringEncoder` for
high-cardinality strings, passes numerics through, and expands datetimes with
`DatetimeEncoder`. Override chosen columns with
`specific_transformers=[(SquashingScaler(), ["amount"])]` and inspect what was
fitted via `tv.transformers_`; the full parameter set is on the API page. See
[table vectorizer](https://skrub-data.org/stable/modules/default_wrangling/table_vectorizer.html)
and the
[TableVectorizer API page](https://skrub-data.org/stable/reference/generated/skrub.TableVectorizer.html).

## `tabular_pipeline`: baseline with good defaults

```pycon
>>> [name for name, _ in skrub.tabular_pipeline("classifier").steps]
['tablevectorizer', 'histgradientboostingclassifier']
>>> from sklearn.linear_model import Ridge
>>> [name for name, _ in skrub.tabular_pipeline(Ridge()).steps]
['tablevectorizer', 'simpleimputer', 'squashingscaler', 'ridge']

```

Pass `"classifier"` / `"classification"`, `"regressor"` / `"regression"`, any
scikit-learn estimator, or even a model pipeline (its steps are kept and wrapped
with the usual preprocessing). Linear models get an imputer and
`SquashingScaler`; tree models skip scaling. Treat the exact heuristics as an
implementation detail. See
[tabular pipeline](https://skrub-data.org/stable/modules/default_wrangling/tabular_pipeline.html)
and the
[tabular_pipeline API page](https://skrub-data.org/stable/reference/generated/skrub.tabular_pipeline.html).

## Encoders and scalers

Only use names that exist in this version:

- **Strings:** `StringEncoder` (default, character n-gram TF-IDF + SVD),
  `GapEncoder` (interpretable topics, supports `partial_fit`), `MinHashEncoder`
  (fast hashing for very large columns), `SimilarityEncoder` (n-gram similarity
  to categories), `CatEncoder` (one-hot plus target encoding; **needs `y`**),
  `LLMEncoder` (sentence-transformer embeddings; optional dependency).
- **Datetimes:** `DatetimeEncoder` plus the `ToDatetime` transformer (and
  `skrub.to_datetime` function). `ToFloat` parses formatted numbers.
  `ToCategorical` and `DurationToFloat` handle their named cases.
- **Scaling:** `SquashingScaler` robustly centers/scales then softly clips
  outliers; it preserves NaNs.

```pycon
>>> s = pd.Series(["paris", "london", "paris", "rome"], name="city")
>>> skrub.StringEncoder(n_components=2, random_state=0).fit_transform(s).shape
(4, 2)
>>> when = pd.DataFrame({"when": pd.date_range("2020-01-01", periods=40, freq="h")})
>>> enc = skrub.DatetimeEncoder(periodic_encoding="spline")
>>> any("spline" in c for c in enc.fit_transform(when).columns)
True

```

`DatetimeEncoder` supports `resolution`, `add_weekday`, `add_total_seconds`,
`add_day_of_year`, and `periodic_encoding` of `None`, `"circular"`, or
`"spline"`. `SessionEncoder` adds a session id from event timestamps:

```pycon
>>> from skrub.datasets import make_retail_events
>>> events = make_retail_events(n_users=5, n_events=40, random_state=0).X
>>> enc = skrub.SessionEncoder(timestamp_col="timestamp", split_by="user_id")
>>> sess = enc.fit_transform(events)
>>> enc.session_id_column_
'timestamp_session_id'
>>> sess[enc.session_id_column_].nunique() > 1
True

```

`SquashingScaler` takes a 2-D frame and returns an array:

```pycon
>>> import numpy as np
>>> scaled = skrub.SquashingScaler().fit_transform(pd.DataFrame({"v": [1.0, 2.0, 100.0, np.nan]}))
>>> np.round(scaled, 2).ravel().tolist()
[-0.02, 0.0, 1.65, nan]

```

Guides: [categorical features](https://skrub-data.org/stable/modules/column_level_featurizing/feature_engineering_categorical.html),
[datetimes](https://skrub-data.org/stable/modules/column_level_featurizing/feature_engineering_datetimes.html),
[numerical features](https://skrub-data.org/stable/modules/column_level_featurizing/feature_engineering_numerical.html),
[sessionization](https://skrub-data.org/stable/modules/multi_column_operations/sessionization.html).
Encoder API pages:
[StringEncoder](https://skrub-data.org/stable/reference/generated/skrub.StringEncoder.html),
[LLMEncoder](https://skrub-data.org/stable/reference/generated/skrub.LLMEncoder.html),
[CatEncoder](https://skrub-data.org/stable/reference/generated/skrub.CatEncoder.html),
[GapEncoder](https://skrub-data.org/stable/reference/generated/skrub.GapEncoder.html),
[MinHashEncoder](https://skrub-data.org/stable/reference/generated/skrub.MinHashEncoder.html),
[SimilarityEncoder](https://skrub-data.org/stable/reference/generated/skrub.SimilarityEncoder.html),
[DatetimeEncoder](https://skrub-data.org/stable/reference/generated/skrub.DatetimeEncoder.html),
[SessionEncoder](https://skrub-data.org/stable/reference/generated/skrub.SessionEncoder.html),
[SquashingScaler](https://skrub-data.org/stable/reference/generated/skrub.SquashingScaler.html),
[ToDatetime](https://skrub-data.org/stable/reference/generated/skrub.ToDatetime.html),
[to_datetime](https://skrub-data.org/stable/reference/generated/skrub.to_datetime.html),
[ToFloat](https://skrub-data.org/stable/reference/generated/skrub.ToFloat.html),
[ToCategorical](https://skrub-data.org/stable/reference/generated/skrub.ToCategorical.html),
[DurationToFloat](https://skrub-data.org/stable/reference/generated/skrub.DurationToFloat.html).
Worked encoding examples:
[0010_encodings](https://skrub-data.org/stable/auto_examples/01_encoding/0010_encodings.html),
[0020_text_with_string_encoders](https://skrub-data.org/stable/auto_examples/01_encoding/0020_text_with_string_encoders.html),
[0030_datetime_encoder](https://skrub-data.org/stable/auto_examples/01_encoding/0030_datetime_encoder.html).
