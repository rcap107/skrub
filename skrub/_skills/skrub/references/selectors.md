# Selectors and column operations

`skrub.selectors` is a composable column-selection language used by
`ApplyToCols`, `SelectCols`, `DropCols`, `TableReport` filters, and Data Ops.
Import it as `from skrub import selectors as s`.

```pycon
>>> import pandas as pd
>>> from skrub import selectors as s
>>> df = pd.DataFrame({"age": [20, 40], "salary": [1.0, 2.0],
...                    "city": ["paris", "rome"], "note": ["a", None]})
>>> s.select(df, s.numeric()).columns.tolist()
['age', 'salary']
>>> s.select(df, s.string()).columns.tolist()
['city', 'note']
>>> s.select(df, s.has_nulls()).columns.tolist()
['note']
>>> s.select(df, s.numeric() & ~s.cols("salary")).columns.tolist()
['age']

```

## Selector families

- **By dtype:** `numeric()`, `integer()`, `float()`, `string()`, `categorical()`,
  `boolean()`, `any_date()`, `object()`, `has_dtype(...)`.
- **By name:** `cols("a", "b")`, `glob("price_*")`, `regex(r"^id_\d+$")`,
  `filter_names(fn)`.
- **By data properties:** `cardinality_below(40)`, `has_nulls()`, `filter(fn)`.
- **Composition:** `all()`, `inv(sel)` / `~sel`, `sel_a & sel_b`, `sel_a | sel_b`,
  `sel_a - sel_b`.
- **Preview:** `s.select(df, sel)` and `s.drop(df, sel)` return the matched
  frame.

Selectors are resolved against the dataframe at fit time, so they survive schema
drift instead of hard-coding names. Details:
[selectors](https://skrub-data.org/stable/modules/multi_column_operations/selectors.html),
[types of selectors](https://skrub-data.org/stable/modules/multi_column_operations/type_of_selectors.html),
[advanced selectors](https://skrub-data.org/stable/modules/multi_column_operations/advanced_selectors.html).

## `ApplyToCols`

`skrub.ApplyToCols(transformer, cols=...)` applies a transformer to the matched
columns and passes the rest through unchanged. `exclude_cols` subtracts,
`keep_original` keeps the inputs, and `allow_reject` tolerates rejects. It
automatically distinguishes single-column transformers from ordinary scikit-learn
transformers.

```pycon
>>> import skrub
>>> from sklearn.preprocessing import StandardScaler
>>> out = skrub.ApplyToCols(StandardScaler(), cols=s.numeric()).fit_transform(df)
>>> sorted(out.columns)
['age', 'city', 'note', 'salary']

```

Two gotchas:

- **Order matters** when selectors look at dtypes. Encoding strings into numeric
  columns and then scaling with `s.numeric()` will also scale the freshly encoded
  columns; put the scale step before the encode step if that is not what you want.
- `ApplyToCols` expects dense output, so use `OneHotEncoder(sparse_output=False)`.

Use `allow_reject=True` with skrub single-column transformers to skip columns they
cannot handle (they raise `RejectColumn` internally) instead of failing the whole
fit. See
[apply to cols](https://skrub-data.org/stable/modules/default_wrangling/apply_to_cols.html),
[advanced column-wise operations](https://skrub-data.org/stable/guides/column_operations/advanced_columnwise_operations.html),
and the [ApplyToCols API page](https://skrub-data.org/stable/reference/generated/skrub.ApplyToCols.html).

## Selecting and dropping as pipeline steps

`SelectCols(cols)`, `DropCols(cols)`, and `Drop` are transformers, so they belong
inside a `Pipeline`. `SelectCols` raises if a requested name is missing;
`DropCols` removes matched columns. API pages:
[SelectCols](https://skrub-data.org/stable/reference/generated/skrub.SelectCols.html),
[DropCols](https://skrub-data.org/stable/reference/generated/skrub.DropCols.html),
[Drop](https://skrub-data.org/stable/reference/generated/skrub.Drop.html).

`DropUninformative` drops a column when its null fraction is too high or it is
constant; `DropSimilar` drops one column of every pair whose Cramér's V exceeds a
threshold. Both are useful as explicit steps; `Cleaner` already uses
`DropUninformative`. See
[drop uninformative](https://skrub-data.org/stable/modules/multi_column_operations/drop_uninformative.html),
[DropUninformative](https://skrub-data.org/stable/reference/generated/skrub.DropUninformative.html),
[DropSimilar](https://skrub-data.org/stable/reference/generated/skrub.DropSimilar.html).

```pycon
>>> from skrub import DropUninformative
>>> skrub.ApplyToCols(DropUninformative(drop_if_constant=True)).fit_transform(
...     pd.DataFrame({"const": ["x", "x"], "v": [1, 2]})).columns.tolist()
['v']

```

## Custom single-column transformers

Subclass `skrub.core.SingleColumnTransformer` when one column maps to one or more
output columns. Raise `skrub.core.RejectColumn` when the column is not applicable;
combined with `ApplyToCols(..., allow_reject=True)` this lets the transformer
skip incompatible columns.

```pycon
>>> from skrub.core import SingleColumnTransformer, RejectColumn
>>> class AddOne(SingleColumnTransformer):
...     def fit_transform(self, column, y=None):
...         if not pd.api.types.is_numeric_dtype(column):
...             raise RejectColumn("not numeric")
...         return column + 1
...     def transform(self, column):
...         return column + 1
>>> skrub.ApplyToCols(AddOne(), allow_reject=True).fit_transform(df[["age", "city"]]).to_dict("list")
{'age': [21, 41], 'city': ['paris', 'rome']}

```

See
[SingleColumnTransformer](https://skrub-data.org/stable/reference/generated/skrub.core.SingleColumnTransformer.html)
and [RejectColumn](https://skrub-data.org/stable/reference/generated/skrub.core.RejectColumn.html).
A worked example is
[0010_apply_to_cols](https://skrub-data.org/stable/auto_examples/0010_apply_to_cols.html).
