# Joining tables

## Default: plain dataframe joins inside Data Ops

Join tables with ordinary pandas/polars `merge`/`join` inside a skrub Data Ops
plan. The plan records the operation and replays it leak-free on new data, so no
dedicated joiner is needed. When the auxiliary table has several rows per key,
aggregate it with `groupby` before merging, so each main-table row gets exactly
one match:

```pycon
>>> import pandas as pd
>>> import skrub
>>> orders = skrub.var("orders", pd.DataFrame({"product": ["pen", "cup", "pen"], "qty": [1, 2, 3]}))
>>> sales = skrub.var("sales", pd.DataFrame({"product": ["pen", "pen", "cup"], "revenue": [10.0, 20.0, 5.0]}))
>>> totals = sales.groupby("product").agg({"revenue": "sum"})
>>> joined = orders.merge(totals.reset_index(), on="product", how="left")
>>> sorted(joined.skb.eval().columns)
['product', 'qty', 'revenue']

```

Keep every table needed at predict time as a separate `skrub.var` so new data can
be passed through the environment, e.g.
`joined.skb.eval({"orders": new_orders, "sales": new_sales})`. A worked example
is the [multi-table Data Ops
example](https://skrub-data.org/stable/auto_examples/02_data_ops/1120_multiple_tables.html).

## skrub's joiners and `deduplicate`: not recommended

`Joiner`, `fuzzy_join`, `AggJoiner`, `MultiAggJoiner`, `AggTarget`,
`InterpolationJoiner` and `deduplicate` are **not recommended**. [The
docs](https://skrub-data.org/stable/modules/joining_tables/assembling.html) warn
that they are designed for small-to-medium data only:

- the auxiliary table is stored in the fitted transformer, so memory grows with it;
- the transformer is frozen after fitting: if the table changes, you must refit;
- fuzzy matching vectorizes the key columns and runs a nearest-neighbour search,
  which is slow on large data.

`deduplicate` is almost useless on most real data: do not use it to clean
categories. For dirty categories with typos or variants, use encoders that
handle them (`StringEncoder`, or the `TableVectorizer` defaults), or explicit,
reviewed mappings.

## Rule for agents

Do not reach for skrub's joiners or `deduplicate` by default. Use them only if
the user explicitly asks, and then read the warning on the API page first, test
on a sample, and tell the user about the limitations above.
