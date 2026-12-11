# Exploring dataframes

`TableReport` is an interactive HTML summary of a dataframe (or Series / 1D–2D
numpy array): preview, per-column stats, distributions, and associations. Open it
in a notebook just by displaying it, or call `.open()` in a script.

```pycon
>>> import pandas as pd
>>> import skrub
>>> df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"], "c": [1.0, None, 3.0]})
>>> report = skrub.TableReport(df)
>>> report.markdown().splitlines()[0]
'# DataFrame Report'
>>> report.dict()["n_rows"], report.dict()["n_columns"]
(3, 3)

```

## What it gives you

- **Table** tab: a copy-friendly preview (first and last rows, not the whole
  frame).
- **Stats** tab: dtype, null count/fraction, cardinality, and numeric summary.
- **Distributions** tab: histograms and bar plots; its outlier marks use a simple
  IQR rule, so do not treat them as reliable detection.
- **Associations** tab: Pearson correlation for numeric pairs and Cramér's V for
  all pairs. Perfect associations (e.g. `education` / `education-num`) mean one
  column is redundant.

Constructor switches worth knowing: `n_rows`, `title`, `column_filters`,
`plot_distributions`, `compute_associations`, and `open_tab`
(`"table"`, `"stats"`, `"distributions"`, `"associations"`). See
[the TableReport guide](https://skrub-data.org/stable/modules/tablereport/exploring_dataframes_interactively.html)
and the
[TableReport API page](https://skrub-data.org/stable/reference/generated/skrub.TableReport.html).

## Exporting and programmatic use

`TableReport` exposes `.html()`, `.html_snippet()`, `.json()`, `.dict()`,
`.markdown()`, `.write_html(path)`, and `.write_json(path)`. `.markdown()` is
handy for pasting a compact summary into a message or an agent prompt; `.json()`
includes distribution SVGs unless you construct the report with
`plot_distributions=False`.

The report does **not** sanitize column names or frequent values. Do not feed the
content of a large or untrusted dataset to an agent. Exporting details are in
[the exporting guide](https://skrub-data.org/stable/guides/table_report/02_exporting.html).

## Associations without the HTML

```pycon
>>> assoc = skrub.column_associations(df)
>>> assoc.columns.tolist()
['left_column_name', 'left_column_idx', 'right_column_name', 'right_column_idx', 'cramer_v', 'pearson_corr']
>>> assoc.shape
(3, 6)
>>> skrub.column_associations(df, compute_pearson=False).columns.tolist()[-1]
'cramer_v'

```

Each unordered column pair appears once, sorted from most to least associated.
Numeric columns are binned and categoricals capped at their 10 most frequent
values before computing Cramér's V, so it is a rough screen, not a test. See
[finding correlated columns](https://skrub-data.org/stable/guides/table_report/03_finding_correlated_columns.html)
and the
[column_associations API page](https://skrub-data.org/stable/reference/generated/skrub.column_associations.html).

## Large tables

Distribution plotting and association computation are expensive. They are
disabled automatically above 30 columns; force them with `True` or turn them off
with `False`. The thresholds are configurable globally with
`skrub.set_config(table_report_plots_threshold=..., table_report_associations_threshold=...)`.
See [customizing configuration](https://skrub-data.org/stable/guides/utilities/customizing_configuration.html).

## `patch_display` caveats

```pycon
>>> skrub.patch_display()
>>> skrub.unpatch_display()

```

`patch_display()` replaces the notebook repr of pandas/polars objects with a
`TableReport`; `unpatch_display()` restores it. Use it when exploring a whole
frame. **Do not** rely on the report produced from a sliced frame such as
`df.head()`: stats and distributions are then computed on a few rows and are
misleading. Also avoid patching inside library code or pipelines, where the HTML
repr is unwanted. Custom filters are covered in
[the custom filters guide](https://skrub-data.org/stable/guides/table_report/04_custom_filters.html);
appearance tweaks are in
[the appearance guide](https://skrub-data.org/stable/guides/table_report/01_alter_appearance.html).
