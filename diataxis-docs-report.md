# Diataxis review of the skrub docs

Scope: the user guide (`skrub/_docs/modules/**` and the section index pages),
the how-to guides (`skrub/_docs/guides/**`) and the gallery
(`skrub/_docs/examples/**`, `skrub/_docs/tutorials/**`).
Not reviewed: `install.rst`, `vision.rst`, `learning_materials.rst`, `development.rst`.
Gallery line ranges come from a read of each file and are approximate.
User guide line numbers refer to the files before the selectors move.

Paths are relative to `skrub/_docs/modules/` unless they start with `guides/`
or `examples/`.

## Status

| Item | State |
|---|---|
| Selectors moved to how-to guides | Done (see "Done so far") |
| Small bugs fixed | Done (see "Done so far") |
| Everything else in this report | Not started |

### Done so far

Selectors:

- `multi_column_operations/selectors.rst` is now a short explanation page: what a
  selector is, the two benefits, a short intro, combining selectors, and links.
  The list of selectors by category and the short-circuit note are in drop-downs.
- `multi_column_operations/type_of_selectors.rst` is removed: it repeated
  `selectors.rst`. The category list moved into a drop-down in `selectors.rst`.
- `multi_column_operations/advanced_selectors.rst` is removed. Its content moved to
  how-to guides.
- New how-to guides in `guides/selectors/`, listed in `howto.rst` under
  "Selecting columns":
  - `01_list_selected_columns.rst`: "How to list the columns a selector picks"
    (label `user_guide_selectors_expand`)
  - `02_apply_to_selected_columns.rst`: "How to drop or transform only the columns
    picked by a selector" (label `selectors_and_transformer`)
  - `03_custom_selection_rule.rst`: "How to select columns with a custom rule"
    (label `user_guide_advanced_selectors`)
  - `04_select_by_null_proportion.rst`: "How to select columns by their proportion
    of null values" (label `user_guide_select_by_null_proportion`)

Bugs fixed:

- `column_level_featurizing.rst`: removed a toctree entry for a file that is not
  in `modules/` (the page lives in `guides/column_operations/`). Added a link to
  it instead.
- `modules/multi_column_operations/drop_uninformative.rst`: added the missing
  `drop_null_fraction` example and fixed the broken last sentence.
- `modules/default_wrangling/apply_to_cols.rst`: finished the cut-off sentence
  about `allow_reject=True`.
- `modules/multi_column_operations/sessionization.rst`: indented the body of the
  `.. warning::` so it renders.
- `guides/table_report/01_alter_appearance.rst`: `table_report_plot_threshold` is
  now `table_report_plots_threshold`.
- `guides/utilities/fetching_datasets.rst`: the multi-table example called
  `fetch_employee_salaries()` after importing `fetch_credit_fraud`, and did not
  import pandas.
- `guides/table_report/04_custom_filters.rst`: added the missing label
  `user_guide_table_report_filters`.
- `examples/01_encoding/0030_datetime_encoder.py`: the reference to the missing
  `0010_dirty_categories.py` now points to `user_guide_table_vectorizer`, and
  `.. note:` is now `.. note::`.
- `examples/03_joining/0060_multiple_key_join.py`: the text said "cross-validated
  accuracy" but the code does a single train/test split.

## How the content was sorted

- **Move to a how-to** when the section reads "to do X, do Y" and a reader could
  arrive with that goal. A how-to is actions only: explanation stays behind and is
  linked.
- **Keep in the user guide** when it explains what an object is, why it exists, or
  how to choose between options.
- **Put in a drop-down** when it is accurate and sometimes needed, but breaks the
  flow: corner cases, long reference tables, caveats, optional extras.

Two collapsible styles exist today: `.. dropdown::` (sphinx-design, in
`data_ops.rst` and now `selectors.rst`) and `.. admonition:: ... :collapsible: closed`
(in `cleaning_dataframes.rst` and `deduplicate_categorical_data.rst`). Pick one.

## 1. Content to move to how-to guides

### Cleaning, encoding and columns

| Page and lines | Proposed how-to | Keep in user guide |
|---|---|---|
| `default_wrangling/cleaning_dataframes.rst` 68-121 | "How to parse numeric-looking strings and downcast to float32 with the Cleaner" | What the Cleaner does, plus the existing collapsed list |
| `default_wrangling/table_vectorizer.rst` 59-103 | "How to customize the encoders of a TableVectorizer" (including `specific_transformers`) | Default encoders and the cardinality threshold |
| `default_wrangling/table_vectorizer.rst` 109-152 | "How to treat numeric-looking IDs as categorical" | One sentence and a link |
| `default_wrangling/tabular_pipeline.rst` 97-146 | "How to add steps to a `tabular_pipeline`" (`.steps` trick and pipeline-as-estimator) | What it builds, and "the logic is simple" |
| `default_wrangling/apply_to_cols.rst` 43-112 | "How to apply different transformers to different columns", and "How to vectorize everything except ID columns" | What `ApplyToCols` is and when to use it |
| `default_wrangling/apply_to_cols.rst` 114-160 | Nothing new: it nearly duplicates `guides/column_operations/advanced_columnwise_operations.rst` 115-175 (same birthday/city example) | A link |
| `tablereport/exploring_dataframes_interactively.rst` 33-49 | Nothing new: JSON, Markdown and the warning repeat `guides/table_report/02_exporting.rst` | A link |
| `column_level_featurizing/feature_engineering_numerical.rst` 52-69 | "How to parse numbers with locale-specific formats" (`decimal`, `thousand`, `parentheses`) | The list of messy-number problems |
| `column_level_featurizing/feature_engineering_datetimes.rst` 226-258 | "How to add periodic or extra features with the DatetimeEncoder" | What the encoder does |
| `multi_column_operations/drop_uninformative.rst` 61-107 | "How to drop columns with many missing values, or only in some columns" | The two heuristics |
| `multi_column_operations/sessionization.rst` 70-102 | "How to compute several session IDs (per user, per user and device)" | Why sessionize, and the leakage warning |
| ~~`multi_column_operations/selectors.rst` 148-237~~ | Done | |
| ~~`multi_column_operations/advanced_selectors.rst`~~ | Done | |

### DataOps

| Page and lines | Proposed how-to | Keep in user guide |
|---|---|---|
| `data_ops/basics/using_previews.rst` 52-95 | "How to set a default value for a variable", and "How to turn off eager checks on large plans" | What previews are |
| `data_ops/basics/control_flow.rst` 134-172 | "How to defer a call such as `read_csv`" | Why `if`/`for` fail, and what `deferred` does |
| `data_ops/ml_pipeline/applying_ml_estimators.rst` (whole page) | "How to apply an estimator or transformer to some columns of a DataOp" | One paragraph |
| `data_ops/ml_pipeline/applying_different_transformers.rst` (whole page) | "How to apply different encoders to different columns in a DataOp" | Nothing |
| `data_ops/ml_pipeline/documenting_data_ops_plan.rst` (whole page) | "How to name and describe nodes" | One sentence |
| `data_ops/ml_pipeline/evaluating_debugging_data_ops.rst` | "How to inspect and debug a plan with `skb.report()`" | One paragraph |
| `data_ops/ml_pipeline/using_part_of_data_ops_plan.rst` (whole page) | "How to bypass or truncate part of a plan" | |
| `data_ops/ml_pipeline/caching.rst` 38-76 | "How to cache DataOps results" (enable, `no_cache`, size limit) | When caching helps |
| `data_ops/ml_pipeline/subsampling_data.rst` (whole page) | "How to subsample for faster development". Gallery `1140_subsampling.py` is already this. | |
| `data_ops/validation/tuning_validating_data_ops.rst` 140-198 | "How to cross-validate with groups" | `mark_as_X/y`, `cross_validate`, `train_test_split` |
| `data_ops/validation/tuning_validating_data_ops.rst` 199-284 | "How to use sample weights or custom scorers" | |
| `data_ops/validation/tuning_validating_data_ops.rst` 287-333 | "How to avoid computing predictions twice" | |
| `data_ops/validation/hyperparameter_tuning.rst` 108-166 | "How to inspect candidate learners and search results" | The idea of `choose_*` |
| `data_ops/validation/hyperparameter_tuning.rst` 171-227 | "How to do feature selection with `choose_from`" | |
| `data_ops/validation/nested_cross_validation.rst` (whole page) | "How to run nested cross-validation" | One sentence on why |
| `data_ops/validation/nesting_choices_choosing_pipelines.rst` 59-110 | "How to make one choice depend on another (`match`)" | |
| `data_ops/validation/nesting_choices_choosing_pipelines.rst` 24-54 | "How to compare whole pipelines with `choose_from(...).as_data_op()`" | |
| `data_ops/validation/exporting_data_ops.rst` 15-68 | "How to save, load and refit a learner". Gallery `1150` is the deployment story. | What a learner is |
| `data_ops/validation/exporting_data_ops.rst` 70-103 | "How to use a learner as a scikit-learn estimator". Gallery `1170` is the same. | |
| `data_ops/validation/tuning_with_optuna.rst` (whole page) | "How to tune DataOps with Optuna" | A short pointer |

## 2. Content for drop-downs

| Page and lines | What to collapse | Why |
|---|---|---|
| `../data_ops.rst` 16-44 | The "Storing state / Tuning / Validation" motivation | Long preamble before the first link |
| `default_wrangling/table_vectorizer.rst` 24-38 | Cleaner internals and the float32 rationale | Detail |
| `default_wrangling/tabular_pipeline.rst` 48-75 | The parameter-choice table | Reference table |
| `default_wrangling/tabular_pipeline.rst` 78-95 | "The logic is simple" | An aside |
| `column_level_featurizing/feature_engineering_categorical.rst` 56-66 | GapEncoder column naming | Special case |
| `column_level_featurizing/feature_engineering_datetimes.rst` 51-78 | Fitted attributes `format_`, `output_dtype_` | Detail |
| `column_level_featurizing/feature_engineering_datetimes.rst` 80-161 | Time zones | About 80 lines of corner-case behaviour |
| `column_level_featurizing/feature_engineering_datetimes.rst` 163-193 | Month-first or day-first caveats | Corner case |
| `column_level_featurizing/feature_engineering_datetimes.rst` 260-276 | Hard-coded periods and spline counts | Reference |
| `column_level_featurizing/feature_engineering_numerical.rst` 76-106 | How the SquashingScaler works | Mechanism |
| `data_ops/basics/control_flow.rst` 106-132 | Unpacking multiple outputs (the CPython bytecode caveat) | Rare |
| `data_ops/basics/control_flow.rst` 145-172 | In-place modification and "other uses of `deferred`" | Secondary |
| `data_ops/ml_pipeline/evaluating_debugging_data_ops.rst` 17-23 | Graphviz versus browser drawing | Environment detail |
| `data_ops/ml_pipeline/evaluating_debugging_data_ops.rst` 36-46 | `eval=False` and `output_dir` | Options |
| `data_ops/ml_pipeline/caching.rst` 44-50, 65-93 | The note, pruning, and "the cache can be stale" | Keep the "experimental" notice visible |
| `data_ops/validation/tuning_validating_data_ops.rst` 258-284 | `with_scoring(None)` and the "doesn't change outputs" detail | Detail |
| `data_ops/validation/hyperparameter_tuning.rst` 55-105 | The default-outcome table (`choice-defaults-table`) | Reference. Keep the warning at 36-52 visible. |
| `data_ops/validation/tuning_with_optuna.rst` 103-122, 183-219 | Storage, parallelism, dashboard | Optional extras |
| `guides/utilities/customizing_configuration.rst` 51-108 | The configuration table | A how-to page with a reference table in it. Better as its own reference page. |
| `guides/featurizing/01_describe_transformations.rst` 67-77 | "Reading the report" | Explanation inside a how-to |
| ~~`multi_column_operations/selectors.rst`~~ | Done (category list, short-circuit note) | |
| ~~`multi_column_operations/type_of_selectors.rst`~~ | Done (merged into `selectors.rst`) | |

Keep these visible: the warnings in `hyperparameter_tuning.rst:36`,
`joining_tables/assembling.rst:13`, `sessionization.rst:61`, and the Markdown
warning in the TableReport pages.

## 3. Duplicated content to remove

- **Reject columns:** `apply_to_cols.rst` 114-155 repeats the how-to guide on
  `allow_reject`.
- **TableReport export:** the user guide page repeats `02_exporting.rst`. The
  "notebook cell or `.open()`" sentence also appears twice on the same page
  (lines 33 and 61).
- **Optuna:** `hyperparameter_tuning.rst` 140-152 repeats `tuning_with_optuna.rst`.
- **Learner:** "what is a learner" appears in `what_are_data_ops.rst`,
  `exporting_data_ops.rst` and `building_data_ops_plan.rst`.
- **Sessionization:** the "what is a session" text appears in `sessionization.rst`,
  gallery `0110` and `examples/FIXME/1170`.
- **Gallery against user guide:** pick one canonical home for each pair and link
  from the other.
  - `0050_deduplication.py` and `deduplicate_categorical_data.rst`
  - `1131_optuna_choices.py` and `tuning_with_optuna.rst`
  - `1140_subsampling.py` and `subsampling_data.rst`
  - `0030_datetime_encoder.py` and `feature_engineering_datetimes.rst`
  - `1130_choices.py` and `hyperparameter_tuning.rst`
- **Overloaded example:** `0010_encodings.py` (377 lines) mixes a tutorial, three
  how-tos and a "why `ToCategorical` for HGB" section that repeats
  `tabular_pipeline.rst`.
- ~~Selectors: `selectors.rst` and `type_of_selectors.rst` repeated the same
  examples~~ Done.

## 4. What stays in the user guide

- What each object is, why it exists, and how to choose between options. For
  example the encoder comparison table, `data_ops_vs_alternatives`, the concept of
  a learner, and why control flow needs `deferred`.
- The two tutorials (`0000_getting_started`, `1111_data_ops_quick_tour`) as entry
  points.

After the moves, most pages would be 20-60 lines. Rough estimate: the user guide
text shrinks by about a third.

## 5. Gallery notes

- **Real tutorials:** `0000_getting_started`, `1111_data_ops_quick_tour`,
  `0000_table_report`.
- **How-tos in disguise:** `1140`, `1170`, `1131`, `1150`, `0120`, `0050`, `0010`.
  Link them from the how-to index.
- **"Compare X vs Y" explanation pieces:** most encoding and joining examples.
- **Split candidates:** `0010_encodings` and `0040_fuzzy_joining`.
- **Collapse noise:** data-generation and plotting helpers in `1150`, `0020`,
  `0030`, `1160` and `0060`.
- **Collapsibles already in use:** `0000_getting_started`, `0000_table_report`,
  `1120`, `FIXME/1170`.
- **Merge or pick one:** `FIXME/1170_session_encoder.py` and
  `0110_session_encoder.py`.
- **Cosmetic:** the `1150_use_case.py` title underline is shorter than the title.
- **Undocumented in `modules/`:** `freeze_after_fit` (used in `1160_pytorch.py`).

## 6. Bugs found

Fixed (see "Done so far"): the broken toctree entry, `drop_uninformative.rst`,
the cut-off sentence in `apply_to_cols.rst`, the `sessionization.rst` warning, the
config key typo, `fetching_datasets.rst`, the missing label in
`04_custom_filters.rst`, the dead reference in `0030_datetime_encoder.py`, and the
"cross-validated" wording in `0060_multiple_key_join.py`.

Still open: the `1150_use_case.py` title underline (cosmetic).

## 7. Things to watch when moving content

- **Doctests:** many `>>>` blocks are doctested. `pixi run -e test test-user-guide`
  runs `pytest skrub/_docs/**/*.rst`. Moved pages must keep passing.
- **Labels:** other pages link to labels such as `user_guide_drop_uninformative`,
  `user_guide_data_ops_truncating_dataplan`, `user_guide_selectors` and
  `user_guide_single_column_transformer`. Keep them or update the links.
- **`howto.rst`:** it needs sections for the new groups (Selecting columns is
  done; DataOps and Joining are not).
- **Source of truth:** edit `skrub/_docs/`. The copies in `doc/` are made at build
  time and are gitignored.
