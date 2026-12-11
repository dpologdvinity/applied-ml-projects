# Layout

Each top-level folder is one self-contained study: a notebook that runs end to end, the
report built from its outputs, and the figures and tables the notebook wrote.

```
heart-disease/
  uci-heart-disease.ipynb         downloads the four UCI hospital files, cleans, splits, trains
  figures/                        every figure in the report plus results_table.csv
  report/                         report.tex and the submitted PDF
credit-default/
  hw2_home_credit.ipynb           samples 30,000 rows, runs both 7-configuration searches
  data/                           download instructions only (competition data is not committed)
  figures/                        curves, confusion matrices, and the CSV/JSON tables in the report
  report/
tiny-shakespeare-transformer/
  hw3_tiny_shakespeare_transformer.ipynb   tokenizer, model, both training runs, heatmaps
  artifacts/                      metrics.json and attention_viz.json from the submitted run
  figures/
  report/
kaggle/
  push.py                         builds each Kaggle copy and pushes it with the Kaggle CLI
  <project>/kernel-metadata.json  Kaggle notebook id, data sources and hardware
```

Data flows one way: notebook → `figures/` and `artifacts/` → `report/report.tex`. The notebooks
never read from the report or from each other. Checkpoints (`*.pt`) and the zipped Colab outputs
are excluded; `metrics.json` records the environment, data checksum and every number the report
quotes.
