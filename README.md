# Applied Machine Learning coursework

[![CI](https://github.com/dpologdvinity/applied-ml-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/dpologdvinity/applied-ml-projects/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)

Three end-to-end studies from Columbia's Applied Machine Learning course (COMS 4995, Fall 2026):
a tabular classification problem with messy clinical data, a trees-versus-neural-network
comparison on an imbalanced credit dataset, and a small decoder-only Transformer trained from
scratch. Each folder has the notebook, the report I submitted (PDF and LaTeX source) and the
figures the notebook produced. Every notebook also runs on Kaggle.

| Project | Question | Result | Notebook | Kaggle | Report |
| --- | --- | --- | --- | --- | --- |
| [Heart disease](heart-disease/) | On all 920 UCI patients from four hospitals, how do Naive Bayes and linear classifiers compare, and what does Laplace smoothing buy? | Best test AUC 0.881 (Bernoulli NB), best accuracy 0.821 (linear models); smoothing cut small-sample log-loss from 3.39 to 0.88 | [uci-heart-disease.ipynb](heart-disease/uci-heart-disease.ipynb) | [notebook](https://www.kaggle.com/code/kaitlynbassford/uci-heart-disease-920-patients-nb-vs-linear) | [PDF](heart-disease/report/Bassford_A1_Report.pdf) |
| [Credit default](credit-default/) | On 30,000 Home Credit applicants with 8% defaults, does gradient boosting or an MLP predict default better, and at what cost? | Test average precision 0.210 vs 0.211, a statistical tie (bootstrap 95% CI of the difference −0.021 to +0.020); boosting trained 4–5× faster | [hw2_home_credit.ipynb](credit-default/hw2_home_credit.ipynb) | [notebook](https://www.kaggle.com/code/kaitlynbassford/home-credit-default-xgboost-vs-mlp) | [PDF](credit-default/report/Bassford_A2_Report.pdf) |
| [Tiny Shakespeare Transformer](tiny-shakespeare-transformer/) | What does a second Transformer block do to a from-scratch next-token model under a fixed training budget? | Validation perplexity 33.33 → 32.03 over 106,001 targets; the 2-block model peaked about 1,000 steps earlier and overfit sooner | [hw3_tiny_shakespeare_transformer.ipynb](tiny-shakespeare-transformer/hw3_tiny_shakespeare_transformer.ipynb) | [notebook](https://www.kaggle.com/code/kaitlynbassford/tiny-shakespeare-transformer-1-vs-2-blocks) | [PDF](tiny-shakespeare-transformer/report/Bassford_A3_Report.pdf) |

## Heart disease: 920 patients, not 303

**Data.** The [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
combines records from four hospitals (Cleveland, Hungary, Switzerland and the VA Long Beach).
The `ucimlrepo` loader the UCI page recommends returns only the 303 Cleveland rows, so the
notebook reads the four processed files directly and works with all 920 patients.

**Cleaning.** Ten of the thirteen features have missing values once all four hospitals are
included. 172 patients have a cholesterol of exactly 0, which is not survivable, so those zeros
become missing values before imputation (otherwise the imputer would fill only the 30 visible
gaps and leave 172 fake zeros). Dropping incomplete rows would leave 299 patients, 297 of them
from Cleveland, so the notebook imputes instead, fitting medians on the training split only.
Two duplicate rows are dropped (918 patients remain). Split: 734 training patients, 184 held-out
test patients, stratified.

**Models and results** (test set, threshold 0.5):

| Model | Accuracy | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| Bernoulli Naive Bayes, no smoothing | 0.799 | 0.849 | 0.775 | 0.810 | 0.881 |
| Bernoulli Naive Bayes, α = 10 (CV-chosen) | 0.793 | 0.848 | 0.765 | 0.804 | 0.881 |
| Linear regression on the 0/1 target | 0.821 | 0.856 | 0.814 | 0.834 | 0.874 |
| Ridge, α = 30 | 0.821 | 0.856 | 0.814 | 0.834 | 0.878 |
| Lasso, α = 0.01 | 0.821 | 0.842 | 0.833 | 0.837 | 0.876 |

Lasso zeroed 10 of the 22 features, including both blood-pressure features. On the full
training set smoothing barely changes anything, so the notebook also trains Naive Bayes on 30
random subsets of 40 patients: without smoothing, an average of 60.8 of the 184 test patients get
a probability of exactly 0 or 1 and log-loss is 3.39; with α = 1 it is 0.88, and smoothing wins
in 28 of 30 repeats. The report's limitations section notes that 184 test patients give a
standard error of about 2.8 accuracy points, larger than most gaps between models.

## Credit default: XGBoost vs an MLP, seven configurations each

**Data.** `application_train.csv` from the Kaggle
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
competition. The notebook draws a 30,000-row stratified sample (8.07% defaults) and makes a
stratified 70/15/15 train/validation/test split. The competition data cannot be redistributed,
so it is not in this repository; see [credit-default/data/README.md](credit-default/data/README.md).

**Method.** Both models get the same split and the same seven-configuration search, varied one
dimension at a time: learning rate, depth and L2 regularization for XGBoost; layer sizes,
learning rate and L2 (`alpha`) for the scikit-learn MLP. Trees take the raw columns with native
missing-value handling; the MLP gets imputation, one-hot encoding and scaling, fitted on the
training split only. The primary metric is average precision because the classes are imbalanced.

**Results.** Test average precision 0.210 (XGBoost) vs 0.211 (MLP). A bootstrap over the 4,500
test rows (1,000 resamples) gives a 95% interval of [−0.021, +0.020] for the difference, so the
test set cannot tell the models apart. At the default 0.5 threshold both models reach about 92%
accuracy, which equals predicting "no default" for everyone (91.9%). Tuning the threshold on the
validation split raised XGBoost's recall from 0.000 to 0.405 at precision 0.227, and the MLP's to
0.303 at precision 0.243, about three times the 8% base rate. XGBoost trained the final model
about 4× faster and the whole search about 5× faster, and was less sensitive to its
hyperparameters, so the report recommends it for this task.

## Tiny Shakespeare Transformer: one block vs two

**Data.** [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
from Andrej Karpathy's char-rnn repository, downloaded 2026-12-01; the notebook checks the file's
SHA-256 so every run uses the same text. The first 80% of characters are training text and the
last 20% validation, split before the tokenizer is fit.

**Method.** A byte-pair-encoding tokenizer (vocabulary 500) fit on the training text only;
windows of 50 tokens with shifted targets; a from-scratch causal decoder in PyTorch (token
embeddings, sinusoidal positions, multi-head causal self-attention, RMSNorm, feed-forward
blocks). Correctness checks confirm that every attention weight on a future position is exactly
zero and that changing future tokens leaves earlier logits unchanged. The one-block baseline
(326,644 parameters) and the two-block variant (524,660) share the split, tokenizer, seed,
batch order, optimizer and 5,000-step budget; checkpoints are selected on validation loss.

**Results.** Validation perplexity over the same 106,001 non-padding targets: 33.33 for one block,
32.03 for two. The second block reached its best checkpoint about 1,000 steps sooner, then overfit
sooner and harder (validation loss rose 0.29 after its best step, against 0.06 for the baseline).
Attention heatmaps of the selected two-block checkpoint show a previous-token head and heads that
attend to the newline that starts each speaker turn. One seed and one run per configuration, so
a 0.04-nat difference could change with another seed.

## How to run

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab
```

Open a notebook and run all cells. The heart-disease and Tiny Shakespeare notebooks download
their data; for the credit-default notebook, follow
[credit-default/data/README.md](credit-default/data/README.md) first. The Tiny Shakespeare
notebook trains in under a minute per configuration on a T4 GPU and also runs on a CPU (slower).

The Kaggle copies in [`kaggle/`](kaggle/) are generated from these notebooks by
`kaggle/push.py`, which adds a header cell linking back here and changes the data paths to
Kaggle's read-only `/kaggle/input` mounts.

## My role and AI tools

I chose the datasets and the questions, picked the cleaning, feature and modelling choices from
the options Claude Code laid out, answered the guided interpretation questions, reviewed the
outputs and had Codex review the first two studies independently. Claude Code wrote the notebook
code and drafted the report text. Each report ends with an AI Tool Usage Disclosure section that
states the split exactly; the course allowed AI tools and asked us to be ready to explain our
own code.

## Layout

```
heart-disease/                 notebook, report (PDF + LaTeX), figures and the results table
credit-default/                notebook, report, figures (tables as CSV/JSON), data/README.md
tiny-shakespeare-transformer/  notebook, report, figures, artifacts/ (metrics and attention stats)
kaggle/                        kernel metadata and the script that publishes the Kaggle copies
```

## License

[MIT](LICENSE) for the code and notebooks. The datasets belong to their publishers: UCI Heart
Disease (CC BY 4.0), Home Credit Default Risk (Kaggle competition rules) and Tiny Shakespeare
(Project Gutenberg text, via Karpathy's repository).
