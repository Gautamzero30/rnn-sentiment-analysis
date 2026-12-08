# IMDb Sentiment Analysis with Recurrent Neural Networks

A reproducible, sequence-based PyTorch project that classifies IMDb movie
reviews as positive or negative. It compares a Vanilla RNN, LSTM, and GRU
using identical data splits, validation-based early stopping, and a held-out
test set.

**Built by Gautam.**

## Problem

Given a movie review, predict its binary sentiment. This project focuses on
learning from word order and recurrent hidden states rather than treating a
review as a fixed bag of TF-IDF features.

## Dataset

The project uses the 50,000-review IMDb dataset distributed as
[`IMDB Dataset.csv`](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews),
with `review` and `sentiment` columns (`positive` / `negative`). Download the
CSV from Kaggle and place it in the repository root, or pass its location with
`--data-path`.

The supplied local CSV is about 63 MiB. It is intentionally excluded from Git:
it is a large, publicly downloadable source file and does not need versioned
storage for this experiment. Git LFS is not used. Removing it from the current
Git index leaves the local file untouched; previously committed Git history is
not rewritten.

In the supplied file, the loader found 50,000 rows, no incomplete rows, and
418 duplicate reviews, leaving 49,582 usable examples. Conflicting labels on
duplicate review text are reported as an error rather than silently resolved.

## Project structure

```text
.
├── notebook.ipynb             # Original exploratory notebook, retained for audit
├── requirements.txt
├── src/
│   ├── dataset.py              # CSV validation, deduplication, batch padding
│   ├── evaluate.py             # Test metrics and prediction helper
│   ├── model.py                # Vanilla RNN, LSTM, and GRU classifier
│   ├── preprocessing.py        # Normalization, tokenization, vocabulary
│   └── train.py                # Splits, training, early stopping, reports
├── tests/
│   └── test_pipeline.py
└── results/                    # Generated metrics and visualization
```

The original notebook is retained rather than overwritten. Its saved 85.7%
accuracy is **not a valid recurrent-model benchmark**: it fits TF-IDF before
splitting, converts each review to one timestep, and reports accuracy only.
Use the modular pipeline below for reproducible results.

## Preprocessing and leakage prevention

1. Skip rows with missing review text or sentiment and remove duplicate review
   text before splitting; reject unknown labels and conflicting duplicate
   labels.
2. Decode HTML entities, remove HTML tags and URLs, lowercase, and tokenize
   words while preserving contractions (including negation such as `didn't`).
   Stopwords and punctuation are not indiscriminately deleted.
3. Split reviews with stratification into 80% training, 10% validation, and 10%
   test data using seed 42 by default.
4. Build the word vocabulary **from training reviews only**. Validation and
   test-only words map to `<unk>`. Index 0 is reserved for `<pad>`.
5. Convert reviews to token IDs, truncate to 200 tokens by default, then pad
   each mini-batch to its longest sequence. Original review text is not
   overwritten.

## Model

For tokens \(w_1,\ldots,w_T\), an embedding matrix maps each token to a dense
vector \(x_t = E[w_t]\). The recurrent layer processes the sequence one token
at a time. A Vanilla RNN computes

\[
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h),
\]

where \(h_t\) is the hidden state: it carries information from earlier tokens
through the recurrent connection \(W_{hh}\). The final hidden state is passed
through dropout and a linear layer to produce one sentiment logit.

An LSTM maintains a cell state and uses input, forget, and output gates to
control what information is retained or exposed. A GRU uses update and reset
gates to control the hidden-state update, with fewer gates than an LSTM. All
three use the same embedding size, hidden size, splits, loss, optimizer, and
stopping rule in the comparison. The implementations pack sequences using
their true lengths so padding does not update the recurrent state.

## Training

- Binary cross-entropy with logits (`BCEWithLogitsLoss`) and Adam.
- Mini-batch training (128 examples by default), gradient clipping, and
  per-epoch training/validation loss.
- Keep the checkpoint with the lowest validation loss and stop after two
  epochs without sufficient improvement (configurable).
- Python, NumPy, and PyTorch seeds are set to 42 by default.
- Automatically use Apple MPS when available, otherwise CUDA or CPU; pass
  `--device cpu` to force CPU execution.
- Compare accuracy, precision, recall, F1, confusion matrices, train duration,
  inference duration, and parameter counts on the same held-out test data.

## Evaluation results

Measured on the same stratified 4,959-review test split (seed 42; 39,665 train
and 4,958 validation examples), with a 20,000-token vocabulary and 200-token
maximum review length. The test split is a held-out evaluation dataset: it is
not used for training, gradient updates, vocabulary construction, or model
selection. All results below come from the saved run on Apple MPS; runtime
values are hardware-specific.

| Model | Accuracy | Precision | Recall | F1 | Best epoch | Train time | Test inference | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla RNN | 79.05% | 76.56% | 83.97% | 80.09% | 6 | 155.6 s | 0.66 s | 1,288,513 |
| LSTM | 84.33% | 81.45% | 89.07% | 85.09% | 4 | 195.7 s | 0.96 s | 1,313,473 |
| GRU | **87.17%** | **87.28%** | 87.14% | **87.2135%** | 6 | 211.5 s | 0.88 s | 1,305,153 |

The saved GRU F1 is `0.8721351025331725` (`87.2135102533%`); the table rounds
that measured value to four decimal places in percent.

Confusion matrices use `[[true negative, false positive], [false negative,
true positive]]`:

| Model | Confusion matrix |
|---|---|
| Vanilla RNN | `[[1830, 640], [399, 2090]]` |
| LSTM | `[[1965, 505], [272, 2217]]` |
| GRU | `[[2154, 316], [320, 2169]]` |

### Learning and generalization

- The Vanilla RNN's training and validation losses both fell through epoch 6
  (0.4425 and 0.4935). There is no late validation-loss upturn, but its higher
  loss and lower test F1 indicate it has not matched the gated models at this
  training budget.
- The LSTM's validation loss reached its minimum at epoch 4 (0.3757) while
  training loss continued to fall. Validation loss then rose to 0.3844 by
  epoch 6, a modest overfitting signal; the best-validation checkpoint from
  epoch 4 was evaluated.
- The GRU had the best test F1 and accuracy. Its validation loss continued
  falling through epoch 6 (to 0.3193), so this run did not observe a
  validation-loss turn upward; additional epochs could change the result.
- Training time increased from Vanilla RNN to LSTM to GRU in this run. Model
  sizes are similar (about 1.29–1.31 million parameters); the GRU's higher
  score came with about 36% more training time than the Vanilla RNN on this
  machine. These single-run timings are not universal hardware benchmarks.

The figure plots the measured per-epoch losses and test confusion matrices:

![Training and validation losses with test confusion matrices](results/training_and_confusion.png)

Full precision metrics, split metadata, training histories, timing, checkpoint
names, and sample predictions are recorded in
[`results/metrics.json`](results/metrics.json).

## Setup and run

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download `IMDB Dataset.csv` from the linked Kaggle dataset into the repository
root, then run all three architectures:

```bash
python -m src.train
```

To use a different local CSV or experiment settings:

```bash
python -m src.train \
  --data-path /path/to/IMDB\ Dataset.csv \
  --epochs 6 \
  --patience 2 \
  --seed 42
```

The run writes `results/metrics.json`, the loss/confusion-matrix figure, and
one best-validation checkpoint per architecture. Checkpoints are ignored by
Git; metrics and the visualization are retained as reproducible project
artifacts.

Run the focused tests with:

```bash
python -m unittest discover -s tests -v
```

## Sample predictions

For the GRU checkpoint, the measured example predictions were:

| Review | Prediction | Positive probability |
|---|---|---:|
| “A thoughtful, beautifully acted film with a satisfying story.” | Positive | 0.810 |
| “A dull and poorly written movie that I would not recommend.” | Negative | 0.077 |

Each model's predictions for these examples are available in the
`sample_predictions` section of [`results/metrics.json`](results/metrics.json).
They demonstrate inference, not a substitute for held-out evaluation.

## Limitations and future work

- Results depend on this dataset's source, deduplication policy, random seed,
  vocabulary cap, and maximum sequence length.
- A single train/validation/test split does not quantify variability across
  seeds; repeat-seed experiments would provide stronger comparisons.
- The models use randomly initialized embeddings and a modest hidden size;
  pretrained embeddings, bidirectional recurrent layers, and hyperparameter
  search are useful next experiments.
- Compare against TF-IDF/logistic regression and a pretrained transformer to
  establish stronger non-recurrent and modern baselines.
- The retained notebook documents the original exploration; the modular
  source pipeline is the maintained implementation.
