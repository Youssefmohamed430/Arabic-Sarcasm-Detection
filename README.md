# Arabic Sarcasm Detection Using Deep Learning

## Overview

Arabic Sarcasm Detection is a Deep Learning project that aims to identify sarcastic and non-sarcastic Arabic text using Natural Language Processing (NLP) techniques.

The project implements a fine-tuned **MARBERT Transformer model** for binary text classification. It also includes a traditional Machine Learning baseline using TF-IDF and Logistic Regression to compare the performance of transformer-based models against simpler approaches.

The implementation is inspired by the research paper:

**AlexU-AL at SemEval-2022 Task 6: Detecting Sarcasm in Arabic Text Using Deep Learning Techniques.**

Our implementation applies the MARBERT architecture to the ArSarCasT dataset and evaluates its ability to recognize sarcasm in Arabic tweets.

---

## Project Objectives

- Detect sarcasm in Arabic social media text.
- Implement and fine-tune a pretrained MARBERT model.
- Build a traditional Machine Learning baseline for comparison.
- Evaluate model performance using standard classification metrics.
- Explore pairwise sarcasm detection by comparing two Arabic sentences.
- Analyze model predictions and identify successful and failed classifications.

---

## Models and Technologies

### 1. MARBERT (Main Model)

We use the pretrained `UBC-NLP/MARBERT` model, which is specifically designed for Arabic language understanding.

The model is fine-tuned using `BertForSequenceClassification`, with an additional classification layer to predict two classes:

- `0`: Non-Sarcastic
- `1`: Sarcastic

**Architecture:**

```text
Arabic Text
    |
MARBERT Tokenizer
    |
Input IDs + Attention Mask
    |
Pretrained MARBERT
    |
Classification Layer
    |
Softmax
    |
Sarcastic / Non-Sarcastic
```

### 2. Machine Learning Baseline

A traditional classification pipeline is implemented using:

- TF-IDF Vectorization
- Unigrams and Bigrams
- Logistic Regression
- Balanced Class Weights

This baseline provides a reference point for evaluating the performance of the fine-tuned transformer model.

---

## Dataset

The project uses the **ArSarCasT dataset** for Arabic sarcasm detection.

The dataset contains Arabic tweets labeled as:

- Sarcastic
- Non-Sarcastic

### Data Preprocessing

The preprocessing pipeline includes:

1. Removing missing text values and invalid labels.
2. Removing empty text entries.
3. Removing duplicate tweets.
4. Preventing overlap between training and test text samples.
5. Splitting the training data into training and validation sets.
6. Tokenizing Arabic tweets using the MARBERT tokenizer.

### Dataset Split

| Dataset | Samples |
|---|---:|
| Training | 17,927 |
| Validation | 1,992 |
| Testing | 4,998 |
| **Total** | **24,917** |

The provided test set remains separate from model training.

### Tokenization

MARBERT tokenization uses:

- Maximum sequence length: 64
- Padding: `max_length`
- Truncation: Enabled
- Attention Mask: Enabled

---

## Model Training

The MARBERT model is fine-tuned using the following hyperparameters:

| Parameter | Value |
|---|---|
| Pretrained Model | UBC-NLP/MARBERT |
| Optimizer | AdamW |
| Learning Rate | 2e-6 |
| Batch Size | 32 |
| Epochs | 4 |
| Loss Function | CrossEntropyLoss |
| Maximum Sequence Length | 64 |
| Number of Classes | 2 |

The model is evaluated after each epoch using the F1-score of the sarcastic class.

The best checkpoint is selected based on validation F1-score.

### Training Results

| Epoch | Training Loss | Validation Loss | Sarcastic F1 |
|---|---:|---:|---:|
| 1 | 0.4239 | 0.3333 | 0.7152 |
| 2 | 0.3160 | 0.3183 | 0.7489 |
| 3 | 0.2666 | 0.3271 | **0.7669** |
| 4 | 0.2184 | 0.3403 | 0.7531 |

**Best Validation F1-Score: 76.69%**

---

## Baseline Evaluation

The TF-IDF + Logistic Regression baseline achieved the following results:

### Validation Results

| Metric | Score |
|---|---:|
| Accuracy | 78.11% |
| Precision | 59.57% |
| Recall | 72.76% |
| F1-Score | 65.51% |

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | 76.95% |
| Precision | 56.60% |
| Recall | 73.45% |
| F1-Score | 63.93% |

The F1-score represents performance on the sarcastic class.

---

## Pairwise Sarcasm Detection

In addition to binary classification, the project explores a pairwise approach inspired by SemEval-2022 Task C.

The system receives two Arabic sentences and determines which one is more likely to be sarcastic.

### Workflow

1. Receive two Arabic sentences.
2. Calculate the sarcasm probability of each sentence using the fine-tuned MARBERT model.
3. Compare the two probabilities.
4. Select the sentence with the higher sarcasm probability.

### Internal Evaluation

| Metric | Result |
|---|---:|
| Total Pairs | 1,390 |
| Pairwise Accuracy | **92.23%** |

This is an internal pairwise evaluation using the ArSarCasT test samples, not the official SemEval Task C evaluation.

---

## Results and Comparison with the Paper

The paper and this project use different datasets and evaluation setups. The paper uses the SemEval-2022 iSarcasmEval Arabic dataset, while this project trains and evaluates on ArSarCasT. The numbers below provide context, but they should not be read as a like-for-like benchmark.

### Task A: Binary Sarcasm Detection

| System and evaluation split | Sarcastic-class F1 | Evaluation context |
|---|---:|---|
| AlexU-AL paper, internal test | 0.9000 | Reported in the paper's Table 3 on its own test split |
| AlexU-AL paper, official test | 0.5076 | Official SemEval-2022 Task A result |
| This project, MARBERT validation | **0.7669** | Best validation result at epoch 3 on ArSarCasT |
| This project, TF-IDF + Logistic Regression test | 0.6393 | Held-out ArSarCasT test set |

The MARBERT score here is a validation score, while the paper reports test scores on a different dataset. It is therefore not evidence that either system is better. A direct comparison would require evaluating our MARBERT checkpoint on a compatible iSarcasmEval split using the same protocol.

### Task C: Pairwise Sarcasm Detection

| System and evaluation split | Accuracy | Evaluation context |
|---|---:|---|
| AlexU-AL paper | 0.7450 | Official SemEval-2022 Task C test set |
| This project | **0.9223** | Internal evaluation on 1,390 pairs sampled from the ArSarCasT test set |

The pair construction differs: SemEval Task C pairs a sarcastic tweet with its non-sarcastic rephrase, while this project's pairs combine independently sampled sarcastic and non-sarcastic ArSarCasT examples. The 0.9223 result is an internal experiment and is not directly comparable to the paper's official score.

### Training Trend

The best validation F1 was reached at epoch 3 (0.7669). Training loss continued to decrease through epoch 4, while validation loss rose after epoch 2. This suggests the final epoch did not improve validation performance, so the best checkpoint should be selected using validation F1.

The paper reference is [AlexU-AL at SemEval-2022 Task 6](Docs/2022.semeval-1.125.pdf), especially Tables 3 and 4.

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- MARBERT
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook

---

## Project Structure

```text
Arabic-Sarcasm-Detection/
│
├── Arabic_Sarcasm_Model.ipynb
│
├── ArSarCasT-main/
│   └── Data/
│       ├── ArSarCasT_Training.csv
│       └── ArSarCasT_Test.csv
│
├── prepared_data/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── train_tokens.npz
│   ├── validation_tokens.npz
│   └── test_tokens.npz
│
├── task03/
│   ├── config_model.json
│   └── model_marbert.py
│
├── marbert_checkpoint/
│
├── training_history.csv
├── training_settings.json
├── task_c_predictions.csv
└── task_c_metrics.json
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Arabic-Sarcasm-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch transformers pandas numpy scikit-learn matplotlib tqdm jupyter
```

### 4. Download the Dataset

Download the ArSarCasT dataset and place the original CSV files inside:

```text
ArSarCasT-main/Data/
```

Required files:

- `ArSarCasT_Training.csv`
- `ArSarCasT_Test.csv`

### 5. Run the Notebook

```bash
jupyter notebook Arabic_Sarcasm_Model.ipynb
```

Run the notebook cells sequentially to:

1. Load and preprocess the dataset.
2. Generate MARBERT tokenized inputs.
3. Train and evaluate the baseline model.
4. Initialize the MARBERT architecture.
5. Fine-tune MARBERT.
6. Evaluate pairwise sarcasm detection.
7. Save model checkpoints and evaluation results.

**Note:** An internet connection is required initially to download the pretrained MARBERT model from Hugging Face. A GPU is recommended for faster fine-tuning.

---

## Research Reference

**Paper Title:**

AlexU-AL at SemEval-2022 Task 6: Detecting Sarcasm in Arabic Text Using Deep Learning Techniques.

**Authors:**

Aya Lotfy, Marwan Torki, and Nagwa El-Makky.

**Conference:**

Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022).

**Model:** MARBERT.

---

---

## License

This project is developed for educational and research purposes as part of a Deep Learning course project.
