# Resume Screening with NLP: Ranking & BERT Classification

An end-to-end NLP pipeline for resume screening:

1. **Cleans** a dataset of resumes and a personal CV
2. **Ranks** the resumes most similar to the CV, using four vectorisation methods
3. **Classifies** resumes into 25 job categories with a fine-tuned **BERT** model
4. **Speeds up inference** by exporting the model to **ONNX** and running it with ONNX Runtime

Project for **EGT216 Natural Language Processing**, Diploma in AI & Data Engineering (Nanyang Polytechnic), by **Ryan Yong**.

## Results at a glance

| Part | Result |
|---|---|
| Pre-processing | 962 resumes → **223 unique** after duplicate removal |
| Resume ranking | Compared TF-IDF, TTM, Word2Vec and FastText. **Word2Vec** was judged best for capturing meaning |
| BERT classification | **97.32%** final test accuracy after 3 epochs* |
| ONNX optimisation | **14.57 ms** per prediction with ONNX Runtime* |

\* See [Notes on the results](#notes-on-the-results).

---

## Pipeline

```mermaid
flowchart LR
    A[Resume CSV<br/>+ CV PDF] --> B[Clean text<br/>lowercase, tokenise,<br/>stopwords, lemmatise]
    B --> C[Remove duplicates]
    C --> D[Vectorise<br/>TF-IDF · TTM ·<br/>Word2Vec · FastText]
    D --> E[Cosine similarity<br/>top-10 resumes]
    C --> F[Fine-tune BERT<br/>25 categories]
    F --> G[Export to ONNX<br/>+ ONNX Runtime]
```

## 1. Pre-processing

Each resume, and the CV extracted from PDF with PyPDF2, goes through the same steps:

1. Convert to lowercase
2. Remove non-alphabetic characters
3. Tokenise (NLTK)
4. Remove stopwords and lemmatise (WordNet)
5. Rejoin into a cleaned string

Duplicate resumes are then removed, cutting the dataset from **962 to 223** rows, so repeated entries don't bias training or evaluation. The cleaned data is saved to `cleaned_resumes.csv`.

## 2. Resume ranking

The CV is added to the resume collection, everything is vectorised, and **cosine similarity** finds the 10 resumes closest to the CV.

| Method | Top-10 similarity range | What it showed |
|---|---|---|
| **TF-IDF** | 0.093 – 0.122 | Picks out distinctive keywords but only matches exact words, so scores are low and close together |
| **TTM** (term-term matrix) | 0.989 – 0.996 | Captures word co-occurrence, but scores are inflated by common word pairs and hard to tell apart |
| **Word2Vec** | ≈ 0.9998 – 0.9999 | Dense embeddings capture meaning; averaging over a whole resume pushes scores towards 1.0 |
| **FastText** | 0.9996 – 1.0000 | Like Word2Vec, plus sub-word information for rare words and misspellings; same averaging effect |

**Conclusion:** TF-IDF and TTM give more varied scores but lack meaning. **Word2Vec** is the best fit for capturing semantic relationships in resume data. Its near-perfect scores come from averaging embeddings, not from duplicate content.

The notebook also supports one-hot encoding, bag of words, PMI/PPMI and a GloVe-style option.

## 3. BERT fine-tuning

| Setting | Value |
|---|---|
| Model | `bert-base-uncased`, all layers fine-tuned |
| Classes | 25 job categories |
| Split | 80/20: 178 training, 45 test |
| Max sequence length | 512 tokens |
| Optimizer | AdamW, learning rate 2e-5, linear scheduler |
| Dropout | 0.3 (hidden and attention) |
| Batch size | 8 |
| Epochs | 3 |

| Epoch | Loss | Training accuracy |
|---|---|---|
| 1 | 0.1203 | 94.98% |
| 2 | 0.1108 | 96.23% |
| 3 | 0.1013 | 97.48% |

**Final test accuracy: 97.32%***

## 4. Inference optimisation with ONNX

- The fine-tuned model is exported to **ONNX** (opset 11) with a dynamic batch size
- It runs in **ONNX Runtime** with full graph optimisation and 4 threads
- It uses **AMD ROCm** if available and falls back to CPU otherwise

Measured inference time: **14.57 ms per sample***

---

## Notes on the results

- **Accuracy:** the test set has 45 resumes, so possible accuracies go in steps of about 2.2% (44/45 = 97.78%, 43/45 = 95.56%). The 97.32% recorded in the notebook may come from a different run or split.
- **Speed-up:** the notebook reports "70.9% faster" by comparing the measured ONNX time (14.57 ms) with a **50 ms baseline set in the code**, not a measured PyTorch time. Timing the original PyTorch model on the same input would give a true comparison.
- **Small dataset:** after removing duplicates there are only 223 resumes across 25 categories, so results can vary noticeably between runs.

## Dataset

[`data/resume_dataset.csv`](data/resume_dataset.csv): 962 resumes in 25 job categories, with two columns: `Category` and `Resume`. Categories include Data Science, Python Developer, Java Developer, HR, Network Security Engineer, Web Designing, Testing, Sales and more.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook resume_screening.ipynb
```

- The ranking step needs a CV in PDF form. Set `pdf_path` in the notebook to your own CV (the original CV isn't included, for privacy).
- BERT fine-tuning is much faster on a GPU.

## Future improvements

- Hyperparameter tuning
- A larger dataset
- Transformer-based similarity for ranking, instead of averaged word embeddings

## Tech stack

Python · NLTK · scikit-learn · Gensim (Word2Vec, FastText) · PyTorch · Hugging Face Transformers (BERT) · ONNX / ONNX Runtime · PyPDF2 · Pandas
