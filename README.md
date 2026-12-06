# Sentiment Analysis of Emoji-Fused Airline Tweets: Paper Implementation with MLflow

**Course:** MAI608 / AIC530 Advanced Programming for Artificial Intelligence, COMSATS University Islamabad
**Instructor:** Dr. Muhammad Imran
**Assignment 2:** implement a research paper, track the experiments in MLflow, and compare the results with the paper.

**Paper:** Khan, A., Majumdar, D. & Mondal, B. *Sentiment analysis of emoji fused reviews using machine learning and Bert.* Scientific Reports 15, 7538 (2025). https://doi.org/10.1038/s41598-025-92286-0 (PDF in [`paper/`](paper/))

## What the paper does
It classifies **14,640 US airline tweets** as positive, negative or neutral and studies how **emojis and emoticons** affect sentiment analysis. It compares **three variants**, each with **SVM, LR, RF, MNB** (TF-IDF / Word2Vec features) and **BERT-base**:

| Variant | Emoji / emoticon handling | Data augmentation |
|---|---|---|
| I | removed as noise | none |
| II | replaced by tag words from a built-in emoji dictionary (❤️ → `red_heart`) | SMOTE |
| III | replaced by sentiment words from a custom dictionary, EMOJIXT (❤️ → `love`) | SMOTE |

## Repository structure
```
├── paper/                       the research paper (PDF)
├── data/Tweets.csv              Twitter US Airline Sentiment (Kaggle, crowdflower)
├── notebooks/
│   ├── 01_Variant_I_Remove_Emojis.ipynb
│   ├── 02_Variant_II_Builtin_Emoji_Dictionary.ipynb
│   ├── 03_Variant_III_Custom_Emoji_Dictionary.ipynb
│   └── 04_Comparative_Analysis.ipynb     Table 2, comparison with the paper, Model Registry
├── mlflow/                      MLflow store (SQLite + artifacts); created when you run the notebooks
└── requirements.txt
```
Each variant notebook has **5 implementations** (SVM, LR, RF, MNB with TF-IDF, plus BERT-base), which gives the **15 results** of the paper's Table 2. Ablations are logged as well: Word2Vec features, and SMOTE before vs after the train/test split.

## Pipeline
`raw tweet → remove URLs / @mentions → emoji & emoticon handling (variant) → lowercase → remove digits, punctuation, symbols → NLTK tokenization → stop-word removal → lemmatization → stemming → TF-IDF → SMOTE (train only, Variants II–III) → classifier`

Every model is an `imblearn` pipeline that includes the preprocessing, so a logged or registered model takes **raw tweets** as input.

## MLflow experiment tracking
- **Experiment:** `Emoji_Sentiment_US_Airline`
- **Logged per run:**
  - *Parameters:* variant, model, features, SMOTE, hyperparameters
  - *Metrics:* accuracy, per-class precision / recall / F1, macro-F1, training time; for BERT also per-epoch train/val accuracy and loss
  - *Artifacts:* confusion matrix, classification report, trained model
  - *Tags:* variant, model, features, emoji handling, ablation
- **Model Registry:** notebook 04 registers the best model as `EmojiSentimentAirline` with the alias `@champion`, then loads it back and predicts new tweets.

## How to run
**Google Colab (needed for BERT):**
1. Open each notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Run notebooks 01 → 02 → 03 → 04 in order. They share one MLflow store on your Google Drive (`MyDrive/emoji_sentiment_mlflow`).

**Local (ML models; BERT is skipped without a GPU):**
```bash
pip install -r requirements.txt
jupyter notebook          # run notebooks 01 → 04
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
# open http://127.0.0.1:5000
```
To view runs made in Colab locally, download the `emoji_sentiment_mlflow` folder from Drive into `mlflow/`, then run the same `mlflow ui` command.

## Results
See notebook `04_Comparative_Analysis.ipynb` for the full Table 2, the comparison with the paper, and the discussion of the differences.

## Submission checklist
1. Create a new GitHub repository (e.g. `emoji-sentiment-mlflow`) and upload this folder. The `mlflow/` store is not uploaded; it's re-created when you run the notebooks.
2. Run notebooks 01 → 04 in Colab with a **T4 GPU**, so the BERT results are added to MLflow.
3. Open the MLflow UI and take **one screenshot** showing the experiment's runs (or the registered model) for MS Teams.
4. Submit the GitHub link.
