# Fake vs True News Detection

A machine learning model that classifies news articles as **real** or **fake** using TF-IDF features and Logistic Regression. It reaches **98.5% accuracy** on a held-out test set of 8,980 articles.

## Contents

| File | Description |
| --- | --- |
| [`FakeTrueNewsDetection (1).ipynb`](FakeTrueNewsDetection%20(1).ipynb) | Jupyter notebook: loading data, cleaning, training, evaluation and a prediction demo |
| [`Fake.csv`](Fake.csv) | 23,481 fake news articles (≈60 MB) |
| [`True.csv`](True.csv) | 21,417 real news articles (≈51 MB) |

## Dataset

The two CSV files are the widely used **Fake and Real News** dataset (originally the ISOT Fake News Dataset). Both files have the same columns:

| Column | Description |
| --- | --- |
| `title` | Headline of the article |
| `text` | Body of the article |
| `subject` | Topic category |
| `date` | Publication date |

|  | Fake.csv | True.csv |
| --- | --- | --- |
| Articles | 23,481 | 21,417 |
| Dates | Mar 2015 – Feb 2018 | Jan 2016 – Dec 2017 |
| Subjects | News, politics, left-news, Government News, US_News, Middle-east | politicsNews, worldnews |
| Source | Sites flagged as unreliable | Reuters |

In total there are **44,898 articles**, fairly balanced: 52% fake, 48% real.

## How it works

1. **Label:** fake articles get label `0`, real articles get label `1`. Both sets are combined and shuffled (`random_state=42`).
2. **Combine:** the `title` and `text` are joined into one `content` field.
3. **Clean:** text is lower-cased, everything except letters is removed, and repeated spaces are collapsed.
4. **Vectorize:** `TfidfVectorizer(stop_words="english", max_df=0.7)` turns each article into TF-IDF word weights, ignoring common English words and any word that appears in more than 70% of articles.
5. **Split:** 80% training / 20% test, stratified so both sets keep the same fake/real ratio.
6. **Train:** a `LogisticRegression` classifier.
7. **Predict:** the last cells let you type any news text and get `REAL NEWS` or `FAKE NEWS`.

## Results

Accuracy on the 8,980-article test set: **0.9853**

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| 0 – Fake | 0.99 | 0.98 | 0.99 | 4,696 |
| 1 – Real | 0.98 | 0.99 | 0.98 | 4,284 |
| **Weighted avg** | **0.99** | **0.99** | **0.99** | **8,980** |

## Run it yourself

1. Clone the repository (the CSV files come with it):
   ```bash
   git clone https://github.com/ImandiSuvarna/Fake_True_News_Detection.git
   cd Fake_True_News_Detection
   ```
2. Install the libraries:
   ```bash
   pip install pandas numpy scikit-learn jupyter
   ```
3. Open the notebook and run all cells:
   ```bash
   jupyter notebook "FakeTrueNewsDetection (1).ipynb"
   ```
   Start Jupyter from inside the repository folder so the notebook can find `Fake.csv` and `True.csv`.

**Google Colab:** upload `Fake.csv` and `True.csv` to the Colab session (Files panel) before running the cells.

Tested with Python 3.14, pandas 3.0, scikit-learn 1.9 and NumPy 2.4.

## Limitations

The accuracy looks excellent, but it should be read with care:

- **The model can learn the source instead of the truth.** 99.2% of the real articles contain the tag `(Reuters)`, while only 9 fake articles do. Reuters' writing style and boilerplate make real articles easy to spot in *this* dataset, which inflates the score.
- **Narrow topic and time range.** The articles are mostly 2015–2018 US politics and world news. News on other topics is often misclassified: in the notebook's demo, a true sentence about NASA's Perseverance rover on Mars is predicted as **FAKE**.
- **Words only.** The model looks at word frequencies, not meaning, facts or context, so it cannot verify whether a claim is actually true.

## Ideas for improvement

- Remove source markers such as `(Reuters)` and agency datelines before training, then measure accuracy again.
- Compare other models: Naive Bayes, Linear SVM, Random Forest, or a transformer such as BERT.
- Test on news from a different source or year to check how well it generalises.
- Save the trained model and vectorizer (for example with `joblib`) and serve predictions from a small web app.

## Tech stack

Python · pandas · NumPy · scikit-learn · Jupyter Notebook
