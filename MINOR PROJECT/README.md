
# Fake News Detection Using NLP and Machine Learning  
(Academic Project README)

## 1. Introduction
The rapid spread of misinformation has become one of the most critical challenges in today’s information-driven world. Fake news affects public opinion, political decisions, and societal trust. Hence, developing reliable machine learning models that can accurately classify news statements as *true* or *false* is essential.

This project applies **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques on the **LIAR dataset** to build a robust fake-news classification system. The models evaluate linguistic patterns, contextual cues, speaker information, and metadata to classify claims into **true** or **false** categories.

## 2. Dataset Description (LIAR Dataset — Kaggle)

### Dataset Source
https://www.kaggle.com/datasets/mrisdal/fake-news  

### Dataset Overview
The LIAR dataset includes short political statements labeled for truthfulness. It contains **12,836** human-labeled statements extracted from:

- POLITIFACT  
- Public interviews  
- Debates  
- Speeches  
- Social media posts  

### Key Columns Used in This Project
| Column Name | Description |
|------------|-------------|
| id | Unique identifier |
| label | Truthfulness category |
| statement | Main news claim |
| subject | Topic category |
| speaker | Person making the statement |
| party | Political affiliation |
| context | Background information |
| ...counts | Historical truthfulness counts |

### Label Conversion
The original 6 labels are mapped into binary:

**True (1):** true, mostly-true, half-true  
**False (0):** false, barely-true, pants-fire

---

## 3. Project Workflow / Pipeline

### Step 1: Data Loading & Cleaning
- Load TSV files  
- Rename columns  
- Handle missing values  
- Normalize fields  

### Step 2: Exploratory Data Analysis (EDA)
- Correlation heatmap  
- Scatter plots  
- Class distribution  
- Speaker/Party frequency  

### Step 3: Text Preprocessing
- Lowercasing  
- Removing punctuation/URLs  
- Tokenisation  
- Lemmatization  
- Stopword removal  
- Creating the **final text = statement + subject + context**  

### Step 4: Feature Engineering
We created 4 feature sets:

| Dataset | Features |
|--------|----------|
| dataF1 | TF-IDF only |
| dataF2 | BoW only |
| dataF3 | TF-IDF + speaker + party |
| dataF4 | BoW + speaker + party |

### Step 5: Dimensionality Reduction
- PCA (2D)
- t-SNE (2D)

### Step 6: Machine Learning Models
- Logistic Regression  
- Naive Bayes  
- SVM  
- Decision Tree  

Each model includes GridSearchCV tuning and Learning Curves.

### Step 7: Train/Validation/Test Split
- 80% Training  
- 10% Validation  
- 10% Testing  

---

## 8. Results Summary

| Model | Vectorization | Accuracy (Approx.) |
|--------|--------------|--------------------|
| Logistic Regression | TF-IDF | ~0.56 |
| SVM | TF-IDF | ~0.58–0.60 |
| Naive Bayes | BoW | ~0.55 |
| Decision Tree | TF-IDF | ~0.50 |

---

## 9. Technologies Used
- Python  
- Pandas, NumPy  
- Scikit‑learn  
- NLTK  
- Matplotlib, Seaborn  
- WordCloud  
- t‑SNE, PCA  
- Kaggle LIAR Dataset  

---

## 10. How to Run

### Install Dependencies
```
pip install numpy pandas matplotlib seaborn scikit-learn nltk wordcloud
```

### Download NLTK Data
```
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
```

### Run the Script
```
python fake_news_detection.py
```

---

## 11. Conclusion
This project demonstrates a full NLP + ML pipeline for Fake News Detection.  
SVM performs best, TF‑IDF works better than BoW, and metadata (speaker, party) improves accuracy slightly.  
Advanced deep models like **BERT** would further enhance performance.

---

## 12. Future Work
- Use transformer models (BERT, RoBERTa)  
- Add bigrams/trigrams  
- Perform NER & POS tagging  
- Improve metadata analysis  

---

## 13. References
- Kaggle LIAR Dataset: https://www.kaggle.com/datasets/mrisdal/fake-news  
- William Y. Wang. "Liar, Liar Pants on Fire" (ACL 2017)  
- Scikit‑learn Documentation  
- NLTK Documentation  
