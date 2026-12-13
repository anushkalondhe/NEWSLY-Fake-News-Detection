
# 📰 NEWSLY — Fake News Detection Using Machine Learning

### Know the news. Question the truth.

NEWSLY is a web-based news classification application that uses Machine Learning and Natural Language Processing (NLP) to classify news articles as potentially fake or real based on learned textual patterns.

## 🌐 Live Demo

[Launch NEWSLY](https://newsly-fake-news-detection.streamlit.app/)

## ✨ Key Features

- Interactive and user-friendly web interface
- Real-time news text classification
- Natural Language Processing and text preprocessing
- TF-IDF feature extraction
- Support Vector Machine (SVM) classification
- Model decision score and recognized feature count
- Built-in sample articles
- Publicly accessible cloud deployment

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Classification | Linear SVM |
| Data Processing | Pandas, NumPy |
| Development | Jupyter Notebook |
| Web Framework | Streamlit |
| Cloud Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## ⚙️ System Workflow

1. User enters a news article.
2. Text preprocessing removes unnecessary characters.
3. TF-IDF converts text into numerical features.
4. The trained SVM model processes the features.
5. The predicted classification and model diagnostics are displayed.

## 📊 Model Performance

The following results were obtained on the original held-out test dataset:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 98.73% |
| K-Nearest Neighbors | 72.38% |
| Support Vector Machine | 99.41% |
| Random Forest | 99.73% |

### Deployed SVM Model

- Accuracy: 99.41%
- Precision: 99.35%
- Recall: 99.42%
- F1-score: 99.38%

### Dataset and Training

- Total records: 44,898
- Training split: 80%
- Testing split: 20%
- TF-IDF features: 5,000

## 📁 Project Structure

    NEWSLY-Fake-News-Detection/
    ├── app.py
    ├── Fake_News_Detection.ipynb
    ├── svm_model.pkl
    ├── tfidf_vectorizer.pkl
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## 🚀 Run Locally

Clone the repository:

    git clone https://github.com/anushkalondhe/NEWSLY-Fake-News-Detection.git

Navigate to the project directory:

    cd NEWSLY-Fake-News-Detection

Install dependencies:

    pip install -r requirements.txt

Launch the application:

    streamlit run app.py

## ☁️ Deployment

The application was initially deployed and tested on AWS EC2 using Ubuntu.

The current public deployment is hosted on Streamlit Community Cloud, enabling browser-based access without local installation or manual server management.

## ⚠️ Limitations

NEWSLY classifies news using learned textual patterns. It does not independently verify factual claims.

Performance on unseen news sources and different geographical contexts may vary. The reported evaluation metrics are based on the original dataset, not an independent external dataset.

## 👩‍💻 Developer

**Anushka Londhe**

Computer Science and Engineering Student

[GitHub Profile](https://github.com/anushkalondhe)

## ©️ Copyright

Copyright © 2026 Anushka Londhe. All rights reserved.

Original project code and documentation may not be reproduced, redistributed or reused without permission, except as permitted by applicable law and GitHub's Terms of Service. Third-party libraries and datasets remain subject to their respective licenses.
