
# Sprints AI-Powered Learner Success & Support Agent

## 1. Project Overview

This project develops an AI-powered learner success and support agent designed to identify learners at risk of dropping out and provide automated academic support.

The system combines machine learning, deep learning, NLP, SQL, FastAPI, and n8n automation.

## 2. Main Objectives

- Predict learner dropout risk using weekly quiz performance.
- Identify high-risk learners at an early stage.
- Predict final project performance using an LSTM model.
- Extract curriculum modules and dates using spaCy NER.
- Compare Word2Vec and FastText embeddings.
- Analyze learner sentiment and detect concerning messages.
- Retrieve relevant curriculum information to answer learner questions.
- Escalate concerning questions to human support.
- Generate scheduled early-warning email alerts.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.11 |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib |
| Database | SQLite |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | spaCy, Gensim, TextBlob |
| Embeddings | Word2Vec, FastText |
| API | FastAPI |
| Automation | n8n |
| Version Control | Git |

## 4. Project Architecture

```mermaid
flowchart TD
    A[Learner Dataset] --> B[Data Cleaning]
    B --> C[SQLite Database]
    B --> D[EDA and Visualization]
    B --> E[Machine Learning]
    E --> F[Early Warning Classifier]
    E --> G[LSTM Predictor]
    B --> H[NLP Pipeline]
    H --> I[spaCy NER]
    H --> J[Word2Vec and FastText]
    F --> K[FastAPI]
    I --> K
    J --> K
    K --> L[n8n Automation]
    L --> M[Automated Email Alerts]
    L --> N[Human Support or Auto Reply]
```

## 5. Dataset and Data Preparation

The originally provided CSV contains 25 learner records, including 8 recorded dropout cases.

Two malformed rows were corrected programmatically, preserving the original raw file.

Due to the difference between the supplied dataset and the 2,000 learners mentioned in the kickoff materials, a reproducible synthetic dataset of 2,000 records was generated.

The synthetic dataset is used for model development and testing. The original 25 records are retained for additional evaluation.

**Important:** Results on synthetic data reflect the assumptions used to generate that data and should not be interpreted as validated real-world performance.

## 6. Database Design

The SQLite database contains four tables:

- learners
- modules
- grades
- support_tickets

The grades table uses one record per learner per week, with a composite primary key.

Missing quiz scores are represented as NULL rather than zero.

## 7. Machine Learning and Deep Learning

The project compares Logistic Regression with a PyTorch feed-forward classifier.

The early-warning model uses the first three weeks of quiz data, while a separate model uses five weeks.

Recorded synthetic test results:

| Model | Test F1 |
|---|---:|
| Logistic Regression, Weeks 1–3 | 0.726 |
| PyTorch, Weeks 1–3 | 0.759 |
| Logistic Regression, Weeks 1–5 | 0.852 |
| PyTorch, Weeks 1–5 | 0.833 |

The five-week classifier reached the 0.82 F1 target.

An LSTM model was also developed to predict final project failure.

Its recorded test F1 was 0.796, compared with 0.828 for a simple average-score baseline.

Therefore, the LSTM did not outperform the baseline in this experiment.

## 8. Latent Space Analysis

The classifier's encoder outputs were analyzed using PCA and K-means clustering.

Three behavioral groups were identified:

- Consistent high performers.
- Moderate performers with a slight decline.
- At-risk learners with declining scores.

The clusters form a continuum, and the analysis is not independent validation because the encoder was trained using the dropout label.

## 9. NLP Pipeline

The NLP component includes:

- spaCy NER with EntityRuler for curriculum module names.
- Date extraction using the English language model.
- Word2Vec training using Gensim.
- FastText training and comparison.

A manually labelled set of 20 sentences achieved 100% exact-match accuracy.

This result applies only to the manually constructed test set and does not establish generalization to unseen learner messages.

The small available corpus also limits the reliability of embedding similarity scores.

## 10. AI Support Agent

FastAPI provides two main endpoints:

- POST /query: analyzes a learner's message and determines whether it should be escalated or answered automatically.
- GET /at-risk: returns learners identified as high risk by the early-warning model.

The query pipeline uses sentiment analysis, risk keywords, curriculum retrieval, and entity extraction.

## 11. n8n Automation

The n8n workflows support:

- Receiving learner questions through a webhook.
- Calling the Python API.
- Routing concerning questions to human support.
- Returning automated curriculum responses.
- Performing scheduled early-warning checks.
- Sending email notifications when high-risk learners are detected.

The local installation requires both n8n and the FastAPI service to remain available during operation.

## 12. Installation and Setup

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## 13. Running the Project

Clean the supplied data:

```powershell
python scripts/load_data.py
```

Build the database:

```powershell
python scripts/build_db.py
```

Generate the synthetic dataset when the full client dataset is unavailable:

```powershell
python scripts/generate_data.py
```

Train the risk classifier:

```powershell
python scripts/train_pytorch.py
```

Train the LSTM:

```powershell
python scripts/train_lstm.py
```

Run the NLP pipeline:

```powershell
python scripts/nlp_pipeline.py
```

Evaluate the NLP components:

```powershell
python scripts/evaluate_nlp.py
```

Start the FastAPI service:

```powershell
python -m uvicorn agent_api:app --app-dir scripts --port 8000
```

Start n8n in a separate terminal:

```powershell
n8n.cmd start
```

API documentation:

http://127.0.0.1:8000/docs

## 14. Project Limitations

- The supplied real dataset is small.
- Synthetic data cannot replace a full real learner dataset.
- Later-week missing values may reveal dropout after it has already occurred.
- The LSTM did not outperform the average-score baseline.
- The NLP corpus is limited and requires expansion.
- The manually labelled NER test set is small.
- The local automation requires the services and computer to remain running.

## 15. Future Improvements

- Train and validate on the complete real learner dataset.
- Add more engagement and attendance features.
- Expand the curriculum knowledge base.
- Evaluate NLP on unseen learner messages.
- Improve semantic retrieval with a larger corpus.
- Add persistent alert history to avoid duplicate notifications.
- Deploy the services in a continuously available environment.

## 16. Reproducibility

Random seeds are set in the data-generation and model-training scripts where applicable.

Model checkpoints and generated data should be retained with their corresponding experiment configurations.

---

**Project:** Sprints AI-Powered Learner Success & Support Agent

**Development Environment:** Python 3.11 and Visual Studio Code

Dr Ghada Ali
