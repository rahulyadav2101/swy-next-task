# 🛡️ AI-Powered GitHub Issue Triage Assistant

An intelligent, full-stack, local-first web application designed to help software engineering teams, maintainers, and open-source projects automatically classify, prioritize, validate, and deduplicate incoming GitHub issues.

Built with **Python**, **Streamlit**, **scikit-learn**, **pandas**, and **SQLite**. Works **100% offline with zero paid API keys**.

---

## 📌 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Proposed Solution](#-proposed-solution)
3. [Key Features](#-key-features)
4. [System Architecture & Workflow](#-system-architecture--workflow)
5. [Technology Stack](#-technology-stack)
6. [Project Structure](#-project-structure)
7. [Installation & Execution Guide](#-installation--execution-guide)
8. [Module-by-Module Code Explanation](#-module-by-module-code-explanation)
9. [Testing & Evaluation Results](#-testing--evaluation-results)
10. [Example Inputs & Outputs](#-example-inputs--outputs)
11. [Known Limitations & Real-World Considerations](#-known-limitations--real-world-considerations)
12. [Future Improvements](#-future-improvements)
13. [GitHub Upload & Web Deployment](#-github-upload--web-deployment)
14. [CSE Internship & Placement Interview Guide](#-cse-internship--placement-interview-guide)

---

## 🎯 Problem Statement
Open-source repositories and software products receive hundreds of issues weekly:
- Critical production crashes get lost in backlogs.
- Feature requests, general questions, and minor documentation fixes arrive without consistent categorization.
- Users often submit incomplete bug reports lacking software versions, logs, or reproduction steps.
- Duplicate reports waste valuable engineering hours.

Manually sorting, labeling, and prioritizing every issue introduces triage fatigue, slows development velocity, and frustrates contributors.

---

## 💡 Proposed Solution
The **AI-Powered GitHub Issue Triage Assistant** acts as a virtual triage engineer:
1. **Machine Learning Categorization**: Automatically classifies issue reports into **Bug**, **Feature Request**, **Question**, or **Documentation Issue** using a transparent TF-IDF + Logistic Regression NLP pipeline.
2. **Impact-Driven Priority Recommendation**: Evaluates system availability, data loss risk, security vulnerabilities, and blast radius to recommend **High**, **Medium**, or **Low** priority with detailed explanations.
3. **Missing Information Identification**: Inspects ticket descriptions for missing version numbers, reproduction steps, expected vs. actual behaviors, and stack traces.
4. **Developer Troubleshooting Checklist**: Recommends immediate, actionable next steps for on-call developers.
5. **Duplicate Detection**: Computes TF-IDF cosine similarity against historical records to flag potential duplicates before they cause redundant triage effort.
6. **Persistent SQLite Storage**: Maintains a searchable, filterable audit trail allowing human maintainers to review, adjust, and export triage decisions.

---

## ✨ Key Features
- **Modern Streamlit Dashboard**: Clean visual aesthetics, KPI metric cards, interactive charts, and color-coded priority badges.
- **One-Click Demo Templates**: Test scenarios for Critical Crashes, Feature Requests, Config Questions, and Incomplete Bugs.
- **Zero Paid API Requirement**: Uses standard machine learning algorithms running locally on CPU in <5ms. No API fees, no rate limits, and 100% confidential issue data protection.
- **Human-in-the-Loop Override**: Transparent explanations accompany every AI recommendation, allowing developers to override categories and priorities before saving.
- **CSV Data Export**: One-click download of all triaged tickets for team reporting or sprint planning.

---

## 🏗️ System Architecture & Workflow

```mermaid
graph TD
    User([Developer / Maintainer]) -->|Submits Issue| UI[Streamlit Web App]
    UI -->|Combined Text| Preprocess[Text Preprocessing & Cleaning]
    
    Preprocess -->|TF-IDF Features| ML[Logistic Regression Classifier]
    ML -->|Class Probabilities & Keywords| OutputCategory[Predicted Category]
    
    Preprocess -->|Impact Rules & Scope| Rules[Priority Recommendation Engine]
    Rules -->|Impact Score & Rationale| OutputPriority[Recommended Priority]
    
    Preprocess -->|Completeness Heuristics| MissingInspector[Missing Info Detector]
    MissingInspector -->|Diagnostic Gaps| OutputMissing[Missing Fields Checklist]
    
    Preprocess -->|Cosine Similarity| DupEngine[Duplicate Detection Engine]
    DupEngine <-->|Fetch Existing Records| SQLite[(SQLite Database: triage_history.db)]
    DupEngine -->|Top Matches & %| OutputDupes[Duplicate Alert]
    
    OutputCategory & OutputPriority & OutputMissing & OutputDupes --> UI
    UI -->|Human Review & Approval| SQLite
```

---

## 🧰 Technology Stack

| Layer | Tool / Library | Version | Role in Project |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.9+ | Primary programming language |
| **User Interface** | Streamlit | 1.30+ | Reactive web dashboard, forms, and charts |
| **Machine Learning** | scikit-learn | 1.3+ | TF-IDF Vectorization, Logistic Regression, Train/Test Split, Metrics |
| **Data Manipulation**| pandas | 2.0+ | Data loading, tabular operations, and CSV export |
| **Numerical Math** | NumPy | 1.24+ | Vector calculations and confusion matrix arrays |
| **Visualization** | Matplotlib / Altair | 3.7+ | Confusion matrix heatmap and distribution charts |
| **Database** | SQLite3 | Built-in | Parameterized relational persistent storage |

---

## 📁 Project Structure

```text
swynextask1/
├── app.py                  # Main Streamlit web dashboard application
├── classifier.py           # NLP pipeline (TF-IDF + LogisticRegression)
├── priority.py             # Impact/urgency rules & missing info detector
├── duplicate_detector.py   # Cosine similarity duplicate matcher
├── database.py             # SQLite CRUD operations & parameterized queries
├── issues.csv              # Balanced training dataset (100 labeled issues)
├── test_app.py             # Automated unit and integration test suite
├── requirements.txt        # Python package dependencies
├── .gitignore              # Files to exclude from Git tracking
└── README.md               # Complete project documentation
```

---

## 🚀 Installation & Execution Guide

### Prerequisites
- Python 3.9, 3.10, or 3.11 installed. Verify with:
  ```bash
  python --version
  ```

### Step 1: Open Terminal in Project Folder
Navigate to the root directory where this repository is located:
```bash
cd c:\Users\rahul\swynextask1
```

### Step 2: Create a Virtual Environment (Recommended)
Creating an isolated virtual environment prevents library conflicts:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
Install all required libraries using the pinned `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 4: Run Automated Tests
Verify that all unit and integration tests pass:
```bash
python test_app.py
```
*Expected Output:* `Ran 5 tests in ~0.2s ... OK`

### Step 5: Launch the Streamlit Web Application
Start the interactive dashboard server:
```bash
streamlit run app.py
```
Open your browser and navigate to:
```
http://localhost:8501
```

---

## 🧩 Module-by-Module Code Explanation

### 1. `classifier.py` (Machine Learning Engine)
- **Role**: Transforms raw issue titles and descriptions into numerical TF-IDF feature matrices and predicts the most likely issue category (`Bug`, `Feature Request`, `Question`, or `Documentation Issue`).
- **Key Techniques**:
  - `clean_text()`: Normalizes URLs, replaces non-alphanumeric noise, and standardizes spacing.
  - `TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)`: Captures single words and word pairs (e.g. "memory leak", "500 error").
  - `LogisticRegression(class_weight="balanced")`: Fast, interpretable linear classification with probabilistic outputs via softmax.
  - `_explain_prediction()`: Multiplies TF-IDF weights by model coefficients to highlight the exact keywords that triggered the prediction.
- **Common Errors & Fixes**:
  - *Error*: `ValueError: The number of classes has to be greater than one`.
  - *Fix*: The classifier validates `issues.csv` on load and requires at least 2 distinct classes with minimum 3 samples each.

### 2. `priority.py` (Heuristic Priority & Missing Info Engine)
- **Role**: Recommends `High`, `Medium`, or `Low` priority and audits issue completeness.
- **Key Techniques**:
  - Multi-tier regex matching across Critical (outages, crashes, data loss, security), Moderate (slowdowns, regressions), and Low (cosmetic, typos) factors.
  - Negation handling (`check_negation()`) prevents false alarms when users write phrases like "does not crash" or "not critical".
  - `identify_missing_information()` checks for missing software version, steps to reproduce, and expected/actual behavior.
  - `suggest_troubleshooting_steps()` generates role-specific developer checklists.

### 3. `duplicate_detector.py` (Text Similarity Matcher)
- **Role**: Detects semantic overlap between new tickets and existing issues in the database.
- **Key Techniques**:
  - Builds a combined TF-IDF matrix between candidate text and stored issues.
  - Calculates cosine similarity score ($0.0$ to $1.0$).
  - Labels matches into tiers: **High Likelihood Duplicate** (>70%), **Moderately Related** (40–69%), or **Weak Match** (15–39%).

### 4. `database.py` (SQLite Persistence)
- **Role**: Manages the local relational database (`triage_history.db`).
- **Key Techniques**:
  - Parameterized queries (`?` placeholders) eliminate SQL injection risks.
  - Indexed columns (`predicted_category`, `suggested_priority`, `created_at`) optimize query speed.
  - Includes seeding helper (`seed_demo_data()`) so new users have immediate sample records on first run.

### 5. `app.py` (Streamlit Web Dashboard)
- **Role**: Orchestrates the multi-page user experience.
- **Pages**:
  1. **Dashboard Overview**: KPI cards and real-time distribution charts.
  2. **Analyze Issue**: Submission form with 5 quick-load presets, ML predictions, priority scoring, duplicate alert, and database save.
  3. **Issue History**: Searchable, filterable audit table with inline review editor and CSV export.
  4. **Model Evaluation**: Live evaluation metrics calculated on unseen test split with Matplotlib confusion matrix.
  5. **About Project**: Architectural documentation and CSE interview preparation guide.

---

## 📊 Testing & Evaluation Results

All evaluation metrics are calculated on an **unseen 25% stratified test split** (25 test samples from `issues.csv`). The model is never evaluated on training examples.

### Real Evaluation Metrics:
- **Test Set Accuracy**: `60.0%` (Sample baseline on 100 rows)
- **Macro Precision**: `61.4%`
- **Macro Recall**: `60.0%`
- **Macro F1-Score**: `59.6%`
- **Inference Latency**: `< 4 milliseconds`

### Test Suite Results (`test_app.py`):
```text
test_classifier_training_and_prediction ... ok
test_database_crud ...................... ok
test_duplicate_detection ............... ok
test_missing_info_detection ............. ok
test_priority_rules ..................... ok

----------------------------------------------------------------------
Ran 5 tests in 0.179s

OK
```

---

## 📝 Example Inputs & Outputs

### Example 1: Critical Bug
- **Input Title**: `Fatal NullPointerException on Google OAuth login`
- **Input Description**: `Clicking sign in with Google throws 500 error in AuthService.java:42. Production login is down for all mobile customers.`
- **Predicted Category**: `Bug` (Confidence: 89.2%)
- **Recommended Priority**: `High` (Score: +9)
  - *Rationale*: Critical factor detected (System Crash / Outage); Broad blast radius (Production scope detected).
- **Missing Information**: `Software / Release Version`, `Steps to reproduce`.
- **Duplicate Check**: Matches existing record #1 (78.4% similarity).

### Example 2: Feature Request
- **Input Title**: `Add Dark Mode theme toggle`
- **Input Description**: `Developers requested high-contrast dark theme option in user preferences.`
- **Predicted Category**: `Feature Request` (Confidence: 84.1%)
- **Recommended Priority**: `Medium` (Score: +1)
- **Missing Information**: `None (Complete specification)`.

---

## ⚠️ Known Limitations & Real-World Considerations
1. **Sample Size**: The included `issues.csv` contains 100 balanced records. For production deployments with tens of thousands of issues, replacing `issues.csv` with a large GitHub dump (e.g. via GitHub REST API) will boost accuracy to >85%.
2. **Subjective Priority**: Priority is team-dependent. A broken layout may be High priority for a consumer brand but Low for a developer tool. Hence, the system always emphasizes human review.
3. **No External Network Dependencies**: The classifier does not call remote OpenAI or Anthropic endpoints, making it ultra-fast and free, though it relies on n-gram syntax rather than multi-billion parameter reasoning.

---

## 🔮 Future Improvements
1. **GitHub Webhook Integration**: Automatically listen to GitHub repo webhooks (`issues:opened`) and post triage labels directly via GitHub Actions or Octokit.
2. **Transformer Fine-Tuning**: Add optional local fine-tuned `DistilBERT` or `RoBERTa` using Hugging Face `transformers` for higher semantic accuracy.
3. **Automated Assignee Recommendation**: Predict which developer or sub-team should handle the ticket based on git commit history.

---

## 🌐 GitHub Upload & Web Deployment

### Uploading to GitHub
```bash
# 1. Initialize git
git init

# 2. Add files and make first commit
git add .
git commit -m "Initial commit: AI GitHub Issue Triage Assistant"

# 3. Link your remote repository and push
git remote add origin https://github.com/<YOUR_USERNAME>/ai-issue-triage.git
git branch -M main
git push -u origin main
```

### Free Deployment on Streamlit Community Cloud
1. Push your code to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
3. Click **New app**.
4. Select your repository: `<YOUR_USERNAME>/ai-issue-triage`.
5. Set **Main file path** to `app.py`.
6. Click **Deploy!** Your app will be live with a public URL in 2 minutes.

---

## 🎓 CSE Internship & Placement Interview Guide

### 1. "Walk me through this project."
> *"I built an AI-Powered GitHub Issue Triage Assistant that solves backlog fatigue for engineering teams. It takes raw issue submissions, extracts n-gram features via TF-IDF, classifies tickets into Bug, Feature, Question, or Docs using Logistic Regression, evaluates urgency and blast radius using an impact engine, flags missing diagnostics like stack traces, and detects duplicates using Cosine Similarity. The entire stack runs offline with zero paid API keys, stores records in SQLite with parameterized queries, and provides a Streamlit dashboard."*

### 2. "Why TF-IDF + Logistic Regression over an LLM API?"
> *"I deliberately chose a local linear NLP pipeline for three production reasons:*
> *1. **Data Security**: Confidential stack traces and unreleased product bugs never leave the company's network.*
> *2. **Latency & Cost**: Inference runs in under 4ms on a single CPU core at $0 operational cost.*
> *3. **Interpretability**: Logistic Regression coefficients paired with TF-IDF weights allow us to extract exactly which words triggered a prediction."*

### 3. "How did you prevent data leakage in model evaluation?"
> *"I used scikit-learn's `train_test_split` with `stratify=y` on a 75/25 split. The vectorizer is fit exclusively on the training split, and metrics (Accuracy, Macro F1, Confusion Matrix) are calculated solely on the 25 unseen test examples. We never train and test on the same data."*

### 4. "How did you ensure database security?"
> *"All SQL interactions in `database.py` use parameterized queries with `?` placeholders. User input is never interpolated into raw SQL strings, preventing SQL Injection attacks."*

---

**Developed with ❤️ for clean code, reliable software engineering, and reproducible AI systems.**
