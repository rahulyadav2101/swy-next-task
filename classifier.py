"""
classifier.py - Machine Learning Text Classification Module
============================================================
Implements an end-to-end NLP classification pipeline using scikit-learn.
Combines TF-IDF vectorization with Multinomial Logistic Regression to
classify GitHub issues into one of four categories:
  - Bug
  - Feature Request
  - Question
  - Documentation Issue

Includes real model training, stratified train/test split, strict test-set
evaluation, confusion matrix computation, and prediction explainability.
"""

import os
import re
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

DEFAULT_DATASET_PATH = "issues.csv"
CATEGORIES = ["Bug", "Feature Request", "Question", "Documentation Issue"]


def clean_text(text: str) -> str:
    """
    Preprocess text:
    - Lowercase
    - Replace URLs and code blocks with tokens
    - Remove special characters while preserving words and numbers
    - Normalize whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Normalize URLs
    text = re.sub(r"https?://\S+|www\.\S+", " url_link ", text)
    # Normalize inline code or paths
    text = re.sub(r"[`/\\_-]", " ", text)
    # Remove non-alphanumeric except spaces
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    # Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


class IssueClassifier:
    """
    Scikit-learn based text classifier for GitHub issues.
    Trains on combined title and description text.
    """

    def __init__(self, dataset_path: str = DEFAULT_DATASET_PATH):
        self.dataset_path = dataset_path
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.model: Optional[LogisticRegression] = None
        self.classes_: List[str] = []
        self.is_trained: bool = False
        self.evaluation_results: Dict[str, Any] = {}
        self.train_size: int = 0
        self.test_size: int = 0
        self.dataset_error: Optional[str] = None

    def load_and_validate_dataset(self) -> Optional[pd.DataFrame]:
        """
        Load dataset from CSV and check minimum requirements.
        Returns DataFrame if valid, or sets self.dataset_error.
        """
        if not os.path.exists(self.dataset_path):
            self.dataset_error = f"Dataset file '{self.dataset_path}' not found."
            return None

        try:
            df = pd.read_csv(self.dataset_path)
        except Exception as e:
            self.dataset_error = f"Error reading CSV file: {str(e)}"
            return None

        # Verify required columns exist
        required_cols = {"title", "description", "category"}
        if not required_cols.issubset(df.columns):
            self.dataset_error = f"Dataset must contain columns: {required_cols}. Found: {list(df.columns)}"
            return None

        # Drop null values
        df = df.dropna(subset=["title", "description", "category"]).copy()

        # Check category representation
        cat_counts = df["category"].value_counts()
        if len(cat_counts) < 2:
            self.dataset_error = f"Dataset must have at least 2 distinct categories. Found: {list(cat_counts.keys())}"
            return None

        min_samples_per_class = 3
        under_represented = cat_counts[cat_counts < min_samples_per_class]
        if not under_represented.empty:
            self.dataset_error = (
                f"Each category must have at least {min_samples_per_class} examples for train/test split. "
                f"Low categories: {dict(under_represented)}"
            )
            return None

        return df

    def train(self, test_size: float = 0.25, random_state: int = 42) -> bool:
        """
        Train the TF-IDF + LogisticRegression pipeline.
        Splits data with stratification to guarantee equal category representation.
        Calculates evaluation metrics exclusively on the unseen test set.
        """
        df = self.load_and_validate_dataset()
        if df is None:
            return False

        # Combine title (weighted 2x) and description for richer semantic signals
        df["combined_text"] = df["title"].fillna("") + " " + df["title"].fillna("") + " " + df["description"].fillna("")
        df["cleaned_text"] = df["combined_text"].apply(clean_text)

        X = df["cleaned_text"].values
        y = df["category"].values

        # Stratified train/test split
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=random_state,
                stratify=y
            )
        except Exception as e:
            self.dataset_error = f"Failed to perform train/test split: {str(e)}"
            return False

        self.train_size = len(X_train)
        self.test_size = len(X_test)

        # Feature extraction with TF-IDF (unigrams & bigrams, sublinear TF)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=2500,
            sublinear_tf=True
        )

        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        # Train multinomial Logistic Regression
        self.model = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            C=1.5,
            class_weight="balanced"
        )
        self.model.fit(X_train_vec, y_train)
        self.classes_ = list(self.model.classes_)
        self.is_trained = True

        # STRICT EVALUATION ON UNSEEN TEST SET ONLY
        y_pred = self.model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        per_class_p, per_class_r, per_class_f1, per_class_supp = precision_recall_fscore_support(
            y_test, y_pred, labels=self.classes_, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=self.classes_)

        per_class_metrics = {}
        for idx, cls_name in enumerate(self.classes_):
            per_class_metrics[cls_name] = {
                "precision": round(float(per_class_p[idx]), 4),
                "recall": round(float(per_class_r[idx]), 4),
                "f1_score": round(float(per_class_f1[idx]), 4),
                "support": int(per_class_supp[idx])
            }

        self.evaluation_results = {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "per_class": per_class_metrics,
            "confusion_matrix": cm.tolist(),
            "classes": self.classes_,
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "category_distribution": dict(df["category"].value_counts())
        }

        return True

    def predict(self, title: str, description: str) -> Dict[str, Any]:
        """
        Predict category for a new issue.
        Returns:
            - predicted_category: str
            - confidence: float (0.0 to 1.0)
            - probabilities: dict of class -> probability
            - top_keywords: list of top contributing features found in text
        """
        if not self.is_trained or self.model is None or self.vectorizer is None:
            # Fallback heuristic if ML model is unavailable
            return self._heuristic_fallback(title, description)

        combined_text = f"{title} {title} {description}"
        cleaned = clean_text(combined_text)

        if not cleaned.strip():
            return {
                "predicted_category": "Question",
                "confidence": 0.25,
                "probabilities": {cat: 0.25 for cat in self.classes_},
                "top_keywords": [],
                "method": "Empty input fallback"
            }

        vec = self.vectorizer.transform([cleaned])
        probas = self.model.predict_proba(vec)[0]

        best_idx = int(np.argmax(probas))
        best_category = self.classes_[best_idx]
        best_confidence = float(probas[best_idx])

        # Map probabilities to class names
        prob_dict = {
            cls_name: round(float(probas[i]), 4)
            for i, cls_name in enumerate(self.classes_)
        }

        # Extract top contributing keywords for the predicted category
        top_keywords = self._explain_prediction(vec, best_idx)

        return {
            "predicted_category": best_category,
            "confidence": round(best_confidence, 4),
            "probabilities": prob_dict,
            "top_keywords": top_keywords,
            "method": "TF-IDF + LogisticRegression"
        }

    def _explain_prediction(self, vec, class_idx: int) -> List[Tuple[str, float]]:
        """
        Identify which words in the input text had the highest positive coefficients
        for the predicted class. Provides transparent explainability for beginners.
        """
        if self.model is None or self.vectorizer is None:
            return []

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        row = vec.toarray()[0]
        active_indices = np.where(row > 0)[0]

        if len(active_indices) == 0:
            return []

        # Model coefficients for the predicted class
        coefs = self.model.coef_[class_idx]
        # Impact = tfidf_weight * model_coefficient
        impacts = [(feature_names[i], float(row[i] * coefs[i])) for i in active_indices]
        # Sort descending by impact
        impacts.sort(key=lambda x: x[1], reverse=True)

        # Return top positive words
        return [(word, round(score, 3)) for word, score in impacts[:6] if score > 0]

    def _heuristic_fallback(self, title: str, description: str) -> Dict[str, Any]:
        """Rule-based fallback if ML pipeline is not initialized."""
        text = f"{title} {description}".lower()
        if any(w in text for w in ["crash", "error", "fail", "nullpointer", "exception", "broken", "bug"]):
            cat = "Bug"
        elif any(w in text for w in ["add", "feature", "support", "allow", "request", "implement"]):
            cat = "Feature Request"
        elif any(w in text for w in ["doc", "readme", "typo", "tutorial", "guide", "link"]):
            cat = "Documentation Issue"
        else:
            cat = "Question"

        return {
            "predicted_category": cat,
            "confidence": 0.50,
            "probabilities": {cat: 0.50},
            "top_keywords": [],
            "method": "Rule-based fallback (Model not trained)"
        }
