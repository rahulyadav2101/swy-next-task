"""
duplicate_detector.py - Duplicate Issue Detection Module
=========================================================
Uses scikit-learn's TF-IDF Vectorizer and Cosine Similarity to compare incoming
issues against previously saved issues in the database.
Identifies potential duplicate reports or related tickets and provides confidence
scores with transparent advisory labels.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


def clean_text_for_similarity(text: str) -> str:
    """Normalize text for semantic similarity comparison."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_similar_issues(
    candidate_title: str,
    candidate_description: str,
    stored_issues: List[Dict[str, Any]],
    top_k: int = 5,
    min_threshold: float = 0.15
) -> List[Dict[str, Any]]:
    """
    Compare candidate issue against stored database records.

    Parameters:
        candidate_title: Title of new issue being evaluated
        candidate_description: Description of new issue
        stored_issues: List of dicts retrieved from database (id, title, description, ...)
        top_k: Maximum number of similar issues to return
        min_threshold: Minimum cosine similarity score (0.0 to 1.0) to qualify

    Returns:
        List of dicts containing matched issue details, similarity percentage,
        and qualitative classification.
    """
    if not stored_issues:
        return []

    candidate_text = clean_text_for_similarity(f"{candidate_title} {candidate_title} {candidate_description}")
    if not candidate_text:
        return []

    # Build corpus: index 0 is candidate, indices 1..N are stored issues
    corpus = [candidate_text]
    valid_stored: List[Dict[str, Any]] = []

    for issue in stored_issues:
        title = issue.get("title", "")
        desc = issue.get("description", "")
        text = clean_text_for_similarity(f"{title} {title} {desc}")
        if text:
            corpus.append(text)
            valid_stored.append(issue)

    if not valid_stored:
        return []

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=3000,
            sublinear_tf=True
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except Exception:
        # Fallback if vocabulary is too sparse
        return []

    # Candidate vector is row 0; stored issues are rows 1 to end
    candidate_vec = tfidf_matrix[0:1]
    stored_vecs = tfidf_matrix[1:]

    # Compute pairwise cosine similarities
    similarity_scores = cosine_similarity(candidate_vec, stored_vecs)[0]

    # Rank indices by descending similarity
    ranked_indices = np.argsort(similarity_scores)[::-1]

    results: List[Dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(similarity_scores[idx])
        if score < min_threshold:
            continue

        matched_issue = valid_stored[idx]

        # Determine qualitative suggestion tier
        if score >= 0.70:
            tier = "High Likelihood Duplicate"
            badge_color = "red"
        elif score >= 0.40:
            tier = "Moderately Related"
            badge_color = "orange"
        else:
            tier = "Weak / Low Match"
            badge_color = "gray"

        results.append({
            "id": matched_issue.get("id"),
            "title": matched_issue.get("title", "Untitled"),
            "description": matched_issue.get("description", ""),
            "category": matched_issue.get("reviewed_category") or matched_issue.get("predicted_category", "Unknown"),
            "priority": matched_issue.get("reviewed_priority") or matched_issue.get("suggested_priority", "Unknown"),
            "created_at": matched_issue.get("created_at", "N/A"),
            "similarity_raw": round(score, 4),
            "similarity_percentage": round(score * 100, 1),
            "tier": tier,
            "badge_color": badge_color
        })

        if len(results) >= top_k:
            break

    return results
