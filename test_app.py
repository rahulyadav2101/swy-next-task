"""
test_app.py - Automated Unit & Integration Tests
=================================================
Validates the end-to-end functionality of all core modules:
- database.py
- classifier.py
- priority.py
- duplicate_detector.py
"""

import os
import unittest
import pandas as pd
import database
import classifier
import priority
import duplicate_detector

TEST_DB = "test_run.db"


class TestTriageSystem(unittest.TestCase):

    def setUp(self):
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)
        database.init_db(TEST_DB)

    def tearDown(self):
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)

    def test_database_crud(self):
        """Test database initialization, seeding, insertion, search, and update."""
        database.seed_demo_data(TEST_DB)
        issues = database.get_all_issues(db_path=TEST_DB)
        self.assertGreaterEqual(len(issues), 5)

        # Test insert
        new_id = database.save_issue(
            title="Payment gateway timeout",
            description="Stripe webhook timeout after 3s",
            predicted_category="Bug",
            suggested_priority="High",
            db_path=TEST_DB
        )
        self.assertIsNotNone(new_id)

        # Test update review
        updated = database.update_issue_review(new_id, "Bug", "High", db_path=TEST_DB)
        self.assertTrue(updated)

        # Test statistics
        stats = database.get_statistics(TEST_DB)
        self.assertGreaterEqual(stats["total"], 6)

        # Test delete
        deleted = database.delete_issue(new_id, db_path=TEST_DB)
        self.assertTrue(deleted)

    def test_classifier_training_and_prediction(self):
        """Test scikit-learn ML pipeline training and predictions."""
        clf = classifier.IssueClassifier("issues.csv")
        trained = clf.train(test_size=0.25, random_state=42)
        self.assertTrue(trained)
        self.assertTrue(clf.is_trained)
        self.assertGreater(clf.evaluation_results["accuracy"], 0.40)

        # Test predictions for Bug
        bug_pred = clf.predict("NullPointerException on user login", "App crashes with 500 error in AuthService")
        self.assertEqual(bug_pred["predicted_category"], "Bug")
        self.assertIn("Bug", bug_pred["probabilities"])
        self.assertGreater(len(bug_pred["top_keywords"]), 0)

        # Test prediction for Feature Request
        feat_pred = clf.predict("Add Dark Mode toggle", "Please add support for dark mode theme in settings")
        self.assertEqual(feat_pred["predicted_category"], "Feature Request")

    def test_priority_rules(self):
        """Test priority recommendation rules and negation handling."""
        # Critical crash should be High
        crit_res = priority.recommend_priority(
            title="Critical: SQL Injection in search API",
            description="All user records can be dumped. Entire system compromised.",
            category="Bug"
        )
        self.assertEqual(crit_res["priority"], "High")

        # Minor cosmetic typo should be Low
        low_res = priority.recommend_priority(
            title="Minor typo in button text",
            description="The word 'Submit' is spelled 'Submitt'. 2px misalignment in icon.",
            category="Bug"
        )
        self.assertEqual(low_res["priority"], "Low")

    def test_missing_info_detection(self):
        """Test detection of missing version, reproduction steps, etc."""
        # Incomplete report
        missing = priority.identify_missing_information(
            title="App broken",
            description="It fails",
            category="Bug"
        )
        self.assertIn("Software / Release Version (e.g., v2.3.1, commit hash, or environment).", missing)
        self.assertIn("Step-by-step instructions to reproduce the bug.", missing)

        # Complete report
        complete_missing = priority.identify_missing_information(
            title="Login crash in v2.4.1",
            description="Crashes with stack trace",
            category="Bug",
            software_version="v2.4.1",
            steps_to_reproduce="1. Click login",
            expected_behavior="Redirect to home",
            actual_behavior="500 error"
        )
        self.assertEqual(len(complete_missing), 0)

    def test_duplicate_detection(self):
        """Test TF-IDF cosine similarity matching against stored issues."""
        database.seed_demo_data(TEST_DB)
        stored = database.get_all_issues(db_path=TEST_DB)

        matches = duplicate_detector.find_similar_issues(
            candidate_title="Authentication throws NullPointer on Google OAuth login",
            candidate_description="When signing in with Google OAuth, 500 status occurs",
            stored_issues=stored,
            top_k=3,
            min_threshold=0.10
        )
        self.assertGreater(len(matches), 0)
        top = matches[0]
        self.assertIn("Authentication", top["title"])
        self.assertGreater(top["similarity_percentage"], 15.0)


if __name__ == "__main__":
    unittest.main()
