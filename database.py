"""
database.py - SQLite Database Management Module
================================================
Handles persistent storage for analyzed GitHub issues using SQLite.
All queries use parameterized SQL statements to prevent SQL injection vulnerabilities.
"""

import sqlite3
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict, Any

DB_FILE = "triage_history.db"


def get_connection(db_path: str = DB_FILE) -> sqlite3.Connection:
    """Create and return a database connection with row factory enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_FILE) -> None:
    """
    Initialize SQLite database and create issues table if it does not already exist.
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS issues (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                suggested_priority TEXT NOT NULL,
                reviewed_category TEXT,
                reviewed_priority TEXT,
                explanation TEXT,
                missing_info TEXT,
                troubleshooting TEXT,
                software_version TEXT,
                steps_to_reproduce TEXT,
                expected_behavior TEXT,
                actual_behavior TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Index for search and filtering performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_category ON issues(predicted_category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_priority ON issues(suggested_priority)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON issues(created_at)")
        conn.commit()


def save_issue(
    title: str,
    description: str,
    predicted_category: str,
    suggested_priority: str,
    reviewed_category: Optional[str] = None,
    reviewed_priority: Optional[str] = None,
    explanation: str = "",
    missing_info: str = "",
    troubleshooting: str = "",
    software_version: str = "",
    steps_to_reproduce: str = "",
    expected_behavior: str = "",
    actual_behavior: str = "",
    db_path: str = DB_FILE
) -> int:
    """
    Save a new analyzed issue report into the database.
    Uses parameterized SQL to guarantee security.
    Returns the newly inserted record ID.
    """
    init_db(db_path)
    # Default reviewed values to predicted/suggested if not explicitly changed
    rev_cat = reviewed_category if reviewed_category else predicted_category
    rev_prio = reviewed_priority if reviewed_priority else suggested_priority

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO issues (
                title, description, predicted_category, suggested_priority,
                reviewed_category, reviewed_priority, explanation, missing_info,
                troubleshooting, software_version, steps_to_reproduce,
                expected_behavior, actual_behavior, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title.strip(),
            description.strip(),
            predicted_category,
            suggested_priority,
            rev_cat,
            rev_prio,
            explanation,
            missing_info,
            troubleshooting,
            software_version.strip() if software_version else "",
            steps_to_reproduce.strip() if steps_to_reproduce else "",
            expected_behavior.strip() if expected_behavior else "",
            actual_behavior.strip() if actual_behavior else "",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        conn.commit()
        return cursor.lastrowid


def get_all_issues(
    search_query: Optional[str] = None,
    category_filter: Optional[str] = None,
    priority_filter: Optional[str] = None,
    db_path: str = DB_FILE
) -> List[Dict[str, Any]]:
    """
    Retrieve issues from database with optional full-text search and category/priority filters.
    Results are ordered by created_at descending (newest first).
    """
    init_db(db_path)
    query = "SELECT * FROM issues WHERE 1=1"
    params: List[Any] = []

    if search_query and search_query.strip():
        term = f"%{search_query.strip()}%"
        query += " AND (title LIKE ? OR description LIKE ? OR software_version LIKE ?)"
        params.extend([term, term, term])

    if category_filter and category_filter != "All":
        query += " AND (reviewed_category = ? OR (reviewed_category IS NULL AND predicted_category = ?))"
        params.extend([category_filter, category_filter])

    if priority_filter and priority_filter != "All":
        query += " AND (reviewed_priority = ? OR (reviewed_priority IS NULL AND suggested_priority = ?))"
        params.extend([priority_filter, priority_filter])

    query += " ORDER BY id DESC"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_issue_by_id(issue_id: int, db_path: str = DB_FILE) -> Optional[Dict[str, Any]]:
    """Fetch a single issue by its primary key ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM issues WHERE id = ?", (issue_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def update_issue_review(
    issue_id: int,
    reviewed_category: str,
    reviewed_priority: str,
    db_path: str = DB_FILE
) -> bool:
    """
    Update human-reviewed category and priority for a specific issue.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE issues
            SET reviewed_category = ?, reviewed_priority = ?
            WHERE id = ?
        """, (reviewed_category, reviewed_priority, issue_id))
        conn.commit()
        return cursor.rowcount > 0


def delete_issue(issue_id: int, db_path: str = DB_FILE) -> bool:
    """Delete an issue from the database by its ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM issues WHERE id = ?", (issue_id,))
        conn.commit()
        return cursor.rowcount > 0


def get_statistics(db_path: str = DB_FILE) -> Dict[str, Any]:
    """
    Calculate summary statistics for dashboard metrics and visualizations.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # Total count
        cursor.execute("SELECT COUNT(*) FROM issues")
        total_count = cursor.fetchone()[0]

        if total_count == 0:
            return {
                "total": 0,
                "category_counts": {},
                "priority_counts": {},
                "reviewed_changes": 0,
                "missing_info_rate": 0.0,
            }

        # Category distribution (using effective reviewed category)
        cursor.execute("""
            SELECT COALESCE(reviewed_category, predicted_category) AS cat, COUNT(*)
            FROM issues GROUP BY cat
        """)
        cat_counts = dict(cursor.fetchall())

        # Priority distribution (using effective reviewed priority)
        cursor.execute("""
            SELECT COALESCE(reviewed_priority, suggested_priority) AS prio, COUNT(*)
            FROM issues GROUP BY prio
        """)
        prio_counts = dict(cursor.fetchall())

        # Count how many records were modified by user review
        cursor.execute("""
            SELECT COUNT(*) FROM issues
            WHERE (reviewed_category IS NOT NULL AND reviewed_category != predicted_category)
               OR (reviewed_priority IS NOT NULL AND reviewed_priority != suggested_priority)
        """)
        reviewed_changes = cursor.fetchone()[0]

        # Rate of issues with missing information identified
        cursor.execute("""
            SELECT COUNT(*) FROM issues
            WHERE missing_info IS NOT NULL AND missing_info != '' AND missing_info != 'None'
        """)
        missing_count = cursor.fetchone()[0]
        missing_rate = round((missing_count / total_count) * 100, 1)

        return {
            "total": total_count,
            "category_counts": cat_counts,
            "priority_counts": prio_counts,
            "reviewed_changes": reviewed_changes,
            "missing_info_rate": missing_rate,
        }


def export_to_dataframe(db_path: str = DB_FILE) -> pd.DataFrame:
    """Return all database records as a pandas DataFrame for CSV export or reporting."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM issues ORDER BY id DESC", conn)
        return df


def seed_demo_data(db_path: str = DB_FILE) -> None:
    """
    Seed 5 initial diverse demo issues if the database is currently empty.
    Allows immediate demonstration in interviews without having to enter manual data first.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM issues")
        if cursor.fetchone()[0] > 0:
            return  # Already populated

    sample_seed = [
        (
            "Authentication service throws NullPointerException on Google OAuth",
            "When clicking Sign in with Google on the login page, the server crashes with a 500 status and NullPointerException in AuthService.java line 42.",
            "Bug", "High", "Bug", "High",
            "Crashing login flow directly prevents all Google OAuth users from accessing the platform.",
            "Steps to reproduce, Software version, Expected behavior, Actual behavior",
            "Check server logs around AuthService.java:42; inspect client secret and redirect URI in Google Developer Console.",
            "v2.4.1", "1. Open login page\n2. Click 'Sign in with Google'\n3. Observe 500 error",
            "User redirected to home dashboard", "Internal Server Error 500"
        ),
        (
            "Add Dark Mode theme toggle in user preferences",
            "Many developers work late at night and request a high-contrast dark theme option that remembers user preference across browser sessions.",
            "Feature Request", "Medium", "Feature Request", "Medium",
            "High user quality-of-life request; does not block core platform functionality.",
            "None",
            "Review CSS variable architecture; implement CSS class toggle and synchronize with localStorage.",
            "v2.4.0", "N/A", "Dark mode UI applied", "Only default light theme available"
        ),
        (
            "How to configure PostgreSQL connection pooling with Docker Compose?",
            "I am setting up our staging environment using docker-compose.yml. Which environment variables control DB_POOL_SIZE and DB_TIMEOUT?",
            "Question", "Low", "Question", "Low",
            "Configuration guidance request; no defect or system outage reported.",
            "Software version",
            "Refer user to config.example.env and docs/deployment.md; provide sample docker-compose environment snippet.",
            "", "Run docker-compose up", "DB connections accepted cleanly", "Connection pool exhausted under light test load"
        ),
        (
            "Broken hyperlinks on API documentation endpoints v2",
            "The URLs in docs/api.md under Authentication return 404 Not Found because the path was renamed to /api/v2/auth.",
            "Documentation Issue", "Medium", "Documentation Issue", "Medium",
            "Outdated docs directly mislead developers integrating third-party APIs.",
            "Steps to reproduce",
            "Update anchor URLs in docs/api.md to point to /api/v2/auth; add automated broken link checker to CI pipeline.",
            "v2.3.9", "Click links in docs/api.md", "Documentation page opens", "HTTP 404 Not Found"
        ),
        (
            "Critical: Payment gateway charge duplicated on mobile network drop",
            "If a customer experiences a network drop during 3D Secure checkout, the retry button initiates a duplicate Stripe charge.",
            "Bug", "High", "Bug", "High",
            "Financial integrity issue causing direct customer billing complaints.",
            "Steps to reproduce, Software version",
            "Verify idempotent keys are passed to Stripe API; disable submit button immediately on first touch.",
            "v2.4.2", "Simulate offline mode during 3DS", "Single charge with idempotency key", "Two debit notifications received"
        )
    ]

    for item in sample_seed:
        save_issue(
            title=item[0],
            description=item[1],
            predicted_category=item[2],
            suggested_priority=item[3],
            reviewed_category=item[4],
            reviewed_priority=item[5],
            explanation=item[6],
            missing_info=item[7],
            troubleshooting=item[8],
            software_version=item[9],
            steps_to_reproduce=item[10],
            expected_behavior=item[11],
            actual_behavior=item[12],
            db_path=db_path
        )
