"""
app.py - AI-Powered GitHub Issue Triage Assistant
=================================================
A modern Streamlit web dashboard for automated issue classification,
priority recommendation, missing information detection, duplicate checking,
and persistent SQLite triage history management.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List
import os

# Import modular components
import database
import classifier
import priority
import duplicate_detector

# Page configuration
st.set_page_config(
    page_title="GitHub Issue Triage Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
CUSTOM_CSS = """
<style>
    /* Global Typography & Spacing */
    .main {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header Container */
    .app-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        color: #ffffff;
        padding: 1.8rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .app-header h1 {
        color: #f8fafc;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .app-header p {
        color: #94a3b8;
        font-size: 1.05rem;
        margin: 0;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem 1rem;
        text-align: center;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-label {
        font-size: 0.88rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.2rem;
    }

    /* Badge styles */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    .badge-low {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }

    .badge-bug {
        background-color: #ffe4e6;
        color: #be123c;
    }
    .badge-feature {
        background-color: #ede9fe;
        color: #6d28d9;
    }
    .badge-question {
        background-color: #e0f2fe;
        color: #0369a1;
    }
    .badge-doc {
        background-color: #fef3c7;
        color: #b45309;
    }

    /* Report Card */
    .report-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Initialize Database & ML Classifier via Streamlit Cache
@st.cache_resource
def get_classifier_instance():
    """Load and train ML model once, caching in memory."""
    clf = classifier.IssueClassifier("issues.csv")
    clf.train()
    return clf


def initialize_app_state():
    """Ensure database and demo seed are ready."""
    database.init_db()
    # Seed initial demo issues on first run so the dashboard isn't empty
    database.seed_demo_data()


initialize_app_state()
clf = get_classifier_instance()


# SIDEBAR NAVIGATION
st.sidebar.title("🛡️ Triage Assistant")
st.sidebar.caption("AI-Assisted GitHub Issue Management")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "📊 Dashboard Overview",
        "🔍 Analyze Issue",
        "📜 Issue History",
        "📈 Model Evaluation",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Model Status:**  
    🟢 scikit-learn Logistic Regression  
    📁 Dataset: `issues.csv` (100 rows)  
    💾 Storage: SQLite (`triage_history.db`)  
    🔒 Mode: 100% Offline (No paid API)
    """
)


# PAGE 1: DASHBOARD OVERVIEW
if nav_choice == "📊 Dashboard Overview":
    st.markdown("""
        <div class="app-header">
            <h1>📊 Triage Dashboard Overview</h1>
            <p>Real-time analytics and workload overview across incoming GitHub issues</p>
        </div>
    """, unsafe_allow_html=True)

    stats = database.get_statistics()
    all_issues = database.get_all_issues()

    # Top KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['total']}</div>
                <div class="metric-label">Total Triaged Issues</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        high_count = stats['priority_counts'].get('High', 0)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #dc2626;">{high_count}</div>
                <div class="metric-label">High Priority Alerts</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        bug_count = stats['category_counts'].get('Bug', 0)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #be123c;">{bug_count}</div>
                <div class="metric-label">Bugs Logged</div>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: #0284c7;">{stats['missing_info_rate']}%</div>
                <div class="metric-label">Missing Info Rate</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Distribution by Issue Category")
        if stats['category_counts']:
            cat_df = pd.DataFrame(
                list(stats['category_counts'].items()),
                columns=["Category", "Count"]
            ).sort_values(by="Count", ascending=False)
            st.bar_chart(cat_df.set_index("Category"), color="#3b82f6")
        else:
            st.info("No issue records available for category distribution.")

    with chart_col2:
        st.subheader("Distribution by Priority Level")
        if stats['priority_counts']:
            prio_order = ["High", "Medium", "Low"]
            prio_data = {p: stats['priority_counts'].get(p, 0) for p in prio_order}
            prio_df = pd.DataFrame(
                list(prio_data.items()),
                columns=["Priority", "Count"]
            )
            st.bar_chart(prio_df.set_index("Priority"), color="#f59e0b")
        else:
            st.info("No priority statistics available.")

    st.divider()

    # Recent Issues Table
    st.subheader("Recent Triaged Issues")
    if all_issues:
        display_data = []
        for item in all_issues[:6]:
            cat = item.get("reviewed_category") or item.get("predicted_category")
            prio = item.get("reviewed_priority") or item.get("suggested_priority")
            display_data.append({
                "ID": item["id"],
                "Title": item["title"],
                "Category": cat,
                "Priority": prio,
                "Version": item.get("software_version") or "N/A",
                "Logged At": item["created_at"]
            })
        st.dataframe(pd.DataFrame(display_data), use_container_width=True)
    else:
        st.info("No issues triaged yet. Go to 'Analyze Issue' to evaluate your first ticket!")


# PAGE 2: ANALYZE ISSUE
elif nav_choice == "🔍 Analyze Issue":
    st.markdown("""
        <div class="app-header">
            <h1>🔍 Analyze New GitHub Issue</h1>
            <p>Automatic ML classification, impact-based priority recommendation, and missing details checklist</p>
        </div>
    """, unsafe_allow_html=True)

    # Quick Template loader for demonstration
    st.markdown("##### ⚡ Quick Load Demo Scenarios:")
    tcol1, tcol2, tcol3, tcol4, tcol5 = st.columns(5)

    sample_title = ""
    sample_desc = ""
    sample_ver = ""
    sample_repro = ""
    sample_exp = ""
    sample_act = ""

    if "form_title" not in st.session_state:
        st.session_state.form_title = ""
        st.session_state.form_desc = ""
        st.session_state.form_ver = ""
        st.session_state.form_repro = ""
        st.session_state.form_exp = ""
        st.session_state.form_act = ""

    with tcol1:
        if st.button("🔥 Critical Bug"):
            st.session_state.form_title = "Backend crashes with NullPointerException during payment processing"
            st.session_state.form_desc = "When user clicks submit order on checkout, server logs NullPointerException in PaymentGateway.java. All customer payments in production are failing with HTTP 500."
            st.session_state.form_ver = "v2.5.0"
            st.session_state.form_repro = "1. Add item to cart\n2. Click Checkout\n3. Press Pay Now\n4. Observe 500 error"
            st.session_state.form_exp = "Order confirmation page displayed with transaction receipt."
            st.session_state.form_act = "Server returns 500 Internal Server Error; bank account debited without order created."
            st.rerun()

    with tcol2:
        if st.button("✨ Feature Request"):
            st.session_state.form_title = "Add Dark Mode theme toggle in user profile settings"
            st.session_state.form_desc = "Users want an option to switch between dark and light appearance modes to reduce eye strain during nighttime development."
            st.session_state.form_ver = "v2.5.0"
            st.session_state.form_repro = "N/A"
            st.session_state.form_exp = "Dark theme applied across navigation and dashboards."
            st.session_state.form_act = "Only default light theme is currently supported."
            st.rerun()

    with tcol3:
        if st.button("❓ Question"):
            st.session_state.form_title = "How to configure PostgreSQL connection pool size in Docker Compose?"
            st.session_state.form_desc = "Where in the docker-compose.yml or .env configuration file should the DB connection pool max limit and timeout be specified?"
            st.session_state.form_ver = "v2.4.2"
            st.session_state.form_repro = ""
            st.session_state.form_exp = "Proper configuration parameter documented."
            st.session_state.form_act = "Uncertain how to configure pooling."
            st.rerun()

    with tcol4:
        if st.button("📖 Doc Issue"):
            st.session_state.form_title = "Broken hyperlink in Quickstart guide to API authentication"
            st.session_state.form_desc = "The link in README.md section 3 pointing to https://docs.example.com/api/v2/auth returns 404 Not Found error."
            st.session_state.form_ver = "v2.5.0"
            st.session_state.form_repro = "Click the Authentication link in README.md"
            st.session_state.form_exp = "API documentation page loads."
            st.session_state.form_act = "Browser shows 404 Not Found."
            st.rerun()

    with tcol5:
        if st.button("⚠️ Incomplete Bug"):
            st.session_state.form_title = "App not working"
            st.session_state.form_desc = "Something failed when I tried to use it yesterday. Please fix it."
            st.session_state.form_ver = ""
            st.session_state.form_repro = ""
            st.session_state.form_exp = ""
            st.session_state.form_act = ""
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # Issue Analysis Form
    with st.form("triage_form"):
        st.subheader("Issue Submission Details")

        col_t1, col_t2 = st.columns([3, 1])
        with col_t1:
            title_input = st.text_input(
                "Issue Title *",
                value=st.session_state.form_title,
                placeholder="e.g. Database connection pool exhausted under heavy load"
            )
        with col_t2:
            type_mode = st.selectbox(
                "Category Mode",
                ["Automatic (AI Predict)", "Bug", "Feature Request", "Question", "Documentation Issue"],
                help="Select Automatic to let the ML model classify, or manually assign."
            )

        desc_input = st.text_area(
            "Detailed Issue Description *",
            value=st.session_state.form_desc,
            height=140,
            placeholder="Describe what occurred, any error messages, and context..."
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            version_input = st.text_input(
                "Software Version (Optional)",
                value=st.session_state.form_ver,
                placeholder="e.g. v2.4.1, commit hash, or staging"
            )
        with col_d2:
            repro_input = st.text_area(
                "Steps to Reproduce (Optional)",
                value=st.session_state.form_repro,
                height=70,
                placeholder="1. Step one\n2. Step two"
            )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            exp_input = st.text_area(
                "Expected Behavior (Optional)",
                value=st.session_state.form_exp,
                height=70,
                placeholder="What was supposed to happen?"
            )
        with col_b2:
            act_input = st.text_area(
                "Actual Behavior (Optional)",
                value=st.session_state.form_act,
                height=70,
                placeholder="What actually happened?"
            )

        submit_btn = st.form_submit_button("🚀 Analyze Issue", use_container_width=True)

    # When Form is Submitted
    if submit_btn:
        if not title_input.strip() or not desc_input.strip():
            st.error("❌ Please provide both an **Issue Title** and a **Detailed Description** before analyzing.")
        else:
            with st.spinner("Analyzing issue semantics, evaluating priority, and scanning duplicates..."):
                # 1. Category Classification
                if type_mode == "Automatic (AI Predict)":
                    prediction_res = clf.predict(title_input, desc_input)
                    predicted_category = prediction_res["predicted_category"]
                    confidence = prediction_res["confidence"]
                    probabilities = prediction_res["probabilities"]
                    top_keywords = prediction_res.get("top_keywords", [])
                else:
                    predicted_category = type_mode
                    confidence = 1.0
                    probabilities = {type_mode: 1.0}
                    top_keywords = []

                # 2. Priority Recommendation
                prio_res = priority.recommend_priority(
                    title=title_input,
                    description=desc_input,
                    category=predicted_category,
                    software_version=version_input,
                    steps_to_reproduce=repro_input
                )
                suggested_priority = prio_res["priority"]

                # 3. Missing Information Detection
                missing_info_list = priority.identify_missing_information(
                    title=title_input,
                    description=desc_input,
                    category=predicted_category,
                    software_version=version_input,
                    steps_to_reproduce=repro_input,
                    expected_behavior=exp_input,
                    actual_behavior=act_input
                )

                # 4. Troubleshooting Steps
                troubleshoot_steps = priority.suggest_troubleshooting_steps(
                    category=predicted_category,
                    priority=suggested_priority,
                    title=title_input,
                    description=desc_input
                )

                # 5. Duplicate Detection
                stored_issues = database.get_all_issues()
                duplicates = duplicate_detector.find_similar_issues(
                    candidate_title=title_input,
                    candidate_description=desc_input,
                    stored_issues=stored_issues,
                    top_k=3
                )

                # Save current analysis in session state for rendering & database storage
                st.session_state.current_analysis = {
                    "title": title_input,
                    "description": desc_input,
                    "predicted_category": predicted_category,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "top_keywords": top_keywords,
                    "suggested_priority": suggested_priority,
                    "priority_reasons": prio_res["reasons"],
                    "priority_summary": prio_res["summary"],
                    "missing_info": missing_info_list,
                    "troubleshooting": troubleshoot_steps,
                    "software_version": version_input,
                    "steps_to_reproduce": repro_input,
                    "expected_behavior": exp_input,
                    "actual_behavior": act_input,
                    "duplicates": duplicates
                }

    # Render Analysis Results if Available
    if "current_analysis" in st.session_state:
        analysis = st.session_state.current_analysis

        st.success("✅ Issue Analysis Complete!")

        # Results Summary Header Cards
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.markdown("### 🏷️ Predicted Category")
            cat_badge_class = {
                "Bug": "badge-bug",
                "Feature Request": "badge-feature",
                "Question": "badge-question",
                "Documentation Issue": "badge-doc"
            }.get(analysis['predicted_category'], "")

            st.markdown(
                f"<span class='badge {cat_badge_class}' style='font-size: 1.3rem; padding: 0.4rem 1.2rem;'>"
                f"{analysis['predicted_category']}</span> "
                f"<span style='color: #64748b; margin-left: 0.8rem; font-size: 1rem;'>Confidence: <b>{analysis['confidence']*100:.1f}%</b></span>",
                unsafe_allow_html=True
            )

            # Probabilities breakdown chart
            prob_df = pd.DataFrame(
                list(analysis["probabilities"].items()),
                columns=["Category", "Probability"]
            )
            st.caption("Class Probability Distribution:")
            st.bar_chart(prob_df.set_index("Category"), color="#6366f1")

            if analysis["top_keywords"]:
                st.caption("Top Contributing Keywords in Input:")
                kw_tags = " ".join([f"`{word}` ({score})" for word, score in analysis["top_keywords"]])
                st.markdown(kw_tags)

        with res_col2:
            st.markdown("### ⚡ Priority Recommendation")
            prio_badge_class = {
                "High": "badge-high",
                "Medium": "badge-medium",
                "Low": "badge-low"
            }.get(analysis['suggested_priority'], "")

            st.markdown(
                f"<span class='badge {prio_badge_class}' style='font-size: 1.3rem; padding: 0.4rem 1.2rem;'>"
                f"{analysis['suggested_priority']} Priority</span>",
                unsafe_allow_html=True
            )

            st.markdown(f"**Rationale:** {analysis['priority_summary']}")
            with st.expander("View Detailed Priority Scoring Factors", expanded=True):
                for reason in analysis["priority_reasons"]:
                    st.markdown(f"- {reason}")
                st.caption("⚠️ *Disclaimer: Priority is an automated recommendation based on impact rules. Human triage maintainers should review and confirm.*")

        st.divider()

        # Section: Missing Information Checklist
        st.markdown("### 📋 Missing Information Inspection")
        if analysis["missing_info"]:
            st.warning(f"⚠️ We identified **{len(analysis['missing_info'])}** missing detail(s) that developers typically require:")
            for item in analysis["missing_info"]:
                st.markdown(f"- **Missing:** {item}")
        else:
            st.success("🎉 Excellent! All key diagnostic details (version, reproduction steps, expected/actual behavior) appear to be provided.")

        # Section: Suggested Developer Troubleshooting Steps
        st.markdown("### 🛠️ Suggested Developer Triage Steps")
        for step in analysis["troubleshooting"]:
            st.markdown(f"- [ ] {step}")

        # Section: Duplicate Issue Detection
        st.markdown("### 🔍 Potential Duplicate Issue Scan")
        if analysis["duplicates"]:
            st.info("Found existing issues with similar wording in the database. Review to avoid redundant triage:")
            for dup in analysis["duplicates"]:
                dup_col1, dup_col2 = st.columns([4, 1])
                with dup_col1:
                    st.markdown(f"**#{dup['id']} - {dup['title']}**")
                    st.caption(f"Category: {dup['category']} | Priority: {dup['priority']} | Date: {dup['created_at']}")
                with dup_col2:
                    st.markdown(f"**{dup['similarity_percentage']}% Match**")
                    st.caption(f"*{dup['tier']}*")
                st.markdown("---")
        else:
            st.write("No similar reports detected in the database. This appears to be a unique issue.")

        st.divider()

        # Section: Human Review & Save to Database
        st.markdown("### 💾 Human Review & Save to SQLite History")
        st.write("Reviewers can confirm or override the AI suggestions before saving to the permanent audit record.")

        save_col1, save_col2, save_col3 = st.columns([2, 2, 2])
        with save_col1:
            reviewed_cat = st.selectbox(
                "Confirm / Override Category",
                ["Bug", "Feature Request", "Question", "Documentation Issue"],
                index=["Bug", "Feature Request", "Question", "Documentation Issue"].index(analysis['predicted_category'])
            )
        with save_col2:
            reviewed_prio = st.selectbox(
                "Confirm / Override Priority",
                ["High", "Medium", "Low"],
                index=["High", "Medium", "Low"].index(analysis['suggested_priority'])
            )
        with save_col3:
            st.write("")
            st.write("")
            if st.button("💾 Save Issue to Database", type="primary", use_container_width=True):
                # Prepare summary strings
                reasons_str = "; ".join(analysis["priority_reasons"])
                missing_str = ", ".join(analysis["missing_info"]) if analysis["missing_info"] else "None"
                troubleshoot_str = " | ".join(analysis["troubleshooting"])

                new_id = database.save_issue(
                    title=analysis["title"],
                    description=analysis["description"],
                    predicted_category=analysis["predicted_category"],
                    suggested_priority=analysis["suggested_priority"],
                    reviewed_category=reviewed_cat,
                    reviewed_priority=reviewed_prio,
                    explanation=reasons_str,
                    missing_info=missing_str,
                    troubleshooting=troubleshoot_str,
                    software_version=analysis["software_version"],
                    steps_to_reproduce=analysis["steps_to_reproduce"],
                    expected_behavior=analysis["expected_behavior"],
                    actual_behavior=analysis["actual_behavior"]
                )
                st.success(f"🎉 Issue saved successfully to SQLite database as record **#{new_id}**! View it in the 'Issue History' page.")


# PAGE 3: ISSUE HISTORY
elif nav_choice == "📜 Issue History":
    st.markdown("""
        <div class="app-header">
            <h1>📜 Triage History & Records</h1>
            <p>Search, filter, review, and export all historical issue triage reports from SQLite</p>
        </div>
    """, unsafe_allow_html=True)

    # Search & Filter Controls Row
    filter_col1, filter_col2, filter_col3 = st.columns([3, 1, 1])
    with filter_col1:
        search_query = st.text_input("🔍 Search by title, description, or version", "")
    with filter_col2:
        cat_filter = st.selectbox("Category Filter", ["All", "Bug", "Feature Request", "Question", "Documentation Issue"])
    with filter_col3:
        prio_filter = st.selectbox("Priority Filter", ["All", "High", "Medium", "Low"])

    issues_list = database.get_all_issues(
        search_query=search_query,
        category_filter=cat_filter,
        priority_filter=prio_filter
    )

    h_col1, h_col2 = st.columns([4, 1])
    with h_col1:
        st.write(f"Showing **{len(issues_list)}** matching issue record(s)")
    with h_col2:
        df_export = database.export_to_dataframe()
        if not df_export.empty:
            csv_data = df_export.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Export CSV",
                data=csv_data,
                file_name="github_triage_history.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    if not issues_list:
        st.info("No matching records found in database history. Try clearing filters or analyze a new issue.")
    else:
        for item in issues_list:
            eff_cat = item.get("reviewed_category") or item.get("predicted_category")
            eff_prio = item.get("reviewed_priority") or item.get("suggested_priority")

            prio_badge = {
                "High": "badge-high",
                "Medium": "badge-medium",
                "Low": "badge-low"
            }.get(eff_prio, "")

            cat_badge = {
                "Bug": "badge-bug",
                "Feature Request": "badge-feature",
                "Question": "badge-question",
                "Documentation Issue": "badge-doc"
            }.get(eff_cat, "")

            with st.expander(f"#{item['id']} - {item['title']} ({eff_cat} | {eff_prio})"):
                card_col1, card_col2 = st.columns([3, 1])
                with card_col1:
                    st.markdown(f"**Description:**\n{item['description']}")
                    if item.get("software_version"):
                        st.markdown(f"**Version:** `{item['software_version']}`")
                    if item.get("steps_to_reproduce"):
                        st.markdown(f"**Steps to Reproduce:**\n{item['steps_to_reproduce']}")
                    if item.get("expected_behavior") or item.get("actual_behavior"):
                        st.markdown(f"**Expected:** {item.get('expected_behavior') or 'N/A'}")
                        st.markdown(f"**Actual:** {item.get('actual_behavior') or 'N/A'}")
                    if item.get("missing_info"):
                        st.markdown(f"**Missing Info Identified:** {item['missing_info']}")
                with card_col2:
                    st.markdown(f"<span class='badge {cat_badge}'>{eff_cat}</span>", unsafe_allow_html=True)
                    st.markdown(f"<span class='badge {prio_badge}'>{eff_prio} Priority</span>", unsafe_allow_html=True)
                    st.caption(f"Logged: {item['created_at']}")
                    if item.get("reviewed_category") != item.get("predicted_category") or item.get("reviewed_priority") != item.get("suggested_priority"):
                        st.caption("*(Human Reviewed)*")

                # Edit review modal / form
                st.markdown("---")
                e_col1, e_col2, e_col3, e_col4 = st.columns([2, 2, 1, 1])
                with e_col1:
                    new_rev_cat = st.selectbox(
                        "Update Category",
                        ["Bug", "Feature Request", "Question", "Documentation Issue"],
                        index=["Bug", "Feature Request", "Question", "Documentation Issue"].index(eff_cat),
                        key=f"cat_{item['id']}"
                    )
                with e_col2:
                    new_rev_prio = st.selectbox(
                        "Update Priority",
                        ["High", "Medium", "Low"],
                        index=["High", "Medium", "Low"].index(eff_prio),
                        key=f"prio_{item['id']}"
                    )
                with e_col3:
                    st.write("")
                    st.write("")
                    if st.button("Update", key=f"upd_{item['id']}"):
                        database.update_issue_review(item['id'], new_rev_cat, new_rev_prio)
                        st.success(f"Record #{item['id']} updated.")
                        st.rerun()
                with e_col4:
                    st.write("")
                    st.write("")
                    if st.button("Delete", key=f"del_{item['id']}"):
                        database.delete_issue(item['id'])
                        st.warning(f"Record #{item['id']} deleted.")
                        st.rerun()


# PAGE 4: MODEL EVALUATION
elif nav_choice == "📈 Model Evaluation":
    st.markdown("""
        <div class="app-header">
            <h1>📈 Machine Learning Model Evaluation</h1>
            <p>Transparent performance metrics calculated strictly on an unseen stratified test split</p>
        </div>
    """, unsafe_allow_html=True)

    if clf.dataset_error:
        st.error(f"❌ Model Error: {clf.dataset_error}")
    elif not clf.is_trained:
        st.warning("⚠️ Model has not been trained yet. Click below to initiate training.")
        if st.button("Train Model Now"):
            clf.train()
            st.rerun()
    else:
        eval_res = clf.evaluation_results

        # Metric summary cards
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        with m_col1:
            st.metric("Accuracy", f"{eval_res['accuracy']*100:.1f}%")
        with m_col2:
            st.metric("Macro Precision", f"{eval_res['macro_precision']*100:.1f}%")
        with m_col3:
            st.metric("Macro Recall", f"{eval_res['macro_recall']*100:.1f}%")
        with m_col4:
            st.metric("Macro F1-Score", f"{eval_res['macro_f1']*100:.1f}%")
        with m_col5:
            st.metric("Test Split Size", f"{clf.test_size} / {clf.train_size + clf.test_size}")

        st.markdown("<br>", unsafe_allow_html=True)

        ev_col1, ev_col2 = st.columns(2)

        # Confusion Matrix Heatmap
        with ev_col1:
            st.subheader("Confusion Matrix (Test Set)")
            cm = np.array(eval_res["confusion_matrix"])
            classes = eval_res["classes"]

            fig, ax = plt.subplots(figsize=(6, 5))
            cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
            fig.colorbar(cax)

            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=35, ha="left", fontsize=9)
            ax.set_yticklabels(classes, fontsize=9)
            ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=10)
            ax.set_ylabel("True Label", fontweight="bold")

            # Annotate numbers inside matrix
            for i in range(len(classes)):
                for j in range(len(classes)):
                    val = cm[i, j]
                    ax.text(j, i, str(val), ha="center", va="center",
                            color="white" if val > cm.max() / 2 else "black",
                            fontweight="bold", fontsize=11)

            st.pyplot(fig)
            plt.close(fig)

        # Per-Class Metrics Table
        with ev_col2:
            st.subheader("Per-Category Detailed Metrics")
            per_class_data = []
            for cls_name, metrics in eval_res["per_class"].items():
                per_class_data.append({
                    "Category": cls_name,
                    "Precision": f"{metrics['precision']*100:.1f}%",
                    "Recall": f"{metrics['recall']*100:.1f}%",
                    "F1-Score": f"{metrics['f1_score']*100:.1f}%",
                    "Test Support": metrics["support"]
                })
            st.dataframe(pd.DataFrame(per_class_data), use_container_width=True)

            st.markdown("##### Training Dataset Class Balance")
            dist_df = pd.DataFrame(
                list(eval_res["category_distribution"].items()),
                columns=["Category", "Total Samples"]
            )
            st.bar_chart(dist_df.set_index("Category"), color="#10b981")

        st.divider()

        # Retrain Button
        re_col1, re_col2 = st.columns([3, 1])
        with re_col1:
            st.write("You can update `issues.csv` anytime with a larger corpus and click Retrain to update the pipeline.")
        with re_col2:
            if st.button("🔄 Retrain ML Pipeline", use_container_width=True):
                success = clf.train()
                if success:
                    st.success("Model successfully retrained on current dataset!")
                    st.rerun()
                else:
                    st.error(f"Retraining failed: {clf.dataset_error}")

        st.divider()

        # Known Limitations and Real-World Considerations
        st.subheader("⚠️ Known Limitations & Real-World Machine Learning Considerations")
        st.markdown("""
        When presenting this project in engineering and data science interviews, be prepared to discuss these design trade-offs:
        
        1. **Sample Size & Vocabulary Diversity:**  
           The built-in sample dataset contains 100 labeled records. While it provides a balanced demonstration, a production model typically trains on 10,000+ real repository issues to capture esoteric library names and multi-lingual error traces.
        2. **Strict Test Set Isolation:**  
           We enforce a stratified 75/25 train-test split (`random_state=42`). Metrics shown above are computed *exclusively* on the unseen 25 test examples. We never train and test on the same data.
        3. **Subjective Priority:**  
           Priority recommendation uses rule heuristics based on impact (system downtime, security, financial impact). What is 'High' for one team may be 'Medium' for another depending on team size and SLA agreements. Hence, human review override is always provided.
        4. **Zero Paid API Requirement:**  
           The system runs 100% locally with scikit-learn and SQLite. It has zero cost, zero external API latency, and zero risk of leaking private proprietary code to third parties.
        """)


# PAGE 5: ABOUT PROJECT
elif nav_choice == "ℹ️ About Project":
    st.markdown("""
        <div class="app-header">
            <h1>ℹ️ About AI GitHub Issue Triage Assistant</h1>
            <p>Architecture, methodology, interview guide, and technical documentation</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 🎯 Project Objective
    Software development teams receive high volumes of bug reports, feature requests, questions, and documentation issues.
    Manual sorting, triage, and prioritization is tedious, error-prone, and distracts engineers from coding.
    
    This application assists engineering leads and maintainers by:
    - **Classifying** incoming tickets automatically into Bug, Feature Request, Question, or Documentation Issue using NLP.
    - **Recommending priority** (High, Medium, Low) using transparent, impact-driven rules.
    - **Checking for missing diagnostic information** (stack traces, reproduction steps, version numbers).
    - **Suggesting next troubleshooting steps** for on-call engineers.
    - **Scanning for duplicate tickets** using TF-IDF and Cosine Similarity.
    - **Maintaining an audit trail** in SQLite with search, filters, human overrides, and CSV export.
    """)

    st.divider()

    st.markdown("""
    ### 🏗️ Technical Architecture
    ```
    +-------------------------------------------------------------+
    |                    Streamlit Web Interface                  |
    |  (Dashboard | Analyze Issue | History | Model Eval | About)  |
    +------------------------------+------------------------------+
                                   |
           +-----------------------+-----------------------+
           |                       |                       |
           v                       v                       v
    +--------------+       +--------------+       +------------------+
    | classifier.py|       |  priority.py |       |duplicate_detector|
    |  TF-IDF +    |       |  Rule Engine |       |  Cosine Sim      |
    |  Logistic Reg|       |  & Heuristics|       |  vs SQLite DB    |
    +-------+------+       +-------+------+       +--------+---------+
            |                      |                       |
            +----------------------+-----------------------+
                                   |
                                   v
                        +----------------------+
                        |     database.py      |
                        | SQLite Storage & CRUD|
                        +----------------------+
    ```
    """)

    st.divider()

    st.markdown("""
    ### 🎓 CSE Internship & Placement Interview Guide
    Here are key concepts and questions interviewers frequently ask about this architecture:
    
    ##### Q1: Why TF-IDF and Logistic Regression instead of fine-tuning a Large Language Model (LLM)?
    **Answer:**  
    - **Deterministic & Zero Cost:** Requires no paid API keys (OpenAI/Anthropic) and runs 100% offline.
    - **Data Privacy:** Company internal bug reports and proprietary stack traces never leave the local environment.
    - **Ultra-low Latency:** TF-IDF + Logistic Regression infers in under 5 milliseconds on a single CPU core, compared to 1–3 seconds for remote LLM APIs.
    - **Transparency & Interpretability:** We can directly inspect model coefficients and TF-IDF weights to explain *why* an issue was predicted as a Bug.
    
    ##### Q2: Why use a Stratified Split for train/test?
    **Answer:**  
    In classification problems, a random split can inadvertently allocate an unbalanced number of rare classes into the test set. Stratified splitting preserves the exact percentage distribution of each category (Bug, Feature, Question, Docs) across both train and test partitions.
    
    ##### Q3: How does Duplicate Detection work?
    **Answer:**  
    Incoming issue text is transformed into a TF-IDF vector in the same n-gram feature space as existing database records. We compute pairwise **Cosine Similarity**:
    $$\\text{Cosine Similarity}(A, B) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|}$$
    Values above 0.70 flag a "High Likelihood Duplicate", while matches between 0.40 and 0.69 are flagged as "Moderately Related". Matches are presented as advisory suggestions rather than destructive automated deletions.
    
    ##### Q4: How are SQL injection vulnerabilities prevented?
    **Answer:**  
    Every database query in `database.py` uses SQLite **parameterized queries** (`?` placeholders). Raw user input strings are never concatenated directly into SQL command strings.
    """)
