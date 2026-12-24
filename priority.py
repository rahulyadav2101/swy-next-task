"""
priority.py - Context-Aware Priority & Triage Recommendation Engine
===================================================================
Evaluates GitHub issue urgency and business impact using multi-factor heuristics.
Analyzes:
  - System availability, security, data integrity, and blast radius (all users vs minor)
  - Issue category context (Bug vs Feature vs Docs vs Question)
  - Negation handling ("not a crash", "does not affect production")
  - Generates clear, human-readable explanations of all deciding factors.
Also identifies missing information and suggests targeted developer troubleshooting steps.
"""

import re
from typing import Dict, Any, List, Tuple

# Impact Factor Keywords & Patterns
CRITICAL_FACTORS = {
    "Security & Vulnerability": [
        r"\b(cve|sql\s*injection|xss|vulnerability|exploit|security\s*bypass|unauthorized\s*access|credential|leak)\b"
    ],
    "System Crash / Outage": [
        r"\b(crash|segfault|segmentation\s*fault|fatal|unhandled\s*exception|nullpointer|oom|out\s*of\s*memory|kernel\s*panic|deadlock)\b",
        r"\b(service\s*down|system\s*down|site\s*down|outage|unresponsive|infinite\s*(loop|redirect))\b"
    ],
    "Data Loss & Financial Risk": [
        r"\b(data\s*loss|corrupt|data\s*corruption|wipe|overwrit|duplicate\s*charge|payment\s*fail|billing|invoice\s*duplication)\b"
    ],
    "Broad Blast Radius": [
        r"\b(all\s*users|production|entire\s*system|everyone|blocking\s*release|enterprise\s*blocker|p0|blocker)\b"
    ]
}

MODERATE_FACTORS = {
    "Performance Degradation": [
        r"\b(slow|latency|lag|high\s*cpu|memory\s*leak|timeout|timed\s*out|bottleneck|degraded|heavy\s*load)\b"
    ],
    "Broken Workflow": [
        r"\b(cannot\s*(submit|save|load|login|sign|export|delete)|button\s*disabled|sort\s*resets|pagination\s*(broken|nan))\b",
        r"\b(regression|worked\s*in\s*v|sync\s*fail|webhook\s*fail|500\s*error|404\s*not\s*found)\b"
    ],
    "Authentication / Access Friction": [
        r"\b(oauth|session\s*expired|jwt|token|cors|permission\s*denied|forbidden|403)\b"
    ]
}

LOW_FACTORS = {
    "Cosmetic / Visual Glitch": [
        r"\b(typo|misalign|color\s*contrast|spelling|grammar|tooltip|flicker|icon|2px|favicon|padding|margin|dark\s*mode)\b"
    ],
    "Documentation & Guidance": [
        r"\b(doc|documentation|readme|tutorial|guide|sample|changelog|screenshot|example\s*code|broken\s*link)\b"
    ],
    "Questions & General Inquiries": [
        r"\b(how\s*to|how\s*do\s*i|where\s*can|is\s*it\s*possible|recommended\s*way|best\s*practice|clarification)\b"
    ]
}

# Negation phrases that neutralize critical terms
NEGATION_PATTERNS = [
    r"\b(not|never|doesn't|does\s*not|no\s*longer|isn't|is\s*not|without)\s+(a\s+)?(crash|bug|critical|down|data\s*loss|blocker)\b",
    r"\b(avoid|prevent|handle)\s+(crashes|segfault|data\s*loss)\b"
]


def check_negation(text: str) -> bool:
    """Check if the text specifically negates severity (e.g. 'not a crash')."""
    lower = text.lower()
    for pattern in NEGATION_PATTERNS:
        if re.search(pattern, lower):
            return True
    return False


def recommend_priority(
    title: str,
    description: str,
    category: str,
    software_version: str = "",
    steps_to_reproduce: str = ""
) -> Dict[str, Any]:
    """
    Recommend issue priority (High, Medium, Low) based on impact and urgency rules.
    Returns:
        - priority: "High" | "Medium" | "Low"
        - score: int (-5 to +10)
        - explanation: List[str] of reasons
        - detected_factors: Dict of matched factor categories
    """
    combined_text = f"{title} {description}".lower()
    has_negation = check_negation(combined_text)

    score = 0
    reasons: List[str] = []
    detected_factors: Dict[str, List[str]] = {
        "critical": [],
        "moderate": [],
        "low": []
    }

    # 1. Base score by category
    if category == "Bug":
        score += 2
        reasons.append("Base category 'Bug': software defects are prioritized above general queries.")
    elif category == "Feature Request":
        score += 1
        reasons.append("Base category 'Feature Request': enhancements default to standard scheduling.")
    elif category == "Question":
        score += 0
        reasons.append("Base category 'Question': informational queries default to standard priority.")
    elif category == "Documentation Issue":
        score += 0
        reasons.append("Base category 'Documentation Issue': docs fixes typically have non-blocking priority.")

    # 2. Critical Impact Analysis
    for factor_name, patterns in CRITICAL_FACTORS.items():
        for pattern in patterns:
            matches = re.findall(pattern, combined_text)
            if matches and not (has_negation and factor_name == "System Crash / Outage"):
                score += 4
                detected_factors["critical"].append(factor_name)
                reasons.append(f"Critical factor detected ({factor_name}): potential severe impact or broad blast radius.")
                break

    # 3. Moderate Impact Analysis
    for factor_name, patterns in MODERATE_FACTORS.items():
        for pattern in patterns:
            matches = re.findall(pattern, combined_text)
            if matches:
                score += 2
                detected_factors["moderate"].append(factor_name)
                reasons.append(f"Moderate factor detected ({factor_name}): functional disruption or performance penalty.")
                break

    # 4. Low Impact / Cosmetic Analysis
    for factor_name, patterns in LOW_FACTORS.items():
        for pattern in patterns:
            matches = re.findall(pattern, combined_text)
            if matches:
                score -= 2
                detected_factors["low"].append(factor_name)
                reasons.append(f"Low-impact factor detected ({factor_name}): visual, cosmetic, or documentation polish.")
                break

    # 5. Production / Release Context Bonus
    if re.search(r"\b(production|prod|live|outage|all\s*customers|all\s*users)\b", combined_text):
        score += 3
        reasons.append("Production scope detected: issue explicitly affects live production environments.")

    if re.search(r"\b(enterprise|security\s*advisory|zero-day|p0)\b", combined_text):
        score += 4
        reasons.append("High-stakes enterprise or security trigger identified.")

    # 6. Final Priority Determination
    if score >= 4:
        priority = "High"
        summary = "Recommended as HIGH priority due to critical severity, broad user impact, or security/data integrity risk."
    elif score >= 1:
        priority = "Medium"
        summary = "Recommended as MEDIUM priority due to functional impairment, standard feature requirement, or moderate disruption."
    else:
        priority = "Low"
        summary = "Recommended as LOW priority due to cosmetic nature, minor visual glitch, or general inquiry."

    # Guarantee transparent disclaimer
    disclaimer = "Priority is an automated recommendation based on impact rules. Maintainers should review and adjust based on team capacity and roadmap."

    return {
        "priority": priority,
        "score": score,
        "summary": summary,
        "reasons": reasons,
        "detected_factors": detected_factors,
        "disclaimer": disclaimer
    }


def identify_missing_information(
    title: str,
    description: str,
    category: str,
    software_version: str = "",
    steps_to_reproduce: str = "",
    expected_behavior: str = "",
    actual_behavior: str = ""
) -> List[str]:
    """
    Inspect issue submission fields and description content to highlight missing details
    that developers will need to diagnose or implement the ticket.
    """
    missing: List[str] = []
    combined = f"{title} {description}".lower()

    # 1. Software / Environment Version
    version_mentioned = bool(
        software_version.strip() or
        re.search(r"\bv?\d+\.\d+(\.\d+)?\b", combined) or
        "version" in combined
    )
    if not version_mentioned:
        missing.append("Software / Release Version (e.g., v2.3.1, commit hash, or environment).")

    # 2. Reproduction Steps (crucial for Bugs)
    if category == "Bug":
        repro_mentioned = bool(
            steps_to_reproduce.strip() or
            "step" in combined or
            re.search(r"\b(1\.|2\.|first|then|after|when i)\b", combined)
        )
        if not repro_mentioned:
            missing.append("Step-by-step instructions to reproduce the bug.")

        # 3. Expected vs Actual Behavior
        if not expected_behavior.strip() and not re.search(r"\bexpected\b", combined):
            missing.append("Expected behavior: What did you expect to happen?")
        if not actual_behavior.strip() and not re.search(r"\bactual|instead|happened\b", combined):
            missing.append("Actual behavior: What actually happened instead?")

        # 4. Logs / Stack Traces for crashes
        if re.search(r"\b(crash|exception|error|500|traceback|panic)\b", combined):
            if not re.search(r"\b(traceback|stack\s*trace|line\s*\d+|log|error:\s*)\b", combined):
                missing.append("Server/browser logs or full error stack trace.")

        # 5. OS / Browser Environment
        if re.search(r"\b(ui|button|safari|chrome|firefox|mobile|screen|layout|render)\b", combined):
            if not re.search(r"\b(chrome|safari|firefox|edge|ios|android|windows|macos|linux|ubuntu)\b", combined):
                missing.append("Browser name/version or Operating System details.")

    # Missing details for Feature Requests
    elif category == "Feature Request":
        if not re.search(r"\b(use\s*case|benefit|because|problem|user\s*story)\b", combined):
            missing.append("Business use case or justification: Why is this feature needed?")

    # Missing details for Documentation Issues
    elif category == "Documentation Issue":
        if not re.search(r"\b(link|url|page|section|path|file|\.md)\b", combined):
            missing.append("Specific page URL, section header, or file path containing the issue.")

    return missing


def suggest_troubleshooting_steps(
    category: str,
    priority: str,
    title: str,
    description: str
) -> List[str]:
    """
    Generate targeted developer triage and troubleshooting recommendations based
    on the issue's domain and severity.
    """
    steps: List[str] = []
    text = f"{title} {description}".lower()

    if category == "Bug":
        if re.search(r"\b(crash|nullpointer|exception|segfault)\b", text):
            steps.append("Search application logs for the exact stack trace and commit ID at the time of the event.")
            steps.append("Check if any recent PR or library dependency upgrade modified the affected code path.")
            steps.append("Attempt local reproduction using a minimal automated unit/integration test.")
        elif re.search(r"\b(db|database|pool|postgres|mysql|sqlite|connection)\b", text):
            steps.append("Inspect active database connection pool metrics and verify max_connections limit.")
            steps.append("Check query execution latency logs for slow table scans or missing indexes.")
            steps.append("Verify database health, connection timeouts, and network reachability between services.")
        elif re.search(r"\b(auth|login|oauth|token|jwt|session|cors)\b", text):
            steps.append("Verify OAuth client ID, redirect URIs, and scopes in the third-party developer console.")
            steps.append("Check token expiration, clock-skew allowances, and CORS allowed origins headers.")
        elif re.search(r"\b(ui|css|overlap|responsive|safari|firefox|mobile)\b", text):
            steps.append("Reproduce across target browsers and test viewport breakpoints (mobile 375px, tablet 768px).")
            steps.append("Inspect DOM element z-index hierarchy and CSS flexbox/grid layout constraints.")
        else:
            steps.append("Review error logs and verify reproducible test case in local development environment.")
            steps.append("Check git history for recent changes to the affected module.")

    elif category == "Feature Request":
        steps.append("Validate request alignment with the product roadmap and architectural vision.")
        steps.append("Assess implementation complexity, API backward compatibility, and required database schema changes.")
        steps.append("Identify existing open-source libraries or standards (e.g. OAuth, i18n, Webhooks) that can be adopted.")

    elif category == "Documentation Issue":
        steps.append("Locate the exact source markdown or docstring in the repository repository.")
        steps.append("Verify the correct syntax, updated parameter names, or active hyperlinks.")
        steps.append("Submit a quick patch PR and verify doc build in CI/CD pipeline.")

    elif category == "Question":
        steps.append("Check existing FAQ, Wiki, and Architecture documentation for existing answers.")
        steps.append("Provide a concise code snippet or configuration example answering the inquiry.")
        steps.append("Consider updating public documentation if this question is frequently asked by new users.")

    if priority == "High":
        steps.insert(0, "[CRITICAL] Notify team on-call channel and check if a hotfix or rollback is warranted.")

    return steps
