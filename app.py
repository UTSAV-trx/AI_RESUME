
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

DATASET_PATH = Path(__file__).parent / "job_roles_dataset.csv"

SAMPLE_RESUMES = {
    "AI / ML Engineer (Sample)": """Aarav Patel
Email: aarav.patel@example.com | Phone: +91-9876543210 | GitHub: github.com/aarav-ml | LinkedIn: linkedin.com/in/aaravpatel

SUMMARY
Computer Science graduate passionate about Machine Learning, NLP, and Generative AI systems. Built end-to-end predictive models and LLM-powered web applications.

EDUCATION
B.Tech in Computer Science and Engineering (AI & ML) - 2022 to 2026 | CGPA: 8.7/10

TECHNICAL SKILLS
Languages: Python, SQL
ML & DL: Scikit-learn, PyTorch, TensorFlow, HuggingFace, LangChain, NLP, RAG, LLM
Data & Viz: Pandas, NumPy, Matplotlib, Seaborn, Plotly
Tools: Streamlit, FastAPI, Docker, Git, FAISS

EXPERIENCE & PROJECTS
1. AI Document Q&A System (RAG Pipeline)
- Developed a retrieval-augmented generation chatbot using Python, LangChain, FAISS vector database, and HuggingFace embeddings.
- Improved answer relevance by 32% through chunking optimization and prompt engineering.

2. Customer Churn Prediction Web App
- Built and trained a Scikit-learn classification pipeline on 7,000+ customer records achieving 89% accuracy.
- Deployed an interactive Streamlit dashboard with Plotly charts for business stakeholders.

CERTIFICATIONS
- Machine Learning Specialization (Coursera)
- Generative AI with Large Language Models""",
    "Full Stack Developer (Sample)": """Priya Sharma
Email: priya.sharma@example.com | Phone: +91-9123456789 | GitHub: github.com/priya-dev

PROFESSIONAL SUMMARY
Full Stack Web Developer experienced in designing responsive React frontends, REST APIs with Node.js, and scalable PostgreSQL and MongoDB databases.

EDUCATION
B.E. in Information Technology - 2021 to 2025 | CPI: 8.4/10

SKILLS
Frontend: HTML, CSS, JavaScript, TypeScript, React, Next.js, Tailwind CSS, Redux
Backend: Node.js, Express, REST API, JWT
Databases & DevOps: PostgreSQL, MongoDB, SQL, Docker, Git

PROJECTS
1. Smart Campus E-Commerce Platform
- Architected a full-stack web store using React, TypeScript, Node.js, Express, and MongoDB serving 500+ test users.
- Implemented JWT authentication, role-based access control, and optimized API response time by 40%.

2. TaskFlow Team Collaboration App
- Designed responsive UI components with Tailwind CSS and integrated PostgreSQL via RESTful APIs.
- Containerized services using Docker for consistent local and cloud deployment.""",
    "Data Analyst (Sample)": """Rohan Mehta
Email: rohan.mehta@example.com | Phone: +91-9988776655 | LinkedIn: linkedin.com/in/rohanmehta

CAREER OBJECTIVE
Detail-oriented Data Analyst skilled in SQL, Python, Excel, Power BI, and Tableau for transforming raw datasets into actionable business intelligence dashboards.

EDUCATION
B.Sc in Data Science & Analytics - 2022 to 2025 | 85%

SKILLS
Analytics & BI: SQL, Excel, Power BI, Tableau, KPI Reporting, Dashboards
Programming: Python, Pandas, NumPy, Matplotlib, Seaborn, Statistics, Data Cleaning, ETL

PROJECTS & INTERNSHIP
1. Retail Sales & Customer Cohort Dashboard (Internship)
- Cleaned and analyzed 50,000+ e-commerce transactions using SQL and Python Pandas.
- Built interactive Power BI and Tableau dashboards tracking monthly revenue, churn, and retention KPIs, reducing manual reporting time by 60%.

2. Supply Chain Bottleneck Analysis
- Automated weekly Excel pivot tables and ETL data quality checks using Python scripts.""",
    "Cybersecurity Analyst (Sample)": """Neha Verma
Email: neha.verma@example.com | Phone: +91-9012345678 | GitHub: github.com/neha-sec

SUMMARY
Cybersecurity enthusiast focused on network security, vulnerability assessment, SIEM monitoring, and web application penetration testing.

EDUCATION
B.Tech in Cybersecurity & Forensics - 2022 to 2026

TECHNICAL SKILLS
Security Tools: Wireshark, Nmap, Burp Suite, Splunk, SIEM, Firewalls
Domains: Network Security, Penetration Testing, Vulnerability Assessment, OWASP, Incident Response, SOC
OS & Scripting: Linux, Python, Cryptography, IAM

PROJECTS
1. Automated Web Vulnerability Scanner
- Created a Python tool to detect OWASP Top 10 security flaws and misconfigured headers across local test apps.
2. Home Lab SOC & SIEM Monitoring
- Configured Linux firewall rules and Splunk SIEM alerts to analyze packet captures with Wireshark and detect brute-force attempts.""",
}

ACTION_VERBS = {
    "achieved", "architected", "automated", "built", "collaborated", "created",
    "deployed", "designed", "developed", "engineered", "evaluated", "implemented",
    "improved", "integrated", "launched", "led", "managed", "optimized",
    "performed", "predicted", "reduced", "researched", "scaled", "streamlined",
    "trained", "transformed",
}


@dataclass
class ModelArtifacts:
    df: pd.DataFrame
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    role_profiles: dict[str, dict]
    role_names: list[str]
    role_tfidf_matrix: np.ndarray
    all_skills: list[str]
    test_accuracy: float
    cv_accuracy: float
    class_report_df: pd.DataFrame


def _parse_skills(skill_str: str) -> list[str]:
    return [s.strip().lower() for s in str(skill_str).split(",") if s.strip()]


@st.cache_data
def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["combined_text"] = (
        df["required_skills"].fillna("")
        + " "
        + df["preferred_skills"].fillna("")
        + " "
        + df["job_description"].fillna("")
    )
    return df


@st.cache_resource
def train_ml_pipeline(df: pd.DataFrame) -> ModelArtifacts:
    X = df["combined_text"]
    y = df["job_role"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=2500,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X_train_vec, y_train)

    y_pred = classifier.predict(X_test_vec)
    test_acc = float(accuracy_score(y_test, y_pred))

    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_rows = []
    for label, metrics in report_dict.items():
        if isinstance(metrics, dict) and label not in ("macro avg", "weighted avg"):
            report_rows.append(
                {
                    "Job Role": label,
                    "Precision": round(metrics["precision"], 3),
                    "Recall": round(metrics["recall"], 3),
                    "F1-Score": round(metrics["f1-score"], 3),
                    "Support": int(metrics["support"]),
                }
            )
    class_report_df = pd.DataFrame(report_rows)

   
    full_vec = vectorizer.fit_transform(X)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        LogisticRegression(max_iter=1000, random_state=42),
        full_vec,
        y,
        cv=skf,
    )
    cv_acc = float(np.mean(cv_scores))

   
    classifier.fit(full_vec, y)

    
    role_profiles: dict[str, dict] = {}
    all_skills_set: set[str] = set()
    role_docs: list[str] = []
    role_names: list[str] = sorted(df["job_role"].unique().tolist())

    for role in role_names:
        sub = df[df["job_role"] == role]
        req_counts: dict[str, int] = {}
        pref_counts: dict[str, int] = {}
        for s in sub["required_skills"]:
            for sk in _parse_skills(s):
                req_counts[sk] = req_counts.get(sk, 0) + 1
                all_skills_set.add(sk)
        for s in sub["preferred_skills"]:
            for sk in _parse_skills(s):
                pref_counts[sk] = pref_counts.get(sk, 0) + 1
                all_skills_set.add(sk)

        core_skills = [k for k, _ in sorted(req_counts.items(), key=lambda x: -x[1])]
        pref_skills = [
            k for k, _ in sorted(pref_counts.items(), key=lambda x: -x[1]) if k not in core_skills
        ]
        role_profiles[role] = {
            "category": sub["category"].mode().iloc[0],
            "avg_salary_lpa": round(float(sub["avg_salary_lpa"].mean()), 1),
            "education": sub["education_required"].mode().iloc[0],
            "core_skills": core_skills,
            "preferred_skills": pref_skills,
        }
        role_docs.append(" ".join(sub["combined_text"].tolist()))

    role_tfidf_matrix = vectorizer.transform(role_docs)

    return ModelArtifacts(
        df=df,
        vectorizer=vectorizer,
        classifier=classifier,
        role_profiles=role_profiles,
        role_names=role_names,
        role_tfidf_matrix=role_tfidf_matrix,
        all_skills=sorted(all_skills_set),
        test_accuracy=test_acc,
        cv_accuracy=cv_acc,
        class_report_df=class_report_df,
    )


def extract_text_from_upload(uploaded_file) -> str:
    file_bytes = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return file_bytes.decode("utf-8", errors="ignore").strip()


def extract_skills(resume_text: str, known_skills: list[str]) -> list[str]:
    text_lower = resume_text.lower()
    found = []
    for skill in known_skills:
        escaped = re.escape(skill)
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


def recommend_jobs(
    resume_text: str,
    extracted_skills: list[str],
    artifacts: ModelArtifacts,
    top_k: int = 5,
) -> pd.DataFrame:
    resume_vec = artifacts.vectorizer.transform([resume_text])

   
    probs = artifacts.classifier.predict_proba(resume_vec)[0]
    max_prob = float(np.max(probs)) if len(probs) else 1.0
    prob_map = dict(zip(artifacts.classifier.classes_, probs))

    
    cos_sims = cosine_similarity(resume_vec, artifacts.role_tfidf_matrix)[0]
    sim_map = dict(zip(artifacts.role_names, cos_sims))

    extracted_set = set(extracted_skills)
    rows = []
    for role in artifacts.role_names:
        profile = artifacts.role_profiles[role]
        core = profile["core_skills"]
        pref = profile["preferred_skills"]

        matched_core = [s for s in core if s in extracted_set]
        matched_pref = [s for s in pref if s in extracted_set]
        missing_core = [s for s in core if s not in extracted_set]
        missing_pref = [s for s in pref if s not in extracted_set]

        core_ratio = len(matched_core) / max(len(core), 1)
        pref_ratio = len(matched_pref) / max(len(pref), 1)
        skill_score = 0.75 * core_ratio + 0.25 * pref_ratio

        ml_prob = prob_map.get(role, 0.0)
        rel_ml_score = ml_prob / max(max_prob, 1e-6)
        cos_score = sim_map.get(role, 0.0)

        
        hybrid_raw = (0.50 * skill_score) + (0.30 * rel_ml_score) + (0.20 * min(cos_score * 2.2, 1.0))
        match_pct = round(min(max(hybrid_raw * 100, 5.0), 99.0), 1)

        rows.append(
            {
                "Job Role": role,
                "Category": profile["category"],
                "Match (%)": match_pct,
                "ML Confidence (%)": round(ml_prob * 100, 1),
                "Skill Match (%)": round(skill_score * 100, 1),
                "Avg Salary (LPA)": profile["avg_salary_lpa"],
                "Matched Core Skills": matched_core,
                "Missing Core Skills": missing_core,
                "Missing Preferred Skills": missing_pref,
                "Education": profile["education"],
            }
        )

    rec_df = pd.DataFrame(rows).sort_values(by="Match (%)", ascending=False).reset_index(drop=True)
    return rec_df.head(top_k)


def compute_ats_score(
    resume_text: str,
    extracted_skills: list[str],
    top_role_row: pd.Series,
) -> tuple[int, dict[str, tuple[int, int]], list[str]]:
    text_lower = resume_text.lower()
    words = re.findall(r"\b\w+\b", resume_text)
    word_count = len(words)
    tips: list[str] = []

    
    contact_pts = 0
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text):
        contact_pts += 6
    else:
        tips.append("Add a professional email address in your header.")
    if re.search(r"(\+?\d[\d\s\-]{8,14}\d)", resume_text):
        contact_pts += 5
    else:
        tips.append("Include a valid phone number for recruiter contact.")
    if any(k in text_lower for k in ("linkedin", "github", "portfolio")):
        contact_pts += 4
    else:
        tips.append("Add your GitHub or LinkedIn profile link.")

   
    section_groups = {
        "Education": ("education", "b.tech", "b.e", "b.sc", "m.tech", "bca", "mca", "degree", "cgpa"),
        "Experience / Projects": ("experience", "project", "internship", "work history"),
        "Skills": ("skills", "technical skills", "technologies", "tools"),
        "Summary / Objective": ("summary", "objective", "profile", "about"),
    }
    section_pts = 0
    missing_sections = []
    for sec_name, keywords in section_groups.items():
        if any(kw in text_lower for kw in keywords):
            section_pts += 5
        else:
            missing_sections.append(sec_name)
    if missing_sections:
        tips.append(f"Include clear section headings for: {', '.join(missing_sections)}.")

   
    verb_hits = sum(1 for v in ACTION_VERBS if re.search(rf"\b{v}\b", text_lower))
    metric_hits = len(re.findall(r"\b\d+(?:\.\d+)?%|\b\d+\+", resume_text))
    impact_pts = min(verb_hits * 2, 12) + min(metric_hits * 3, 8)
    if metric_hits < 2:
        tips.append("Quantify achievements with numbers or percentages (e.g., 'Improved accuracy by 18%').")
    if verb_hits < 4:
        tips.append("Use strong action verbs like Built, Developed, Optimized, Deployed, or Automated.")

    
    if 180 <= word_count <= 950:
        length_pts = 15
    elif 90 <= word_count < 180 or 950 < word_count <= 1300:
        length_pts = 10
        tips.append("Aim for an ideal resume length of 250-750 words for 1-2 pages.")
    else:
        length_pts = 5
        tips.append("Your resume text looks too brief or too lengthy; target 250-750 words.")

    
    core_matched = len(top_role_row["Matched Core Skills"])
    core_total = core_matched + len(top_role_row["Missing Core Skills"])
    skill_ratio = core_matched / max(core_total, 1)
    skill_pts = round(min(skill_ratio * 30 + min(len(extracted_skills), 6) * 0.5, 30))
    if top_role_row["Missing Core Skills"]:
        top_missing = ", ".join(top_role_row["Missing Core Skills"][:4])
        tips.append(f"Consider learning or highlighting core skills for {top_role_row['Job Role']}: {top_missing}.")

    total_score = int(min(contact_pts + section_pts + impact_pts + length_pts + skill_pts, 100))
    breakdown = {
        "Contact & Links": (contact_pts, 15),
        "Resume Sections": (section_pts, 20),
        "Action Verbs & Metrics": (impact_pts, 20),
        "Length & Clarity": (length_pts, 15),
        "Role Skill Alignment": (skill_pts, 30),
    }
    return total_score, breakdown, tips


def render_skill_pills(skills: list[str], style: str = "matched") -> str:
    if not skills:
        return "<span style='color:#64748b;font-size:0.9rem;'>None</span>"
    colors = {
        "matched": ("#dcfce7", "#166534", "#86efac"),
        "missing": ("#fee2e2", "#991b1b", "#fca5a5"),
        "preferred": ("#fef3c7", "#92400e", "#fcd34d"),
    }
    bg, fg, border = colors[style]
    pills = [
        f"<span style='display:inline-block;background:{bg};color:{fg};border:1px solid {border};"
        f"padding:3px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;margin:3px 4px 3px 0;'>"
        f"{sk.title()}</span>"
        for sk in skills
    ]
    return "".join(pills)


def main() -> None:
    st.set_page_config(
        page_title="AI Resume Analyzer & Job Recommender",
        page_icon="📄",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.2rem;
        }
        .hero-box h1 { margin: 0; font-size: 1.85rem; color: #ffffff; }
        .hero-box p { margin: 0.35rem 0 0 0; color: #cbd5e1; font-size: 0.98rem; }
        .metric-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-box">
            <h1>📄 AI Resume Analyzer & Job Recommendation System</h1>
            <p>NLP-powered ATS Resume Scorer, Machine Learning Job Role Matcher, and Skill Gap Advisor</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not DATASET_PATH.exists():
        st.error(f"Dataset not found at `{DATASET_PATH}`. Please make sure `job_roles_dataset.csv` is in the project folder.")
        return

    df = load_dataset()
    artifacts = train_ml_pipeline(df)

    tab_analyze, tab_insights, tab_about = st.tabs(
        ["🔍 Resume Analyzer & Job Match", "📊 Dataset & Model Insights", "ℹ️ Architecture & Guide"]
    )

    with tab_analyze:
        col_left, col_right = st.columns([1.05, 1.35], gap="large")

        with col_left:
            st.subheader("1. Provide Your Resume")
            input_mode = st.radio(
                "Choose input method:",
                ["Load Sample Resume", "Upload PDF / TXT File", "Paste Resume Text"],
                horizontal=True,
            )

            resume_text = ""
            if input_mode == "Load Sample Resume":
                selected_sample = st.selectbox("Select a sample candidate profile:", list(SAMPLE_RESUMES.keys()))
                resume_text = st.text_area(
                    "Resume Preview (editable):",
                    value=SAMPLE_RESUMES[selected_sample],
                    height=330,
                )
            elif input_mode == "Upload PDF / TXT File":
                uploaded = st.file_uploader("Upload Resume (.pdf or .txt)", type=["pdf", "txt"])
                if uploaded is not None:
                    resume_text = extract_text_from_upload(uploaded)
                    st.success(f"Loaded `{uploaded.name}` ({len(resume_text.split())} words extracted).")
                    with st.expander("Preview extracted resume text"):
                        st.text(resume_text[:2500])
            else:
                resume_text = st.text_area(
                    "Paste your complete resume text here:",
                    height=330,
                    placeholder="Paste your Education, Skills, Experience, and Projects...",
                )

            analyze_clicked = st.button("🚀 Analyze Resume & Recommend Jobs", type="primary", width="stretch")

        with col_right:
            st.subheader("2. AI Analysis & Recommendations")

            if not resume_text.strip():
                st.info("Upload a resume, paste text, or pick a sample resume on the left to view your ATS score and job recommendations.")
            else:
                if analyze_clicked or input_mode == "Load Sample Resume" or resume_text.strip():
                    extracted_skills = extract_skills(resume_text, artifacts.all_skills)
                    top_jobs_df = recommend_jobs(resume_text, extracted_skills, artifacts, top_k=5)
                    top_role = top_jobs_df.iloc[0]
                    ats_score, breakdown, tips = compute_ats_score(resume_text, extracted_skills, top_role)

                   
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("ATS Resume Score", f"{ats_score} / 100")
                    k2.metric("Best Job Match", top_role["Job Role"])
                    k3.metric("Top Match %", f"{top_role['Match (%)']}%")
                    k4.metric("Skills Detected", f"{len(extracted_skills)}")

                   
                    g_col, b_col = st.columns([0.95, 1.25])
                    with g_col:
                        gauge_fig = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=ats_score,
                                title={"text": "ATS Compatibility Score", "font": {"size": 15}},
                                gauge={
                                    "axis": {"range": [0, 100]},
                                    "bar": {"color": "#1d4ed8"},
                                    "steps": [
                                        {"range": [0, 50], "color": "#fee2e2"},
                                        {"range": [50, 75], "color": "#fef3c7"},
                                        {"range": [75, 100], "color": "#dcfce7"},
                                    ],
                                },
                            )
                        )
                        gauge_fig.update_layout(height=250, margin=dict(l=15, r=15, t=45, b=10))
                        st.plotly_chart(gauge_fig, width="stretch")

                    with b_col:
                        bar_fig = px.bar(
                            top_jobs_df.sort_values("Match (%)"),
                            x="Match (%)",
                            y="Job Role",
                            orientation="h",
                            text="Match (%)",
                            color="Match (%)",
                            color_continuous_scale="Blues",
                            title="Top 5 Recommended Job Roles",
                        )
                        bar_fig.update_traces(texttemplate="%{text}%", textposition="outside")
                        bar_fig.update_layout(
                            height=250,
                            margin=dict(l=10, r=25, t=40, b=10),
                            coloraxis_showscale=False,
                            xaxis_range=[0, 112],
                            yaxis_title="",
                        )
                        st.plotly_chart(bar_fig, width="stretch")

                    
                    st.markdown("#### 🎯 Top 5 Job Recommendations")
                    display_cols = [
                        "Job Role",
                        "Category",
                        "Match (%)",
                        "Skill Match (%)",
                        "ML Confidence (%)",
                        "Avg Salary (LPA)",
                    ]
                    st.dataframe(top_jobs_df[display_cols], width="stretch", hide_index=True)

                    
                    st.markdown("#### 🧩 Skill Gap & ATS Breakdown")
                    target_role_name = st.selectbox(
                        "Inspect skill gap for recommended role:",
                        top_jobs_df["Job Role"].tolist(),
                    )
                    target_row = top_jobs_df[top_jobs_df["Job Role"] == target_role_name].iloc[0]

                    s1, s2 = st.columns(2)
                    with s1:
                        st.markdown(f"**✅ Matched Core Skills ({len(target_row['Matched Core Skills'])})**")
                        st.markdown(render_skill_pills(target_row["Matched Core Skills"], "matched"), unsafe_allow_html=True)
                        st.markdown(f"**📌 All Skills Extracted From Resume ({len(extracted_skills)})**")
                        st.markdown(render_skill_pills(extracted_skills, "matched"), unsafe_allow_html=True)
                    with s2:
                        st.markdown(f"**❌ Missing Core Skills ({len(target_row['Missing Core Skills'])})**")
                        st.markdown(render_skill_pills(target_row["Missing Core Skills"], "missing"), unsafe_allow_html=True)
                        st.markdown(f"**💡 Recommended Bonus Skills ({len(target_row['Missing Preferred Skills'][:6])})**")
                        st.markdown(
                            render_skill_pills(target_row["Missing Preferred Skills"][:6], "preferred"),
                            unsafe_allow_html=True,
                        )

                   
                    with st.expander("📋 Detailed ATS Score Breakdown & Improvement Tips", expanded=True):
                        b_rows = [
                            {"Criteria": k, "Points Earned": v[0], "Max Points": v[1]}
                            for k, v in breakdown.items()
                        ]
                        st.dataframe(pd.DataFrame(b_rows), width="stretch", hide_index=True)
                        if tips:
                            st.markdown("**Actionable Recommendations:**")
                            for tip in tips:
                                st.write(f"- {tip}")
                        else:
                            st.success("Great job! Your resume covers all major ATS checkpoints cleanly.")

                    
                    export_payload = {
                        "ats_score": ats_score,
                        "detected_skills": extracted_skills,
                        "top_recommendations": top_jobs_df[display_cols].to_dict(orient="records"),
                        "skill_gap_target": target_role_name,
                        "missing_core_skills": target_row["Missing Core Skills"],
                        "improvement_tips": tips,
                    }
                    st.download_button(
                        "⬇️ Download Analysis Report (JSON)",
                        data=json.dumps(export_payload, indent=2),
                        file_name="resume_analysis_report.json",
                        mime="application/json",
                    )

    with tab_insights:
        st.subheader("📊 Dataset Overview & ML Model Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Job Records", len(df))
        m2.metric("Unique Job Roles", df["job_role"].nunique())
        m3.metric("Test Split Accuracy", f"{artifacts.test_accuracy * 100:.1f}%")
        m4.metric("5-Fold CV Accuracy", f"{artifacts.cv_accuracy * 100:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            cat_counts = df.groupby("category")["job_role"].count().reset_index(name="Records")
            fig_cat = px.bar(
                cat_counts,
                x="category",
                y="Records",
                color="category",
                title="Job Records by Domain Category",
            )
            fig_cat.update_layout(showlegend=False, xaxis_title="", height=340)
            st.plotly_chart(fig_cat, width="stretch")

        with c2:
            sal_df = (
                df.groupby("job_role")["avg_salary_lpa"]
                .mean()
                .round(1)
                .reset_index()
                .sort_values("avg_salary_lpa")
            )
            fig_sal = px.bar(
                sal_df,
                x="avg_salary_lpa",
                y="job_role",
                orientation="h",
                color="avg_salary_lpa",
                color_continuous_scale="Teal",
                title="Average Salary (LPA) Across Job Roles",
            )
            fig_sal.update_layout(coloraxis_showscale=False, yaxis_title="", height=340)
            st.plotly_chart(fig_sal, width="stretch")

        st.markdown("#### 🧠 Scikit-learn Model Classification Report (Hold-out Test Set)")
        st.dataframe(artifacts.class_report_df, width="stretch", hide_index=True)

        st.markdown("#### 🗂️ Sample Rows from `job_roles_dataset.csv`")
        st.dataframe(df.drop(columns=["combined_text"]).head(15), width="stretch", hide_index=True)

    with tab_about:
        st.subheader("ℹ️ Project Architecture & How It Works")
        st.markdown(
           
        )


if __name__ == "__main__":
    main()
