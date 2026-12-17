"""Streamlit web app for AI Smart Bug Triage & Jira Assistant."""

import pickle
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from duplicate_check import check_duplicate

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bugs.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

st.set_page_config(page_title="AI Smart Bug Triage", page_icon="🐞", layout="centered")
st.title("AI Smart Bug Triage & Jira Assistant")
st.caption("Predicts bug priority & category with ML, checks duplicates, and sends tickets to Jira via n8n.")


@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


if not MODEL_PATH.exists():
    st.error("Model not found! Run `train_model.py` first.")
    st.stop()

bundle = load_bundle()

tab1, tab2 = st.tabs(["Report & Triage Bug", "Data Science Dashboard"])

with tab1:
    bug_text = st.text_area(
        "Describe the bug:",
        placeholder="Example: App crashes when clicking the login button on mobile",
        height=110,
    )

    if st.button("Analyze Bug", type="primary"):
        if not bug_text.strip():
            st.warning("Please enter a bug description first.")
        else:
            priority = bundle["priority_model"].predict([bug_text])[0]
            category = bundle["category_model"].predict([bug_text])[0]
            is_dup, sim_score, closest_bug = check_duplicate(bug_text)

            st.session_state["analysis"] = {
                "bug_text": bug_text.strip(),
                "priority": priority,
                "category": category,
                "is_dup": is_dup,
                "sim_score": sim_score,
                "closest_bug": closest_bug,
            }

    if "analysis" in st.session_state:
        res = st.session_state["analysis"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Priority", res["priority"])
        col2.metric("Predicted Category", res["category"])
        col3.metric("Similarity Score", f"{res['sim_score']:.0%}")

        if res["is_dup"]:
            st.warning(
                f"Possible Duplicate! Closest existing bug: \"{res['closest_bug']}\""
            )
        else:
            st.success("No duplicate found — safe to create a new Jira ticket.")

        st.divider()
        st.subheader("Send to Jira")
        mode = st.radio(
            "Delivery Method",
            ["Via n8n Webhook", "Direct to Jira (if n8n is off)"],
            horizontal=True,
        )
        project_key = st.text_input("Jira Project Key", value="KAN")

        if mode == "Via n8n Webhook":
            webhook_url = st.text_input(
                "n8n Webhook URL",
                value="http://localhost:5678/webhook/0bd9d15e-313f-46d0-8176-5f9d76c0f3cd",
            )
            if st.button("Create Jira Ticket"):
                payload = {
                    "summary": f"[{res['category']}] {res['bug_text'][:80]}",
                    "description": res["bug_text"],
                    "priority": res["priority"],
                    "category": res["category"],
                    "project_key": project_key,
                }
                try:
                    resp = requests.post(webhook_url, json=payload, timeout=10)
                    if resp.ok:
                        st.success("Sent to n8n! Check your Jira board.")
                    else:
                        st.error(f"n8n returned status {resp.status_code}: {resp.text}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach n8n: {exc}")
        else:
            jira_url = st.text_input(
                "Jira Site URL", value="https://kushalshankla78.atlassian.net"
            )
            jira_email = st.text_input(
                "Jira Email", value="kushalshankla78@gmail.com"
            )
            jira_token = st.text_input("Atlassian API Token", type="password")
            if st.button("Create Jira Ticket Directly"):
                if not jira_url or not jira_email or not jira_token:
                    st.warning("Please fill in Jira Site URL, Email, and API Token.")
                else:
                    api_url = f"{jira_url.rstrip('/')}/rest/api/3/issue"
                    jira_payload = {
                        "fields": {
                            "project": {"key": project_key},
                            "summary": f"[{res['category']}] {res['bug_text'][:80]}",
                            "description": {
                                "type": "doc",
                                "version": 1,
                                "content": [
                                    {
                                        "type": "paragraph",
                                        "content": [
                                            {"type": "text", "text": res["bug_text"]}
                                        ],
                                    }
                                ],
                            },
                            "issuetype": {"name": "Task"},
                        }
                    }
                    try:
                        resp = requests.post(
                            api_url,
                            json=jira_payload,
                            auth=(jira_email, jira_token),
                            headers={"Accept": "application/json"},
                            timeout=10,
                        )
                        if resp.status_code in (200, 201):
                            key = resp.json().get("key", "")
                            st.success(f"Created Jira ticket {key}! Check your board.")
                        else:
                            st.error(f"Jira error {resp.status_code}: {resp.text}")
                    except requests.RequestException as exc:
                        st.error(f"Could not reach Jira: {exc}")

with tab2:
    df = pd.read_csv(DATA_PATH)
    m1, m2, m3 = st.columns(3)
    m1.metric("Training Bug Reports", bundle["total_samples"])
    m2.metric("Priority Model Accuracy", f"{bundle['priority_accuracy']:.0%}")
    m3.metric("Category Model Accuracy", f"{bundle['category_accuracy']:.0%}")

    st.subheader("Bugs by Priority")
    st.bar_chart(df["priority"].value_counts())

    st.subheader("Bugs by Category")
    st.bar_chart(df["category"].value_counts())
