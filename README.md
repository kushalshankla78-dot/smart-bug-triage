# AI Smart Bug Triage & Jira Assistant

An end-to-end **AI & Data Science** project that predicts bug **Priority** and **Category** using Machine Learning, detects **Duplicate Bug Reports** using NLP, and automatically creates tickets in **Jira** via **n8n** (or directly via the Jira REST API).

## Features
- **ML Bug Classification:** TF-IDF + Logistic Regression pipelines trained on bug reports to predict Priority (`High`, `Medium`, `Low`) and Category (`Frontend`, `Backend`, `Database`, `Security`).
- **NLP Duplicate Checker:** Uses TF-IDF + Cosine Similarity to warn if a similar bug already exists before creating duplicate Jira tickets.
- **Data Science Dashboard:** Interactive Streamlit charts showing bug distributions and model test accuracy.
- **Automated Jira Ticket Creation:** Sends triaged bugs to an **n8n Webhook -> Jira Software** workflow (with a built-in Direct Jira REST API fallback).

## Tech Stack
- **Python 3.12**, **Pandas**, **Scikit-learn**
- **Streamlit** (Frontend & Dashboard)
- **n8n** (Workflow Automation)
- **Jira Cloud** (Issue Tracking)

## Quick Start (Local)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Project Structure
```text
smart-bug-triage/
├── data/bugs.csv                  # Training dataset of bug reports
├── train_model.py                 # Trains & saves ML models (model.pkl)
├── duplicate_check.py             # TF-IDF cosine-similarity duplicate detector
├── app.py                         # Streamlit web app & DS dashboard
├── n8n-bug-triage-workflow.json   # Importable n8n Webhook -> Jira workflow
├── requirements.txt               # Python dependencies
└── .gitignore
```
