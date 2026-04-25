# Causal HR Attrition Analysis

> A research prototype applying **causal inference** (DoWhy) to the IBM HR Analytics Employee Attrition dataset, presented through an interactive **Streamlit** dashboard.

---

## Research Gap Addressed

Most HR analytics studies focus on comparing predictive ML models (accuracy, F1, AUC).  
**This prototype moves beyond correlation** by:

- Constructing a **domain-driven Causal DAG** (Directed Acyclic Graph)
- Estimating **Average Treatment Effects (ATE)** via DoWhy's backdoor criterion
- Providing **actionable HR policy recommendations** from causal estimates
- Optionally estimating **Heterogeneous Treatment Effects** (EconML)

---

## Project Structure

```
hr/
├── backend/
│   ├── __init__.py
│   ├── preprocessing.py   # Data loading & preprocessing
│   ├── analysis.py        # EDA visualisations (matplotlib / seaborn)
│   └── causal_model.py    # Causal DAG, DoWhy ATE, EconML HTE
├── dashboard/
│   ├── __init__.py
│   └── app.py             # Streamlit dashboard
├── dataset/
│   └── HR-Employee-Attrition.csv
├── requirements.txt
└── README.md
```

---

## Windows 11 Setup Guide

### 1 — Create a Python virtual environment

```powershell
# Open PowerShell inside the project root (hr/)
cd "C:\Users\ATHARVA\OneDrive\Desktop\hr"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If you get a script execution error, run this first (one-time):
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 2 — Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3 — (Optional) Install EconML for heterogeneous treatment effects

```powershell
pip install econml
```

> EconML can take several minutes to install due to its C++ extensions.

### 4 — Verify the dataset is in place

```
dataset/HR-Employee-Attrition.csv   ← must exist
```

### 5 — Launch the Streamlit Dashboard

```powershell
streamlit run dashboard/app.py
```

The dashboard will open automatically at **http://localhost:8501**

---

## Dashboard Sections

| Tab | Content |
|-----|---------|
| **📊 Overview** | KPI metrics, attrition distribution, top correlations |
| **🔍 EDA** | Income, satisfaction, overtime plots; correlation heatmap |
| **🕸️ Causal Graph** | Interactive DAG visualisation with node categories |
| **⚗️ Treatment Effects** | ATE estimation via DoWhy + optional EconML HTE |
| **💡 Key Insights** | Causal drivers ranked by effect size + HR recommendations |
| **📋 Dataset** | Filtered dataset preview + CSV download |

---

## Causal DAG

Key causal paths encoded:

```
OverTime ──────────────────────────────► Attrition
OverTime → WorkLifeBalance ────────────► Attrition
MonthlyIncome → JobSatisfaction ───────► Attrition
YearsAtCompany → JobLevel → MonthlyIncome
Age → MonthlyIncome
Education → JobLevel → MonthlyIncome
```

---

## Technology Stack

| Layer | Library |
|-------|---------|
| Data | pandas, numpy |
| ML / preprocessing | scikit-learn |
| Causal inference | **DoWhy** |
| HTE (optional) | **EconML** |
| Graph | networkx |
| Visualisation | matplotlib, seaborn |
| Dashboard | **Streamlit** |

---

## Running Individual Backend Modules

```powershell
# Test preprocessing
python -c "from backend.preprocessing import load_data, preprocess_data; df,*_ = preprocess_data(load_data('dataset/HR-Employee-Attrition.csv')); print(df.shape)"

# Test causal model (DAG visualisation only)
python -c "from backend.causal_model import visualize_dag; import matplotlib.pyplot as plt; visualize_dag(); plt.savefig('dag_test.png'); print('DAG saved')"
```

---

## Expected Outputs

- **Causal ATE** for OverTime, JobSatisfaction, WorkLifeBalance
- **DAG visualisation** colour-coded by node type
- **Policy recommendations** (e.g., "Reducing overtime could decrease attrition by X%")
- **Downloadable** insights JSON and filtered CSV from the dashboard
