# Architecture

```mermaid
flowchart LR
    U[User upload: CSV / Excel / JSON] --> A[streamlit_app/app.py]
    A -->|Dynamic ML Analyzer| D[dynamic_ml_analyzer.py]
    A -->|Tabular Data page| T[01_Tabular_Data.py]
    D --> P[detect_problem_type + preprocess_data]
    P --> M[train_and_evaluate_models: 7 sklearn models]
    M --> V[Plotly charts]
    T --> N[Adult Income results from notebook]
```

## Components

- `streamlit_app/app.py`: entry point; the sidebar selects the analysis type.
- `streamlit_app/dynamic_ml_analyzer.py`: `detect_problem_type` (a target with 20 or fewer unique values is classification), `preprocess_data` (median/mode imputation; label or one-hot encoding by cardinality), `get_ml_algorithms` (7 models per task), `train_and_evaluate_models`, and the chart functions.
- `streamlit_app/01_Tabular_Data.py` with `01_Tabular_Data/`: pre-built Adult Income comparison from a notebook.
- `utils/`: shared preprocessing and visualization helpers.
