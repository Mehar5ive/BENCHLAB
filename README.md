# BENCHLAB
### Reproducible & Resource-Aware ML Experiment Benchmarking Platform

BENCHLAB is a machine learning benchmarking platform designed to evaluate, compare, and rank machine learning models using both predictive performance and computational resource consumption.

Instead of evaluating models solely on accuracy, BENCHLAB considers multiple dimensions of model performance, including execution latency, memory consumption, and model size, enabling more informed and resource-aware model selection.

## Key Features

- **Model Benchmarking:** Evaluate multiple machine learning models under a consistent experimental setup.
- **Performance Evaluation:** Assess predictive performance using relevant evaluation metrics.
- **Resource Monitoring:** Measure execution latency, memory consumption, and model size.
- **Experiment Tracking:** Store and organize benchmarking results for comparison.
- **Model Ranking:** Compare models using Balanced Ranking and Pareto-based selection.
- **Reproducibility:** Support structured experiments and consistent evaluation workflows.

## Project Architecture

```text
BENCHLAB/
├── app.py
├── core/
│   ├── data_loader.py
│   ├── evaluator.py
│   ├── model_registry.py
│   ├── preprocessing.py
│   └── resource_monitor.py
│
├── benchmarking/
│   ├── benchmark_runner.py
│   ├── evaluator.py
│   ├── experiment_tracker.py
│   ├── model_registry.py
│   ├── ranking.py
│   ├── reproducibility.py
│   └── resource_monitor.py
│
├── database/
│   └── db_manager.py
│
├── artifacts/
├── datasets/
├── tests/
├── utils/
│
├── test_ranking.py
├── requirements.txt
└── README.md
```

## Technology Stack

- **Language:** Python
- **Application Framework:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Database:** SQLite
- **Visualization:** Matplotlib

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mehar5ive/BENCHLAB.git
cd BENCHLAB
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Launch BENCHLAB using Streamlit:

```bash
streamlit run app.py
```

## Benchmarking Dimensions

| Metric | Purpose |
|---|---|
| Predictive Performance | Evaluates model effectiveness |
| Execution Latency | Measures computational execution time |
| Memory Consumption | Tracks resource utilization |
| Model Size | Evaluates storage requirements |
| Reproducibility | Supports consistent experimental evaluation |

## Model Ranking Methodologies

BENCHLAB incorporates two approaches to model comparison:

**1. Balanced Ranking**

Combines multiple evaluation dimensions to produce a comparative model ranking, balancing predictive performance with resource consumption.

**2. Pareto Ranking**

Identifies non-dominated models across multiple objectives, highlighting trade-offs between predictive performance and computational efficiency.

## Repository

GitHub: https://github.com/mehar5ive/BENCHLAB

## Project Status

Under active development.

---

**BENCHLAB**  
*Reproducible experimentation. Resource-aware evaluation. Informed model selection.*