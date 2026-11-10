# 🎯 AlgoArena

<div align="center">

![AlgoArena Logo](images/AlgoArena%20Logo.png)

*The Ultimate Machine Learning Playground for Data Scientists & Enthusiasts*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/sklearn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Available-2496ED.svg?logo=docker&logoColor=white)](https://hub.docker.com/r/harshv777/algoarena)
[![CI/CD](https://github.com/The-Harsh-Vardhan/AlgoArena/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Harsh-Vardhan/AlgoArena/actions)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)](https://github.com/The-Harsh-Vardhan/AlgoArena)
[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Try%20Now-brightgreen.svg)](https://algo-arena.streamlit.app/)
[![GitHub Stars](https://img.shields.io/github/stars/The-Harsh-Vardhan/AlgoArena?style=social)](https://github.com/The-Harsh-Vardhan/AlgoArena/stargazers)

[🚀 Try Live Demo](https://algo-arena.streamlit.app/) • [🐳 Docker](#-docker-quick-start) • [✨ Features](#-features) • [📊 Screenshots](#-demo) • [🛠️ Installation](#️-installation) • [🤝 Contributing](#-contributing)

</div>

---

## 🌟 Overview

AlgoArena is a Streamlit app for comparing classical machine learning algorithms on tabular data. Upload a CSV, Excel or JSON file and it detects whether the task is classification or regression, preprocesses the data, trains several models and charts how they compare. A second page walks through a pre-built comparison of 9 classifiers on the UCI Adult Income dataset.

### What it does

- Detects classification vs regression from the target column and preprocesses automatically (missing values, categorical encoding)
- Trains 7 scikit-learn models per task in the Dynamic Analyzer and compares them side by side
- Shows interactive Plotly charts: metric comparison, radar chart, feature importance, confusion matrices
- Includes a notebook-backed comparison of 9 algorithms on Adult Income (below)
- Ships with a Dockerfile, docker-compose file, pytest suite and a GitHub Actions workflow

### Architecture

```mermaid
flowchart LR
    U[User upload: CSV / Excel / JSON] --> A[streamlit_app/app.py]
    A -->|Dynamic ML Analyzer| D[dynamic_ml_analyzer.py]
    A -->|Tabular Data page| T[01_Tabular_Data.py]
    D --> P[detect_problem_type + preprocess_data]
    P --> M[train_and_evaluate_models: 7 sklearn models]
    M --> V[Plotly charts: comparison, radar, importance, confusion matrices]
    T --> N[Adult Income results from notebook]
    V --> O[Downloadable results]
```

### Results (Adult Income, 9 classifiers)

From `images/Model Performance Table.csv`:

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|---:|
| LightGBM | 0.8735 | 0.7934 | 0.6778 | 0.7311 |
| CatBoost | 0.8735 | 0.7912 | 0.6810 | 0.7320 |
| XGBoost | 0.8684 | 0.7730 | 0.6810 | 0.7241 |
| Random Forest | 0.8543 | 0.7483 | 0.6412 | 0.6906 |
| SVM | 0.8472 | 0.7719 | 0.5641 | 0.6518 |
| KNN | 0.8258 | 0.6768 | 0.5993 | 0.6357 |
| Logistic Regression | 0.8231 | 0.7445 | 0.4608 | 0.5692 |
| Decision Tree | 0.8084 | 0.6225 | 0.6209 | 0.6217 |
| Naive Bayes | 0.7984 | 0.7099 | 0.3471 | 0.4662 |

Docs site: https://the-harsh-vardhan.github.io/AlgoArena/

<div align="center">

### 🎯 **Try AlgoArena Now - No Installation Required!**

[![🚀 Launch Live Demo](https://img.shields.io/badge/🚀%20Launch%20Live%20Demo-Try%20AlgoArena%20Now-brightgreen.svg?style=for-the-badge)](https://algo-arena.streamlit.app/)

</div>

![AlgoArena Home Page](images/AlgoArena%20Home%20Page.png)
*Main Dashboard Interface - Navigate between Dynamic Analyzer and Pre-loaded Analysis*

---

## 🎯 Platform Overview

AlgoArena offers two powerful types of tabular data analysis:

### 🤖 Dynamic ML Analyzer

**Upload any tabular dataset and get instant analysis**

- 📁 **Universal File Support**: CSV, Excel, JSON files
- 🔍 **Smart Problem Detection**: Automatically detects classification vs regression
- 🤖 **Intelligent Preprocessing**: Handles missing values, encoding, scaling
- 📊 **Multiple Algorithms**: 7 scikit-learn models automatically applied (Random Forest, Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree, Gradient Boosting)
- 📈 **Interactive Visualizations**: Performance comparisons and insights
- 📥 **Downloadable Results**: Export your analysis results

![Dynamic ML Analyser](images/Dynamic%20ML%20Analyser.png)
*Dynamic ML Analyzer Interface - Upload datasets and get comprehensive analysis*

### 📊 Tabular Data Analysis

**Pre-loaded Adult Income dataset analysis**

- 🧮 **9 Different ML Algorithms**: From Linear to Ensemble methods
- 🎯 **Feature Importance Analysis**: Understand what drives predictions
- ✅ **Cross-validation Results**: Robust model evaluation
- 📊 **Performance Metrics Comparison**: Comprehensive model comparison

---

## ✨ Features

### 🚀 Core Capabilities

- **🔄 Dynamic Analysis**: Upload any tabular dataset for instant ML analysis
- **🧠 Auto Problem Detection**: Automatically identifies classification vs regression problems
- **🛠️ Smart Preprocessing**: Intelligent handling of missing values, categorical encoding, and feature scaling
- **🤖 Multiple Algorithms**: Comprehensive suite of ML algorithms from classical to advanced
- **📊 Interactive Visualizations**: Rich, interactive charts and plots using Plotly
- **📈 Performance Metrics**: Detailed accuracy, precision, recall, F1-score analysis
- **💾 Export Results**: Download analysis results and visualizations
- **🎯 Real-time Processing**: Instant feedback and results

### 🧮 Supported Algorithms

#### Classification Algorithms
- **Logistic Regression** - Linear probabilistic classifier
- **Random Forest** - Ensemble method with decision trees
- **Support Vector Machine (SVM)** - Kernel-based classifier
- **Gradient Boosting** - Sequential ensemble method
- **XGBoost** - Optimized gradient boosting
- **LightGBM** - Fast gradient boosting framework
- **CatBoost** - Categorical feature boosting

#### Regression Algorithms
- **Linear Regression** - Classic linear approach
- **Random Forest Regressor** - Ensemble regression
- **Support Vector Regression (SVR)** - Kernel-based regression
- **Gradient Boosting Regressor** - Sequential ensemble
- **XGBoost Regressor** - Optimized boosting for regression
- **LightGBM Regressor** - Fast gradient boosting
- **CatBoost Regressor** - Categorical boosting for regression

### 📊 Visualization Features

- **Model Performance Comparison**: Side-by-side algorithm comparison
- **Feature Importance Charts**: Understand which features matter most
- **Confusion Matrices**: Detailed classification performance
- **ROC Curves**: Receiver Operating Characteristic analysis
- **Distribution Plots**: Data distribution visualization
- **Correlation Heatmaps**: Feature relationship analysis

---

## 📊 Demo

### 🎬 Live Application Screenshots

<div align="center">

| Feature | Screenshot |
|---------|------------|
| **Main Dashboard** | ![AlgoArena Home Page](images/AlgoArena%20Home%20Page.png)<br>*Navigate between Dynamic Analyzer and Pre-loaded Analysis* |
| **Dynamic ML Analyzer** | ![Dynamic ML Analyser](images/Dynamic%20ML%20Analyser.png)<br>*Upload datasets and run comprehensive ML analysis* |
| **Adult Dataset Analysis** | ![Adult Dataset Analysis](images/Adult%20Dataset%20Analysis.png)<br>*Pre-loaded analysis with comprehensive model comparison* |
| **Iris Dataset Analysis** | ![Iris Dataset Analysis](images/Iris%20Dataset%20Analysis.png)<br>*Classic machine learning dataset analysis example* |

</div>

### 📈 Performance Visualizations

**Model Accuracy Comparison**
![Model Accuracy Comparison](images/Model%20Accuracy%20Comparison.png)
*Interactive accuracy comparison across different algorithms*

**F1 Score Analysis**
![F1 Score Comparison](images/F1%20Score%20Comparison.png)
*Detailed F1 score comparison for classification models*

**Comprehensive Metrics Overview**
![All Metrics Line Chart](images/All%20Metrics%20Line%20Chart.png)
*Complete performance metrics visualization across all models*

---

## 🎉 Get Started Today!

Transform your data analysis workflow with AlgoArena's Dynamic ML Analyzer. Upload any dataset and get instant, professional ML analysis without writing a single line of code!

<div align="center">

### 🌟 Two Ways to Get Started:

[![🚀 Try Live Demo](https://img.shields.io/badge/🚀%20Try%20Live%20Demo-No%20Installation%20Required-brightgreen.svg?style=for-the-badge)](https://algo-arena.streamlit.app/)
[![💻 Install Locally](https://img.shields.io/badge/💻%20Install%20Locally-Full%20Control-blue.svg?style=for-the-badge)](#️-installation)

</div>

### ⚡ Option 1: Instant Demo (Recommended)

```bash
# Just click the link - no installation needed!
🌐 https://algo-arena.streamlit.app/
```

### ⚡ Option 2: Local Installation

```bash
# One-liner installation and launch
git clone https://github.com/The-Harsh-Vardhan/AlgoArena.git && cd AlgoArena && pip install -r streamlit_app/requirements.txt && streamlit run streamlit_app/app.py
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Quick Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/The-Harsh-Vardhan/AlgoArena.git
   cd AlgoArena
   ```

2. **Install dependencies**
   ```bash
   pip install -r streamlit_app/requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run streamlit_app/app.py
   ```

4. **Open in browser**
   ```
   Navigate to: http://localhost:8501
   ```

### Alternative Setup (Using batch script)

For Windows users, we provide a convenient batch script:

```bash
# Run the batch script for automatic setup
run_dashboard.bat
```

---

## 🐳 Docker Quick Start

**The fastest way to run AlgoArena - no Python installation required!**

### Prerequisites
- Docker Desktop installed ([Download here](https://www.docker.com/products/docker-desktop/))

### Quick Run

```bash
# Pull and run in one command
docker run -p 8501:8501 harshv777/algoarena:latest
```

Then open your browser to: **http://localhost:8501**

### Using Docker Compose

1. **Create a `docker-compose.yml` file** (or use the one in this repo):

```yaml
version: '3.8'
services:
  algoarena:
    image: harshv777/algoarena:latest
    ports:
      - "8501:8501"
    volumes:
      - ./uploads:/app/uploads
      - ./models:/app/models
    restart: unless-stopped
```

2. **Run the container:**

```bash
docker-compose up -d
```

### With Data Persistence

```bash
docker run -p 8501:8501 \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/models:/app/models \
  harshv777/algoarena:latest
```

### Docker Hub

🐳 **Docker Image**: [harshv777/algoarena](https://hub.docker.com/r/harshv777/algoarena)

For the container setup, see the `Dockerfile` and `docker-compose.yml` in the repo root.

---

## 🗂️ Project Structure

```
AlgoArena/
├── streamlit_app/              # Main Streamlit application
│   ├── app.py                  # Main application entry point
│   ├── dynamic_ml_analyzer.py  # Dynamic ML analysis engine
│   ├── 01_Tabular_Data.py      # Pre-loaded dataset analysis
│   └── requirements.txt        # Python dependencies
├── 01_Tabular_Data/            # Tabular analysis notebooks
│   ├── 01_Tabular_Data_algorithms.ipynb
│   ├── Dataset/                # Sample datasets
│   └── tabular/                # Analysis results
├── utils/                      # Utility modules
│   ├── preprocessing.py        # Data preprocessing utilities
│   └── visualization.py       # Visualization utilities
├── images/                     # Documentation images
├── tests/                      # pytest suite (see pytest.ini)
├── docs/                       # GitHub Pages site
├── SETUP.md                    # Detailed setup guide
├── PROJECT_SUMMARY.md          # Project overview
├── DEVELOPER_GUIDE.md          # Developer documentation
├── Dockerfile / docker-compose.yml
├── README.md                   # Main documentation (this file)
└── requirements.txt            # Root dependencies
```

---

## 💡 Usage Examples

### Example 1: Analyzing Custom Dataset

```python
# Upload your CSV file via the web interface
# AlgoArena automatically:
# 1. Detects problem type (classification/regression)
# 2. Preprocesses data (handles missing values, encoding)
# 3. Applies 7+ ML algorithms
# 4. Generates performance comparisons
# 5. Creates interactive visualizations
```

### Example 2: Pre-loaded Analysis

```python
# Navigate to "Tabular Data Analysis"
# Explore the Adult Income dataset with:
# - 9 different algorithms
# - Feature importance analysis
# - Cross-validation results
# - Performance metrics comparison
```

---

## 🎯 Use Cases

### 🎓 For Students & Learners
- **Learn ML Algorithms**: Compare different algorithms on the same dataset
- **Understand Performance Metrics**: See how different metrics behave
- **Explore Feature Importance**: Understand what drives model predictions
- **Practice Data Analysis**: Upload your own datasets for analysis

### 👨‍💼 For Professionals
- **Rapid Prototyping**: Quickly test ML approaches on new datasets
- **Client Demonstrations**: Show ML capabilities without coding
- **Performance Benchmarking**: Compare algorithm performance easily
- **Data Exploration**: Get quick insights into new datasets

### 🏢 For Organizations
- **ML Education**: Train teams on ML concepts and algorithms
- **Proof of Concepts**: Demonstrate ML potential on business data
- **Algorithm Selection**: Compare approaches before full implementation
- **Data Quality Assessment**: Quickly assess dataset ML readiness

---

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help:

### 🚀 Getting Started

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Make your changes**
4. **Commit your changes**
   ```bash
   git commit -m 'Add some amazing feature'
   ```
5. **Push to the branch**
   ```bash
   git push origin feature/amazing-feature
   ```
6. **Open a Pull Request**

### 💡 Contribution Ideas

- **New Algorithms**: Add more ML algorithms
- **Visualizations**: Create new chart types and insights
- **File Formats**: Support for more data formats
- **Performance**: Optimize processing speed
- **Documentation**: Improve docs and examples
- **Testing**: Add unit tests and integration tests

### 📋 Development Guidelines

- Follow PEP 8 style guidelines
- Add docstrings to new functions
- Include unit tests for new features
- Update documentation for new functionality

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🌐 Links & Resources

- **[🚀 Live Demo](https://algo-arena.streamlit.app/)** - Try it online now!
- **[GitHub Repository](https://github.com/The-Harsh-Vardhan/AlgoArena)** - Source code and issues
- **[Docs site](https://the-harsh-vardhan.github.io/AlgoArena/)** - Overview and architecture
- **[Setup Guide](SETUP.md)** - Comprehensive installation guide
- **[Developer Guide](DEVELOPER_GUIDE.md)** - Technical documentation

---

## 🙏 Acknowledgments

- **Streamlit** - For the amazing web app framework
- **scikit-learn** - For comprehensive ML algorithms
- **Plotly** - For interactive visualizations
- **Pandas** - For powerful data manipulation
- **The Open Source Community** - For continuous inspiration

---

## 📞 Support & Contact

- 🐛 **Issues**: [GitHub Issues](https://github.com/The-Harsh-Vardhan/AlgoArena/issues)
- 💬 **Discussions**: [GitHub Discussions](https://github.com/The-Harsh-Vardhan/AlgoArena/discussions)

---

<div align="center">

**⭐ If you find AlgoArena useful, please consider giving it a star on GitHub! ⭐**

[![GitHub Stars](https://img.shields.io/github/stars/The-Harsh-Vardhan/AlgoArena?style=social)](https://github.com/The-Harsh-Vardhan/AlgoArena/stargazers)

Made with ❤️ by [Harsh Vardhan](https://github.com/The-Harsh-Vardhan)

</div>
