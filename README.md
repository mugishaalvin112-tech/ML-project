# Student Performance Prediction System

## Project Title
**Student Academic Performance Prediction System**

## Project Description
A simple, beginner-friendly machine learning project that predicts whether a student is likely to PASS or FAIL using academic and attendance information.

This project was built for the **L5 Software Development (SOD) Vacation Innovation Challenge — Project One**. It uses only simple Python code that is easy to read, understand, modify, and explain to a teacher.

## Project Objectives
1. Load student data from a CSV file.
2. Inspect the dataset (rows, columns, data types).
3. Identify missing values and duplicated rows.
4. Clean the dataset.
5. Display basic statistics.
6. Create at least three visualizations.
7. Train a classification model (Decision Tree Classifier).
8. Predict student results.
9. Evaluate the model.
10. Display accuracy, confusion matrix, precision, and recall.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3 | Main programming language |
| pandas | Loading and managing student data |
| NumPy | Basic numerical operations |
| Matplotlib | Creating visualizations |
| scikit-learn | Training and evaluating the machine learning model |
| Jupyter Notebook / Google Colab | Development environment |

## Dataset Description

**File:** `data/students.csv`

**Type:** Synthetic (fictional) — created for educational demonstration only. Not real student data. No student names or identification numbers are included.

**Records:** 150 students

**Columns:**
| Column | Description | Type | Role |
|--------|-------------|------|------|
| attendance_rate | Percentage of school attendance (0–100) | float | Input feature |
| study_hours | Average study hours per week | float | Input feature |
| previous_score | Previous academic score (0–100) | float | Input feature |
| assignment_completion | Percentage of assignments completed (0–100) | float | Input feature |
| class_participation | Class participation score (0–100) | float | Input feature |
| final_result | Whether the student is expected to Pass or Fail | string | Target |

**Target variable:** `final_result` (Pass or Fail)

## Main Project Features

- Load and inspect student data from CSV
- Check for missing values and duplicate rows
- Clean and preprocess data for machine learning
- Display basic statistics using `df.describe()`
- Three visualizations:
  1. Bar chart of Pass vs Fail students
  2. Histogram of attendance rate distribution
  3. Bar chart of average attendance by Pass/Fail
- Train a Decision Tree Classifier (80% train, 20% test)
- Make predictions on test data
- Evaluate with accuracy, confusion matrix, precision (Fail class), and recall (Fail class)

## Installation and Execution Instructions

### Prerequisites
- Python 3 installed
- pip package manager

### Step 1: Open the Project Folder
Open the project folder in VS Code (or your preferred editor).

### Step 2: Create and Activate Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Launch Jupyter Notebook

```powershell
jupyter notebook
```

### Step 5: Open and Run the Notebook

1. Open `notebooks/Student_Performance_Prediction.ipynb`
2. Run all cells from top to bottom
3. The notebook has 16 sections — Sections 2, 10, 15, and 16 require your own written answers

## Folder Structure

```
Student-Performance-Prediction/
├── data/
│   └── students.csv            # Student dataset (synthetic, 150 records)
├── data_dictionary.md          # Data dictionary explaining every column
├── notebooks/
│   └── Student_Performance_Prediction.ipynb   # Jupyter notebook (16 sections)
├── screenshots/                # Screenshots captured from the running notebook
│   ├── 8_Data_Preprocessing/
│   │   ├── code.png            # Code cell screenshot (Section 8)
│   │   └── output.png          # Output cell screenshot (Section 8)
│   ├── 10_Data_Visualization/
│   │   ├── code.png            # Code cell screenshot (Section 10)
│   │   └── output.png          # Output cell screenshot (Section 10)
│   ├── 12_Model_Training/
│   │   └── output.png          # Output cell screenshot (Section 12)
│   └── 14_Model_Evaluation/
│       └── output.png          # Output cell screenshot (Section 14)
├── reports/
│   ├── technical_report.md     # Technical report (markdown)
│   └── technical_report.pdf    # Technical report (PDF)
├── README.md                   # This file
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

## Screenshots

Four genuine screenshots captured from the running Jupyter Notebook are organized in the `screenshots/` folder:

| Folder | Contents |
|--------|----------|
| `8_Data_Preprocessing/` | `code.png` — preprocessing code cell, `output.png` — missing values/duplicates output |
| `10_Data_Visualization/` | `code.png` — chart code cell, `output.png` — chart images output |
| `12_Model_Training/` | `output.png` — training results (120 train / 30 test records) |
| `14_Model_Evaluation/` | `output.png` — evaluation results (accuracy, confusion matrix, precision, recall) |

## Model Evaluation Results

**Actual results from running the notebook:**

| Metric | Value |
|--------|-------|
| Accuracy | 0.60 |
| Precision (Fail class) | 0.54 |
| Recall (Fail class) | 0.54 |

**Confusion matrix:** `[[7, 6], [6, 11]]`

**Confusion matrix breakdown (labels: Pass, Fail):**
- True Negatives (Pass predicted as Pass): 11
- False Positives (Pass predicted as Fail): 6
- False Negatives (Fail predicted as Pass): 6
- True Positives (Fail predicted as Fail): 7

## GitHub Repository Link

**Repository:** https://github.com/mugishaalvin112-tech/ML-project.git

## Author Information

**Course:** L5 Software Development (SOD)  
**Project:** Vacation Innovation Challenge — Project One  
**Student Name:** _________________________________  
**Student ID:** _________________________________  
**Date:** _________________________________  

## Limitations

- The dataset is relatively small and synthetic (150 records).
- Some important factors affecting performance are not included (motivation, health, teaching quality, parental support).
- The dataset may not represent every school or student.

## Current Submission Status

| Deliverable | Status |
|-------------|--------|
| Jupyter Notebook (`notebooks/Student_Performance_Prediction.ipynb`) | Complete — runs end-to-end |
| Dataset CSV (`data/students.csv`) | Complete — 150 synthetic records |
| Data Dictionary (`data_dictionary.md`) | Complete |
| Technical Report (`reports/technical_report.pdf`) | Complete — PDF generated |
| Screenshots (`screenshots/`) | Complete — 4 folders with code/output images |
| README.md | Complete |
| GitHub Repository | Pushed |

### Pending Before Submission

1. **Write your personal answers:** Fill in the placeholder sections in the notebook (Sections 2, 10, 15, 16) and report with your own words.
2. **Optional:** Review and rewrite draft answers in Sections 2, 10, 15, and 16.

## Important Notice About the Data
The dataset used in this project is **synthetic** and generated for **educational demonstration purposes only**. It is **not real student evidence** and should not be treated as actual academic data. No student names or identification numbers are included as model features.

---

*This project is for educational purposes only.*
