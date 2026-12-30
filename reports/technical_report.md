# Technical Report

## Student Academic Performance Prediction System

---

**Course:** L5 Software Development (SOD)  
**Project:** Vacation Innovation Challenge — Project One  
**Student Name:** _________________________________  
**Student ID:** _________________________________  
**Date:** _________________________________  
**Repository:** https://github.com/mugishaalvin112-tech/ML-project.git  

---

## 1. Title Page

**Project Title:** Student Academic Performance Prediction System

**Submitted by:** _________________________________  
**Course:** L5 Software Development (SOD)  
**Project:** Vacation Innovation Challenge — Project One  
**Institution:** _________________________________  
**Date:** _________________________________  

**Repository:** https://github.com/mugishaalvin112-tech/ML-project.git  

---

## 2. Introduction

### Project Objective
To build a machine learning classification system that predicts whether a student is likely to PASS or FAIL using academic and attendance information.

### Problem Statement
Schools want to identify students who may be at risk of failing so they can offer support early. This system uses information such as attendance rate, study hours, previous score, assignment completion, and class participation to predict a student's final result (Pass or Fail).

### Scope
The project uses a synthetic dataset of 150 fictional student records. It includes data loading, inspection, preprocessing, statistical analysis, visualization, model training, and model evaluation using a Decision Tree Classifier.

---

## 3. Research and Concepts

### Question 1: What is machine learning?

**Writing guide:** Explain in your own words how a computer can learn patterns from data without being explicitly programmed for every rule. Consider examples like email spam filtering or video recommendations.

**Your answer:**
> _Write your answer here._

### Question 2: What is the difference between supervised and unsupervised learning?

**Writing guide:** Explain whether the data has a known correct answer (label) during training. Supervised learning uses labelled data; unsupervised learning finds patterns in unlabelled data.

**Your answer:**
> _Write your answer here._

### Question 3: What is the difference between classification and regression? Which one does this project use?

**Writing guide:** Classification predicts a category (for example, Pass or Fail). Regression predicts a continuous number (for example, a test score out of 100). This project predicts Pass or Fail, so it uses classification.

**Your answer:**
> _Write your answer here._

### Question 4: Why do we divide a dataset into training and testing data?

**Writing guide:** Explain why we need to check the model on data it has not seen during training. This tells us how well the model might perform on new students.

**Your answer:**
> _Write your answer here._

### Question 5: Give two ways machine learning can help educational institutions.

**Writing guide:** Think about how schools might use predictions to support students, allocate resources, or identify at-risk learners early.

**Your answer:**
> _Write your answer here._

**Suggested sources for all questions:** Scikit-learn documentation (https://scikit-learn.org/), Google Machine Learning Crash Course, class notes.

---

## 4. Tools and Technologies

| Technology | Purpose |
|------------|---------|
| Python 3 | Main programming language |
| pandas | Loading and managing student data |
| NumPy | Basic numerical operations |
| Matplotlib | Creating visualizations |
| scikit-learn | Training and evaluating the machine learning model |
| Jupyter Notebook / Google Colab | Development environment |

**Libraries used:**
- `pandas as pd` — data handling
- `numpy as np` — numerical operations
- `matplotlib.pyplot as plt` — charts and plots
- `sklearn.model_selection.train_test_split` — train/test splitting
- `sklearn.tree.DecisionTreeClassifier` — classification model
- `sklearn.metrics` — accuracy, confusion matrix, precision, recall

---

## 5. Implementation

### 5.1 Dataset
- **File:** `data/students.csv`
- **Type:** Synthetic (fictional) — created for educational demonstration only
- **Records:** 150 students
- **Target variable:** `final_result` (Pass or Fail)
- **Input features:** `attendance_rate`, `study_hours`, `previous_score`, `assignment_completion`, `class_participation`
- **No student names or identification numbers included**

### 5.2 Data Preprocessing
The preprocessing section (Notebook Section 8) performs the following steps:
1. Checks missing values in every column using `df.isnull().sum()`
2. Counts duplicated rows using `df.duplicated().sum()`
3. Removes duplicated rows if they exist using `df.drop_duplicates()`
4. Handles missing values if they exist using `df.fillna(df.mean(numeric_only=True))`
5. Checks for impossible or invalid values (attendance below 0 or above 100, study hours below 0)

**Actual results from running the notebook:**
- Missing values: 0 in every column
- Duplicate rows: 0
- Invalid values: 0
- Dataset is ready for machine learning

### 5.3 Statistical Analysis
Basic statistics are displayed using `df.describe()`, showing count, mean, standard deviation, minimum, maximum, and quartiles for each numerical column.

### 5.4 Model Development
- **Algorithm:** Decision Tree Classifier
- **Parameter:** `random_state=42` (reproducible results)
- **Train/test split:** 80% training, 20% testing
- **Training records:** 120
- **Testing records:** 30

### 5.5 Model Evaluation
The model is evaluated using:
- Accuracy score
- Confusion matrix
- Precision for the Fail class
- Recall for the Fail class

**Actual results from running the notebook:**
- Accuracy: 0.60
- Confusion matrix: `[[7, 6], [6, 11]]`
- Precision (Fail class): 0.54
- Recall (Fail class): 0.54

**Confusion matrix breakdown (labels: Pass, Fail):**
- True Negatives (Pass predicted as Pass): 11
- False Positives (Pass predicted as Fail): 6
- False Negatives (Fail predicted as Pass): 6
- True Positives (Fail predicted as Fail): 7

---

## 6. Results and Testing

### Test Results Table

| Metric | Value |
|--------|-------|
| Accuracy | 0.60 |
| Precision (Fail class) | 0.54 |
| Recall (Fail class) | 0.54 |

### Visualizations Created

Three charts are generated in Notebook Section 10:

1. **Bar chart — Number of Pass and Fail students:** Shows the count of students in each result category.
2. **Histogram — Distribution of attendance rates:** Shows how attendance rates are distributed across all students.
3. **Bar chart — Average attendance for Pass and Fail students:** Compares average attendance between Pass and Fail students.

**Note:** You must write your own interpretation of each chart in Notebook Section 10.

---

## 7. Challenges and Solutions

**Writing guide:** Describe any challenges you faced while completing this project and how you solved them. Do not invent experiences — write about what actually happened.

**Your answer:**
> _Write your answer here._

**Example format:**
- Challenge 1: _Describe challenge._ Solution: _Describe solution._
- Challenge 2: _Describe challenge._ Solution: _Describe solution._

---

## 8. Limitations and Improvements

### Limitations

**Writing guide:** Write at least two limitations of the model. Suggested limitations:

1. The dataset is relatively small and synthetic, so results may not generalize to real students.
2. Some important factors affecting performance are not included (for example, motivation, health, teaching quality, parental support).
3. The dataset may not represent every school or student.

**Your limitations:**
> _Write your limitations here._

### When a School Should Not Rely Only on This Model

**Writing guide:** Write one situation where a school should not rely only on the model's predictions.

**Your answer:**
> _Write your answer here._

**Example:** A school should not use this model as the sole basis for decisions about a student, because the model is only an estimate and does not capture the full picture of a student's situation. Teachers should always use their own judgment and speak with the student before making decisions.

### Improvements

**Writing guide:** Suggest ways the model could be improved (for example, more data, additional features, different algorithms).

**Your answer:**
> _Write your answer here._

---

## 9. Conclusion

**Writing guide:** Write your conclusion based on the actual model results shown in Section 6. What did you learn? Would you recommend this model for use in a school? Why or why not?

**Your conclusion:**
> _Write your conclusion here._

---

## 10. References and AI Use Log

### References

1. Scikit-learn documentation — https://scikit-learn.org/
2. Google Machine Learning Crash Course
3. pandas documentation — https://pandas.pydata.org/
4. Matplotlib documentation — https://matplotlib.org/
5. Class notes

### AI Use Log

| AI Tool | Purpose | How It Was Used |
|---------|---------|-----------------|
| Kilo (AI coding assistant) | Project structure, notebook code, technical report template | Generated code sections, report structure, and setup instructions |
| _Add any other tools you used_ | _Describe purpose_ | _Describe how you used it_ |

**Note:** All research answers, chart interpretations, limitations, and conclusions must be written by you. The AI assistant helped with technical implementation only — it did not write your personal answers.

---

**End of Report**
