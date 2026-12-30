# Technical Report

## Student Academic Performance Prediction System

**Course:** L5 Software Development (SOD)  
**Project:** Vacation Innovation Challenge — Project One  
**Student Name:** Rurangwa Mugisha Alvin  
**Student ID:** Not required  
**Class:** L5 SOD B  
**Date:** 30 December 2026  
**Repository:** https://github.com/mugishaalvin112-tech/ML-project

---

## 1. Title Page

**Project Title:** Student Academic Performance Prediction System

**Submitted by:** Rurangwa Mugisha Alvin  
**Course:** L5 Software Development (SOD)  
**Class:** L5 SOD B  
**Project:** Vacation Innovation Challenge — Project One  
**Date:** 30 December 2026  

**Repository:** https://github.com/mugishaalvin112-tech/ML-project

---

## 2. Introduction

### Project Objective

The objective of this project is to build a machine learning classification system that predicts whether a student is likely to PASS or FAIL using academic and attendance information.

### Problem Statement

Schools want to identify students who may be at risk of failing so they can offer support early. This system uses information such as attendance rate, study hours, previous score, assignment completion, and class participation to predict a student's final result (Pass or Fail).

### Scope

The project uses a synthetic dataset of 150 fictional student records. It includes data loading, inspection, preprocessing, statistical analysis, visualization, model training, and model evaluation using a Decision Tree Classifier.

---

## 3. Research and Concepts

### Question 1: What is machine learning?

Machine learning is a branch of artificial intelligence that allows computers to learn patterns from data and make predictions without being programmed with every rule. For example, an email system can learn to identify spam messages by studying previous emails.

### Question 2: What is the difference between supervised and unsupervised learning?

Supervised learning uses labelled data, meaning the correct answers are already provided during training. The model learns from these examples to make predictions. Unsupervised learning uses unlabelled data and tries to discover patterns or groups by itself.

### Question 3: What is the difference between classification and regression? Which one does this project use?

Classification predicts categories such as Pass or Fail. Regression predicts numerical values such as a student's final score. This project uses classification because it predicts whether a student will Pass or Fail.

### Question 4: Why do we divide a dataset into training and testing data?

We divide a dataset into training and testing data to train the model and then check how well it performs on data it has not seen before. This helps us understand whether the model can make predictions on new student records.

### Question 5: Give two ways machine learning can help educational institutions.

1. **Identifying students who need support:** Machine learning can help schools identify students who may be at risk of failing so teachers can provide extra lessons and guidance.

2. **Improving school planning:** Schools can use machine learning predictions to understand student performance patterns and plan learning resources and support activities.

**Suggested sources:** Scikit-learn documentation, Google Machine Learning Crash Course, and class notes.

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

### Libraries Used

- `pandas as pd` — data handling.
- `numpy as np` — numerical operations.
- `matplotlib.pyplot as plt` — charts and plots.
- `sklearn.model_selection.train_test_split` — splitting training and testing data.
- `sklearn.tree.DecisionTreeClassifier` — classification model.
- `sklearn.metrics` — measuring model performance.

---

## 5. Implementation

### 5.1 Dataset

- **File:** `data/students.csv`
- **Type:** Synthetic (fictional) dataset created for educational demonstration.
- **Records:** 150 students.
- **Target variable:** `final_result` (Pass or Fail).
- **Input features:** `attendance_rate`, `study_hours`, `previous_score`, `assignment_completion`, and `class_participation`.
- No student names or identification numbers are included.

### 5.2 Data Preprocessing

The preprocessing section checks and prepares the dataset before training the model.

1. Checks missing values using `df.isnull().sum()`.
2. Counts duplicated rows using `df.duplicated().sum()`.
3. Removes duplicated rows if they exist.
4. Handles missing numerical values if necessary.
5. Checks for invalid values such as attendance below 0 or above 100 and negative study hours.

**Actual results from running the notebook:**

- Missing values: 0.
- Duplicate rows: 0.
- Invalid values: 0.
- The dataset was ready for machine learning.

### 5.3 Statistical Analysis

Basic statistics are displayed using `df.describe()`. These statistics include the count, mean, standard deviation, minimum, maximum, and quartiles of numerical columns. They help us understand the student dataset.

### 5.4 Model Development

- **Algorithm:** Decision Tree Classifier.
- **Parameter:** `random_state=42` for reproducible results.
- **Train/test split:** 80% training and 20% testing.
- **Training records:** 120.
- **Testing records:** 30.

The model learns patterns from the training records and uses those patterns to predict the results of the testing records.

### 5.5 Model Evaluation

The model is evaluated using accuracy, a confusion matrix, precision, and recall.

**Actual results:**

- Accuracy: 0.60 (60%).
- Confusion matrix: `[[7, 6], [6, 11]]`.
- Precision for the Fail class: approximately 0.54.
- Recall for the Fail class: approximately 0.54.

**Confusion matrix explanation:**

The confusion matrix uses the class order `[Fail, Pass]`.

- 7 students who actually failed were correctly predicted as Fail.
- 6 students who actually failed were incorrectly predicted as Pass.
- 6 students who actually passed were incorrectly predicted as Fail.
- 11 students who actually passed were correctly predicted as Pass.

The model correctly predicted 18 out of 30 test records.

---

## 6. Results and Testing

### Test Results Table

| Metric | Value |
|--------|-------|
| Accuracy | 0.60 (60%) |
| Precision (Fail class) | 0.54 |
| Recall (Fail class) | 0.54 |

### Visualizations Created

Three charts were generated in Notebook Section 10.

**1. Bar chart — Number of Pass and Fail students**

This chart shows how many students belong to each result category. It helps us compare the number of students who passed with those who failed.

**2. Histogram — Distribution of attendance rates**

This chart shows how student attendance rates are distributed. It helps us understand the attendance patterns in the dataset and identify where most attendance values are found.

**3. Bar chart — Average attendance for Pass and Fail students**

This chart compares the average attendance of students who passed and those who failed. It helps us observe whether attendance is different between the two groups.

---

## 7. Challenges and Solutions

**Challenge 1: Checking the quality of the dataset.**

It was important to make sure the dataset did not contain missing, duplicated, or invalid information.

**Solution:** Data inspection methods were used to check missing values, duplicate rows, and invalid values. The checks showed that the dataset had no missing values, duplicates, or invalid values.

**Challenge 2: Understanding model performance.**

Accuracy alone does not explain all the correct and incorrect predictions made by the model.

**Solution:** The confusion matrix, precision, and recall were also used to understand the model's performance and identify its prediction errors.

---

## 8. Limitations and Improvements

### Limitations

1. **Small dataset:** The dataset contains only 150 fictional student records. This may not represent the performance of students in real schools.

2. **Limited information:** The model uses only five features. Other factors such as motivation, teaching quality, and learning environment may also affect academic performance.

3. **Prediction accuracy:** The model achieved 60% accuracy, meaning it did not correctly predict every test record.

### When a School Should Not Rely Only on This Model

A school should not use this model as the only basis for making important decisions about a student. The prediction is only an estimate and may be incorrect. Teachers should also consider the student's situation, communicate with the student, and use their professional judgment.

### Improvements

1. Collect more real and representative student data while protecting student privacy.
2. Include additional relevant features that may affect academic performance.
3. Test other machine learning algorithms such as Random Forest and Logistic Regression.
4. Use cross-validation to evaluate the model more reliably.
5. Improve the model and test it using new data from different student groups.

---

## 9. Conclusion

The project successfully developed a Student Academic Performance Prediction System using a Decision Tree Classifier. The model used attendance, study hours, previous scores, assignment completion, and class participation to predict whether students would Pass or Fail.

The model achieved an accuracy of 60% on 30 testing records. This shows that it learned some patterns from the dataset, but it still made prediction errors.

Through this project, I learned about data preprocessing, data visualization, training and testing datasets, classification, and model evaluation.

I would not recommend using this model alone to make important decisions about real students because the dataset is small and fictional, and the model's accuracy is limited. However, it can be used as an educational demonstration and a starting point for developing a better prediction system.

---

## 10. References and AI Use Log

### References

1. Scikit-learn documentation — https://scikit-learn.org/
2. Google Machine Learning Crash Course — https://developers.google.com/machine-learning/crash-course
3. pandas documentation — https://pandas.pydata.org/
4. Matplotlib documentation — https://matplotlib.org/
5. Machine Learning class notes.

### AI Use Log

| AI Tool | Purpose | How It Was Used |
|---------|---------|-----------------|
| Kilo AI | Project development | Assisted with project structure, notebook code, and setup instructions. |
| ChatGPT | Learning and report preparation | Assisted with explaining machine learning concepts, reviewing results, and preparing the technical report. |

**Note:** AI tools were used as learning and development assistants. The student should review the answers, understand the project, and ensure the report accurately describes the work completed.

---

**End of Report**