# Screenshots Capture Guide

This folder should contain **4 genuine screenshots** captured from your running Jupyter Notebook. Do not create fake screenshots.

## How to Capture Each Screenshot

### Screenshot 1: Data Cleaning and Preprocessing

**When to capture:** After running Section 8 (Data Preprocessing) in the notebook.

**What to show:** The output cell from Section 8 showing:
- Missing values per column (all should show 0)
- Number of duplicated rows (should show 0)
- Rows after removing duplicates
- Missing values after handling
- Invalid attendance/study hours checks (should show 0)
- "Dataset is ready for machine learning." message

**Steps:**
1. Open `notebooks/Student_Performance_Prediction.ipynb` in Jupyter Notebook
2. Run cells from Section 5 through Section 8
3. Take a screenshot of the Section 8 output cell
4. Save as `screenshots/01-data-cleaning.png`

---

### Screenshot 2: Data Visualization

**When to capture:** After running Section 10 (Data Visualization) in the notebook.

**What to show:** Any one of the three charts:
- Chart 1: Bar chart of Pass and Fail students
- Chart 2: Histogram of attendance rates
- Chart 3: Bar chart of average attendance for Pass and Fail students

**Steps:**
1. Run Section 10 cell
2. Take a screenshot showing one chart with its title and axis labels visible
3. Save as `screenshots/02-data-visualization.png`

---

### Screenshot 3: Model Training

**When to capture:** After running Section 12 (Model Training) in the notebook.

**What to show:** The output cell from Section 12 showing:
- Number of training records: 120
- Number of testing records: 30
- "Model trained successfully." message

**Steps:**
1. Run cells from Section 11 through Section 12
2. Take a screenshot of the Section 12 output cell
3. Save as `screenshots/03-model-training.png`

---

### Screenshot 4: Model Evaluation

**When to capture:** After running Section 14 (Model Evaluation) in the notebook.

**What to show:** The output cell from Section 14 showing:
- Accuracy: 0.6
- Confusion matrix: [[7, 6], [6, 11]]
- Precision (Fail class): 0.5384615384615384
- Recall (Fail class): 0.5384615384615384
- Results table

**Steps:**
1. Run cells from Section 13 through Section 14
2. Take a screenshot of the Section 14 output cell
3. Save as `screenshots/04-model-evaluation.png`

---

## Screenshot Tips

- Use the built-in screenshot tool on your computer:
  - **Windows:** Press `Win + Shift + S` to select an area, or use Snipping Tool
  - **Mac:** Press `Cmd + Shift + 4` to select an area
- Make sure the text is readable in each screenshot
- Save all 4 screenshots in this `screenshots/` folder with the filenames listed above
- Reference these screenshots in your technical report

---

**Important:** Do not create fake screenshots. Each screenshot must show the actual output from running the notebook code.
