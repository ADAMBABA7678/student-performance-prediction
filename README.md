# Student Performance Prediction

Predicts whether a student will Pass or Fail using attendance, internal marks and study hours.

## Built with
Python, Pandas, Scikit-learn (Random Forest)

## How it works
Load data -> split into training and test sets -> train model -> show accuracy -> predict for a new student

## How to run
1. Install: `py -m pip install pandas scikit-learn`
2. Run: `py student_performance.py`
3. Enter attendance, marks and study hours when asked

## Data
On first run, the script creates `students.csv` with 300 made-up students.
To use real data, replace it with a file that has the columns:
`attendance, internal_marks, study_hours, result` (result = Pass or Fail).

## Limitations
The sample data is made up, so the accuracy only shows the code works.
It does not describe real students.