
# Student Performance Prediction

A Machine Learning project that predicts whether a student is likely to pass or fail based on personal, social, and academic-related factors.

The project uses the UCI Student Performance dataset (Portuguese language) and Logistic Regression to perform binary classification.


## Technologies Used

- Python
- Pandas – Data loading and manipulation
- Scikit-learn – Data preprocessing, model training, and evaluation
- Logistic Regression – Classification algorithm
- Joblib – Saving and loading the trained model


## Project Workflow

1. Loaded the student performance dataset using Pandas.
2. Created a binary target variable:
   - 1 = Pass (G3 >= 10)
   - 0 = Fail (G3 < 10)
3. Removed G1, G2, and G3 to prevent target leakage.
4. Separated input features (X) and target (y).
5. Applied preprocessing:
   - OneHotEncoder for categorical features.
   - StandardScaler for numerical features.
6. Split the dataset into 80% training data and 20% testing data.
7. Trained a Logistic Regression model using Scikit-learn.
8. Evaluated the model using accuracy, confusion matrix, and classification report.
9. Saved the trained machine learning pipeline using Joblib.
10. Used the saved pipeline to predict Pass/Fail for new student inputs.


## Dataset

- Source: UCI Student Performance Dataset
- File used: `student-por.csv`
- Number of records: 649
- Prediction target: Student Pass/Fail status

## Model Performance

The Logistic Regression model is evaluated using:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-score


## Installation and Usage

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run data preparation

```bash
python src/prepare_data.py
```

### 4. Train the model

```bash
python src/train_model.py
```

### 5. Make predictions

```bash
python src/predict.py
```

Enter the requested student details in the terminal to get a Pass/Fail prediction.


## Limitations

- The dataset contains only 649 student records, which may limit how well the model generalizes to other student populations.
- The model identifies Pass cases more accurately than Fail cases in the current evaluation.
- Only Logistic Regression is currently implemented.
- Predictions are not guaranteed to reflect actual academic outcomes.
- The application currently uses a terminal-based interface.

## Future Improvements

- Experiment with other machine learning algorithms.
- Improve the model's ability to identify Fail cases.
- Develop a graphical user interface.
- Test the model on additional student datasets.

## Dataset Source

UCI Machine Learning Repository – Student Performance Dataset

https://archive.ics.uci.edu/dataset/320/student+performance