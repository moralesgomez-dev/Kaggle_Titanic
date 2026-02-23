# kaggle-titanic

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Machine learning pipeline for predicting Titanic passenger survival using the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic) dataset.

---

## Aim of this project

Build a complete ML pipeline that covers EDA, feature engineering, preprocessing, model training, hyperparameter tuning, and submission generation for the Kaggle Titanic competition.

Models evaluated: Logistic Regression, Random Forest, Support Vector Machine (SVM).

---

## Project Structure

```
kaggle-titanic/
|
├── DATA/
│   ├── train.csv
│   └── test.csv
|
├── outputs/
│   ├── models/         # Saved model (.pkl)
│   ├── plots/          # EDA plots (.png)
│   └── submission/     # Kaggle submission (.csv)
|
├── src/
│   └── titanic_pipeline.py
|
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/moralesgomez-dev/kaggle-titanic.git
cd kaggle-titanic
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.\.venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the data

Download the dataset from the [Kaggle competition page](https://www.kaggle.com/c/titanic/data) and place `train.csv` and `test.csv` inside the `DATA/` folder.

### 5. Run the pipeline

```bash
python src/titanic_pipeline.py
```

---

## Pipeline Overview

The script runs the following steps in order:

- EDA: survival distribution, gender and class analysis, correlation matrix, missing values summary
- Feature engineering: `FamilySize`, `IsAlone`, `Title` (extracted from Name), `Deck` (extracted from Cabin), `AgeGroup`, `FareBand`
- Preprocessing: median/mode imputation, standard scaling for numerical features, one-hot encoding for categorical features
- Model training: cross-validation with Logistic Regression, Random Forest, and SVM (accuracy, recall, ROC-AUC)
- Hyperparameter tuning: RandomizedSearchCV on Logistic Regression
- Model persistence: best model saved to `outputs/models/best_model.pkl`
- Submission: predictions saved to `outputs/submission/submission.csv`

---

## Features Used

- Numerical: `Age`, `Fare`, `FamilySize`, `IsAlone`
- Categorical: `Sex`, `Embarked`, `Title`, `Deck`
- Dropped: `Name`, `Ticket`, `Cabin`, `PassengerId`, `SibSp`, `Parch`

---

## Contributing

1. Fork the project
2. Create your branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## Author

**AlejandroMoralesGomezDev**
- GitHub: [moralesgomez-dev](https://github.com/moralesgomez-dev)
- Kaggle: [moralesgomez](https://www.kaggle.com/moralesgomez)

---

## License

MIT License - see [LICENSE](LICENSE) for details.