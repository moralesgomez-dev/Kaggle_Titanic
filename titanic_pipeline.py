# IMPORTS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from scipy.stats import f_oneway
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, cross_validate, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import auc, roc_curve
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# PATHS
PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_PATH = os.path.join(OUTPUT_PATH, "plots")
MODELS_PATH = os.path.join(OUTPUT_PATH, "models")
SUBMISSION_PATH = os.path.join(OUTPUT_PATH, "submission")
DATA_ROOT= os.path.join(PROJECT_ROOT, "DATA")

# LOAD DATA
train_data = pd.read_csv(os.path.join(DATA_ROOT, "train.csv"))
test_data = pd.read_csv(os.path.join(DATA_ROOT, "test.csv"))

# UTILS
def save_plot(title):
    safe_title = title.replace(" ", "_").replace("/", "_")
    filename = os.path.join(PLOTS_PATH, f"{safe_title}.png")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Graph saved: {filename}")

# EXPLORATION DATA ANALYSIS (EDA)
exploration_data = train_data.copy()
print(exploration_data.shape)
print(exploration_data.describe())
print(exploration_data.info())

def explore_data(df):
    for column in df.columns:
        print(f"Column: {column}")
        print(f" - Datatype: {df[column].dtype}")
        missing_values = df[column].isnull().sum()
        print(f" - Missing values: {missing_values} ({(missing_values/len(df))*100:.2f}%)")
        unique_values = df[column].nunique()
        print(f" - Unique values: {unique_values}")
        if df[column].dtype in ['int64', 'float64']:
            print(f" - Descriptive Statistics:\n{df[column].describe()}")
            df[column].hist(bins=30)
            plt.title(f'Histogram of {column}')
            save_plot(f"Histogram of {column}")
        else:
            print(f" - Most frequent values:\n{df[column].value_counts().head()}")
        print("\n")

explore_data(exploration_data)

sns.set_style("whitegrid")
TITLE_KW = dict(fontsize=16, fontweight='bold')

sns.countplot(x='Survived', data=exploration_data, hue='Survived', palette="Greens_d")
plt.title('Distribution of Survivors', **TITLE_KW)
plt.xlabel('Survived')
plt.ylabel('Count')
plt.xticks([0, 1], ['No', 'Yes'])
plt.legend(title='Survived', labels=['No', 'Yes'])
save_plot("Distribution of Survivors")

sns.countplot(x='Sex', hue='Survived', data=exploration_data, palette='Greens_d')
plt.title('Gender Survival', **TITLE_KW)
plt.xlabel('Gender')
plt.ylabel('Count')
plt.legend(title='Survived', labels=['No', 'Yes'])
save_plot("Gender Survival")

sns.countplot(x='Pclass', hue='Survived', data=exploration_data, palette='Greens_d')
plt.title('Class Survival', **TITLE_KW)
plt.xlabel('Class')
plt.ylabel('Count')
plt.xticks([0, 1, 2], ['1st', '2nd', '3rd'])
plt.legend(title='Survived', labels=['No', 'Yes'])
save_plot("Class Survival")

sns.countplot(x='Embarked', hue='Survived', data=exploration_data, palette='Greens_d')
plt.title('Class Survival by Embarked', **TITLE_KW)
plt.xlabel('Embarked')
plt.ylabel('Count')
plt.xticks([0, 1, 2], ['Southampton', 'Cherbourg', 'Queenstown'])
plt.legend(title='Survived', labels=['No', 'Yes'])
save_plot("Class Survival by Embarked")

sns.barplot(x='Pclass', y='Survived', data=exploration_data, hue='Pclass', palette='Greens_d', errorbar=None)
plt.title('Survival Rate by Class', **TITLE_KW)
plt.xlabel('Class')
plt.ylabel('Survival Rate')
plt.xticks([0, 1, 2], ['1st', '2nd', '3rd'])
plt.legend(title='Class', labels=['1st', '2nd', '3rd'])
save_plot("Survival Rate by Class")

sns.barplot(x='Embarked', y='Fare', hue='Survived', data=exploration_data, palette='Greens_d', errorbar=None)
plt.title('Average Fare by Embarked and Survival', **TITLE_KW)
plt.xlabel('Embarked')
plt.ylabel('Average Fare')
plt.xticks([0, 1, 2], ['Southampton', 'Cherbourg', 'Queenstown'])
plt.legend(title='Survived', labels=['No', 'Yes'])
save_plot("Average Fare by Embarked and Survival")

sns.boxplot(x='Survived', y='Age', data=exploration_data, hue='Survived', palette='Greens_d', legend=False)
plt.title('Age vs Survival', **TITLE_KW)
plt.xlabel('Survived')
plt.ylabel('Age')
plt.xticks([0, 1], ['No', 'Yes'])
save_plot("Age vs Survival")

sns.boxplot(x='Survived', y='Fare', data=exploration_data, hue='Survived', palette='Greens_d', legend=False)
plt.title('Fare vs Survival', **TITLE_KW)
plt.xlabel('Survived')
plt.ylabel('Fare')
plt.xticks([0, 1], ['No', 'Yes'])
save_plot("Fare vs Survival")

train_exploration_corr = exploration_data.copy()

train_exploration_corr['Sex'] = train_exploration_corr['Sex'].map({'male': 0, 'female': 1})
train_exploration_corr['Embarked'] = train_exploration_corr['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

train_exploration_corr.drop(columns=['Name', 'Ticket', 'Cabin', "PassengerId"], inplace=True)

corr_matrix = train_exploration_corr.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix', **TITLE_KW)
save_plot("Correlation Matrix")

# FEATURE ENGINEERING
exploration_data['FamilySize'] = exploration_data['SibSp'] + exploration_data['Parch'] + 1
exploration_data['IsAlone'] = (exploration_data['FamilySize'] == 1).astype(int)
exploration_data['Title'] = exploration_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
exploration_data['AgeGroup'] = pd.cut(exploration_data['Age'], bins=[0, 12, 20, 40, 60, 80], labels=['Child', 'Teen', 'Adult', 'MiddleAged', 'Senior'])
exploration_data['FareBand'] = pd.qcut(exploration_data['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
exploration_data['Deck'] = exploration_data['Cabin'].str[0]

sns.barplot(x='FamilySize', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='FamilySize', legend=False)
plt.title('Survival Rate by Family Size', **TITLE_KW)
plt.xlabel('Family Size')
plt.ylabel('Survival Rate')
save_plot("Survival Rate by Family Size")

sns.barplot(x='IsAlone', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='IsAlone', legend=False)
plt.title('Survival Rate by Is Alone', **TITLE_KW)
plt.xlabel('Is Alone')
plt.ylabel('Survival Rate')
plt.xticks([0, 1], ['No', 'Yes'])
save_plot("Survival Rate by Is Alone")   

sns.barplot(x='Title', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='Title', legend=False)
plt.title('Survival Rate by Title', **TITLE_KW)
plt.xlabel('Title')
plt.ylabel('Survival Rate')
plt.xticks(rotation=45)
save_plot("Survival Rate by Title")

sns.barplot(x='AgeGroup', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='AgeGroup', legend=False)
plt.title('Survival Rate by Age Group', **TITLE_KW)
plt.xlabel('Age Group')
plt.ylabel('Survival Rate')
save_plot("Survival Rate by Age Group")

sns.barplot(x='FareBand', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='FareBand', legend=False)
plt.title('Survival Rate by Fare Band', **TITLE_KW)
plt.xlabel('Fare Band')
plt.ylabel('Survival Rate')
save_plot("Survival Rate by Fare Band")

sns.barplot(x='Deck', y='Survived', data=exploration_data, palette='Greens_d', errorbar=None, hue='Deck', legend=False)
plt.title('Survival Rate by Deck', **TITLE_KW)
plt.xlabel('Deck')
plt.ylabel('Survival Rate')
save_plot("Survival Rate by Deck")

# TRANSFORMERS AND PIPELINES
class TitanicFeatureCreator(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Family features
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)

        X["Title"] = X["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)
        X["Title"] = X["Title"].fillna("Unknown")

        # Deck
        X["Deck"] = X["Cabin"].fillna("U").astype(str).str[0]

        return X

num_cols = ["Age","Fare","FamilySize","IsAlone"]
cat_cols = ["Sex","Embarked","Title","Deck"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
], remainder="drop")   


def make_pipeline(model):
    return Pipeline([
        ("feat", TitanicFeatureCreator()),  
        ("prep", preprocessor),             
        ("model", model)
    ])

pipes = {
    "Logistic": make_pipeline(LogisticRegression(max_iter=2000)),
    "RF": make_pipeline(RandomForestClassifier(random_state=42)),
    "SVM": make_pipeline(SVC(probability=True))
}

# CROSS-VALIDATION AND HYPERPARAMETER TUNING
X_train = train_data.drop("Survived",axis=1)
y_train = train_data["Survived"].copy()

for name,pipe in pipes.items():
    scores = cross_validate(pipe, X_train, y_train, cv=5, scoring=["accuracy","recall","roc_auc"])
    print(name, np.mean(scores["test_accuracy"]), np.mean(scores["test_recall"]), np.mean(scores["test_roc_auc"]))

params_grid_log = {
    'model__C' : np.logspace(-4,4,20),
    'model__max_iter'  : [100,1000,2500,5000]
}

search = RandomizedSearchCV(pipes["Logistic"], params_grid_log, n_iter=10, cv=5, scoring="accuracy")
search.fit(X_train,y_train)

best_model = search.best_estimator_
print(search.best_params_)
print(search.best_score_)

model_file = os.path.join(MODELS_PATH, "best_model.pkl")
joblib.dump(search.best_estimator_, model_file)
print(f"Best model saved to: {model_file}")

# PREDICTION AND SUBMISSION
model = joblib.load(model_file)
preds = model.predict(test_data)

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": preds
})

submission_file = os.path.join(SUBMISSION_PATH, "submission.csv")
submission.to_csv(submission_file, index=False)
print(f"Submission saved to: {submission_file}")