# EDA, Model Training, Fairness Check, and Mitigation for Adult Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score, accuracy_score, classification_report

# 1. Load Data
df = pd.read_csv('adult.csv')

df.head()
print("\n--- Dataset Info ---")
print(df.info())
print("\n--- Missing Values ---")
print(df.isnull().sum())


# 2. EDA: Count records by gender, age group, and race
print("\n--- Record Counts by Gender ---")
print(df['sex'].value_counts())
plt.figure(figsize=(5,3))
sns.countplot(data=df, x='sex')
plt.title('Count by Gender')
plt.tight_layout()
plt.savefig('count_by_gender.png')
plt.show()

print("\n--- Record Counts by Race ---")
print(df['race'].value_counts())
plt.figure(figsize=(7,3))
sns.countplot(data=df, x='race', order=df['race'].value_counts().index)
plt.title('Count by Race')
plt.tight_layout()
plt.savefig('count_by_race.png')
plt.show()

# Age groups
bins = [0, 25, 40, 60, 100]
labels = ['<25', '25-40', '41-60', '60+']
df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
print("\n--- Record Counts by Age Group ---")
print(df['age_group'].value_counts())
plt.figure(figsize=(5,3))
sns.countplot(data=df, x='age_group', order=labels)
plt.title('Count by Age Group')
plt.tight_layout()
plt.savefig('count_by_age_group.png')
plt.show()

# 3. Identify underrepresented groups
print("\n--- Underrepresented Groups ---")
min_gender = df['sex'].value_counts().idxmin()
min_race = df['race'].value_counts().idxmin()
min_age_group = df['age_group'].value_counts().idxmin()
print(f"Underrepresented gender: {min_gender}")
print(f"Underrepresented race: {min_race}")
print(f"Underrepresented age group: {min_age_group}")

# 4. Prepare Data for Modeling
df = df.replace('?', np.nan)
df = df.dropna()
df['income'] = (df['income'] == '>50K').astype(int)


# Encode all categorical variables
categorical_cols = df.select_dtypes(include=['object', 'category', 'str']).columns.tolist()
categorical_cols = [col for col in categorical_cols if col not in ['income']]
df_model = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_model.drop(['income'], axis=1)
y = df_model['income']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 5. Train Model (Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n--- Model Accuracy ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")

# 6. Check Fairness Across Groups (Precision/Recall by Gender, Race, Age Group)
def group_metrics(df, y_true, y_pred, group_col):
	metrics = {}
	for group in df[group_col].unique():
		idx = df[group_col] == group
		prec = precision_score(y_true[idx], y_pred[idx], zero_division=0)
		rec = recall_score(y_true[idx], y_pred[idx], zero_division=0)
		metrics[group] = {'precision': prec, 'recall': rec}
	return pd.DataFrame(metrics).T


print("\n--- Fairness Metrics by Gender ---")
gender_metrics = group_metrics(df.loc[y_test.index], y_test, y_pred, 'sex')
print(gender_metrics)
ax = gender_metrics[['precision', 'recall']].plot(kind='bar', title='Fairness by Gender (Before Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_gender_before.png')
plt.show()

print("\n--- Fairness Metrics by Race ---")
race_metrics = group_metrics(df.loc[y_test.index], y_test, y_pred, 'race')
print(race_metrics)
ax = race_metrics[['precision', 'recall']].plot(kind='bar', title='Fairness by Race (Before Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_race_before.png')
plt.show()

print("\n--- Fairness Metrics by Age Group ---")
age_metrics = group_metrics(df.loc[y_test.index], y_test, y_pred, 'age_group')
print(age_metrics)
ax = age_metrics[['precision', 'recall']].plot(kind='bar', title='Fairness by Age Group (Before Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_age_before.png')
plt.show()

# 7. Simple Mitigation: Reweight Training Data for Underrepresented Groups
group_counts = df['sex'].value_counts(normalize=True)
weights = df['sex'].map(1 / group_counts)
sample_weights = weights.loc[y_train.index]

model_rw = LogisticRegression(max_iter=1000)
model_rw.fit(X_train, y_train, sample_weight=sample_weights)
y_pred_rw = model_rw.predict(X_test)

print("\n--- Reweighted Model Accuracy ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rw):.3f}")


print("\n--- Reweighted Fairness Metrics by Gender ---")
gender_metrics_rw = group_metrics(df.loc[y_test.index], y_test, y_pred_rw, 'sex')
print(gender_metrics_rw)
ax = gender_metrics_rw[['precision', 'recall']].plot(kind='bar', title='Fairness by Gender (After Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_gender_after.png')
plt.show()

print("\n--- Reweighted Fairness Metrics by Race ---")
race_metrics_rw = group_metrics(df.loc[y_test.index], y_test, y_pred_rw, 'race')
print(race_metrics_rw)
ax = race_metrics_rw[['precision', 'recall']].plot(kind='bar', title='Fairness by Race (After Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_race_after.png')
plt.show()

print("\n--- Reweighted Fairness Metrics by Age Group ---")
age_metrics_rw = group_metrics(df.loc[y_test.index], y_test, y_pred_rw, 'age_group')
print(age_metrics_rw)
ax = age_metrics_rw[['precision', 'recall']].plot(kind='bar', title='Fairness by Age Group (After Reweighting)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('fairness_age_after.png')
plt.show()

# 8. Discussion
print("\n--- Discussion ---")
print("Should we prioritize accuracy or fairness?\n")
print("- Accuracy ensures the model performs well overall, but may perpetuate existing biases if the data is imbalanced.")
print("- Fairness techniques (like reweighting) can help reduce bias, but may slightly reduce overall accuracy.")
print("- The right balance depends on the application and ethical considerations.")
