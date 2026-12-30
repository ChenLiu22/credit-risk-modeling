import pandas as pd
data = pd.read_csv('cred_scoring_sample.csv', sep=';')

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

X = data.drop('SeriousDlqin2yrs', axis=1)
y = data['SeriousDlqin2yrs']

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=490, stratify=y)
log_reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(class_weight="balanced", max_iter=1000))
param_grid = {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100]}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=490)
grid_search_f1 = GridSearchCV(
    estimator=log_reg,
    param_grid=param_grid,
    scoring='f1',
    cv=cv,
    n_jobs=1
)
grid_search_f1.fit(X_train, y_train)
print(grid_search_f1.best_params_['logisticregression__C'])
print(grid_search_f1.best_score_)

y_pred = grid_search_f1.predict(X_test)
print("Test F1:", f1_score(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy on test set:", acc)

print(cm)
