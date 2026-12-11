"""XGBoost: predictors of willingness to undergo invasive RLS procedures."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import shap
import xgboost
from figures import shap_summary, odds_ratio_forest
from tables import performance_table, shap_table, odds_ratio_table


HERE = Path(__file__).parent

# Step 1: load data, define outcome
df = pd.read_csv(HERE / 'derived' / 'ml_ready.csv')
print(df.shape)#394,92
#define invasiveness
invasive = ['willing_minimally_invasive_implant', 'willing_scs_trial', 'willing_scs_permanent', 'willing_dbs']
inv = df[invasive]
inv_mean = inv.mean(axis=1)
willing = inv_mean >= 3 #3 and 4 are likely and extremely likely
y = willing.astype(int) # what we predict

#Step 2: Choose features (x)
#making sure to prevent leakage by preventing a feature to have reference to an answer
#ie. the interest in these procedures would of course be willing to have invasive procedures
#pull interested feartures
irls = [c for c in df.columns if c.startswith('irls_Q')]
gender = [c for c in df.columns if c.startswith('gender_')]
race = [c for c in df.columns if c.startswith('race_')]
education = [c for c in df.columns if c.startswith('education')]
employment = [c for c in df.columns if c.startswith('employment')]
living = [c for c in df.columns if c.startswith('living')]
time_of_day = [c for c in df.columns if c.startswith('time_of_day')]
age = ['age']
features = irls + gender + race + education + employment + living + time_of_day + age
X = df[features]
print(X.shape) #394,42 ie 42 interested features

#Step 3: Cross Validation
#test model using 5 fold cross validation due to relatively low n, keeping them stratified (same %willing ~42%)
#and group the pairs that may be the same person based on IP in same fold
groups = df['repeat_group'].fillna(df['response_id']).astype(str)
print(groups.nunique()) #380 which is correct with suspected pairs of answers from same participant
#Part B: set up the splitter
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)#random state fixes the shuffle for reproducibility
for train_idx, test_idx in cv.split(X,y,groups):
    n_test = len(test_idx)
    pct_willing = y.iloc[test_idx].mean()
    print(n_test, pct_willing) #sizes add up to n394, and percentage are close. Stratification and grouping worked

#Step 4: Training
#set hyperparameters
xgb =  xgboost.XGBClassifier(n_estimators = 300, max_depth = 3, learning_rate = 0.05, subsample = 0.8,
                             colsample_bytree = 0.8, random_state = 42) # these have largest effect on overfitting so we are leaving the rest default
logreg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=1000))
#feed it
xgb_aucs = [] #blank AUC score
logreg_aucs = []
xgb_briers = [] #brier: how accurate the probabilities are, lower is better
logreg_briers = []
for seed in range(10): #repeated cross validtion x10
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    #both models train and test on the same folds
    for train_idx,test_idx in cv.split(X,y,groups):
        X_train, X_test = X.iloc[train_idx],X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx],y.iloc[test_idx]

        xgb.fit(X_train,y_train)
        probs = xgb.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, probs)
        xgb_aucs.append(auc)
        xgb_briers.append(brier_score_loss(y_test, probs))

        logreg.fit(X_train, y_train)
        lr_probs = logreg.predict_proba(X_test)[:,1]
        lr_auc = roc_auc_score(y_test, lr_probs)
        logreg_aucs.append(lr_auc)
        logreg_briers.append(brier_score_loss(y_test, lr_probs))

print('XGBoost   mean AUC:', pd.Series(xgb_aucs).mean(), 'SD:', pd.Series(xgb_aucs).std())
print('XGBoost   min:', pd.Series(xgb_aucs).min(), 'max:', pd.Series(xgb_aucs).max()) #0.64, if you pick a willing and unwilling correspondent at random, model ranks
#willing one higher 64% of time. ie modest prediction value #SD = 0.0449(of single fold not auc mean, 0.537-0.747
print('LogReg    mean AUC:', pd.Series(logreg_aucs).mean(), 'SD:', pd.Series(logreg_aucs).std())
print('LogReg    min:', pd.Series(logreg_aucs).min(), 'max:', pd.Series(logreg_aucs).max())
print('Brier     XGBoost:', pd.Series(xgb_briers).mean(), 'LogReg:', pd.Series(logreg_briers).mean(),
      'base rate only:', y.mean() * (1 - y.mean()))

##Step 5, SHAP ie. what matters to for the prediction
xgb.fit(X,y)
explainer = shap.TreeExplainer(xgb)
shap_values = explainer(X)

#Step 6: figure (plotting code lives in figures.py)
fig = shap_summary(shap_values, X, y, xgb_aucs, logreg_aucs, HERE / 'out' / 'shap_summary.png')

#Step 7: tables (code lives in tables.py)
performance_table(xgb_aucs, logreg_aucs, xgb_briers, logreg_briers, y, HERE / 'out' / 'table_performance.csv')
shap_table(shap_values, X, HERE / 'out' / 'table_shap.csv')
ors = odds_ratio_table(X, y, HERE / 'out' / 'table_odds_ratios.csv')
odds_ratio_forest(ors, HERE / 'out' / 'odds_ratio_forest.png')
