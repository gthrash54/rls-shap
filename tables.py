"""Results tables for the ML_RLS analysis."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from figures import LABELS

# Who the sentence is about when a feature is high (continuous) or present (yes/no).
SUBJECTS = {
    'irls_Q9': 'Patients with more leg/arm discomfort',
    'irls_Q10': 'Patients with a stronger need to move',
    'irls_Q11': 'Patients with less relief from moving',
    'irls_Q12': 'Patients with worse sleep disturbance',
    'irls_Q13': 'Patients with more daytime tiredness',
    'irls_Q14': 'Patients rating their overall RLS as more severe',
    'irls_Q15': 'Patients with more frequent symptoms',
    'irls_Q16': 'Patients with more severe symptoms when present',
    'irls_Q17': 'Patients with greater impact on daily activities',
    'irls_Q18': 'Patients with more mood disturbance',
    'age': 'Older patients',
    'gender_1': 'Male patients',
    'gender_2': 'Female patients',
    'gender_3': 'Non-binary patients',
    'gender_4': 'Patients who preferred not to state gender',
    'race_1': 'White patients',
    'race_2': 'Black or African American patients',
    'race_3': 'Hispanic or Latino patients',
    'race_4': 'Asian patients',
    'race_5': 'Native American or Native Hawaiian patients',
    'race_6': 'Patients of other races',
    'education_1': 'Patients with less than a high school education',
    'education_2': 'Patients with a high school diploma/GED',
    'education_3': 'Patients with an associate degree',
    'education_4': "Patients with a bachelor's degree",
    'education_5': "Patients with a master's degree",
    'education_6': 'Patients with a doctoral degree',
    'employment_1': 'Patients employed full-time',
    'employment_2': 'Patients employed part-time',
    'employment_3': 'Patients in contract or temporary work',
    'employment_4': 'Retired patients',
    'employment_5': 'Unemployed patients',
    'living_1': 'Patients living alone',
    'living_2': 'Patients living with a partner',
    'living_3': 'Patients living with extended family',
    'living_4': 'Married patients',
    'living_5': 'Patients married with family',
    'time_of_day_1': 'Patients with morning symptoms',
    'time_of_day_2': 'Patients with mid-day symptoms',
    'time_of_day_3': 'Patients with afternoon symptoms',
    'time_of_day_4': 'Patients with evening symptoms',
    'time_of_day_5': 'Patients with night-time symptoms',
    'time_of_day_6': 'Patients with symptoms equally at all times',
}

NEGLIGIBLE = 0.02   # mean |SHAP| below this barely moves any prediction
CONSISTENT = 0.3    # |correlation| between feature value and SHAP needed to call a direction
RARE = 20           # yes/no features held by fewer people get a caution


def performance_table(xgb_aucs, logreg_aucs, xgb_briers, logreg_briers, y, path):
    """Cross-validated AUC and Brier score per model, the paired difference, and a base-rate reference."""
    rows = []
    for name, auc, brier in [('XGBoost', xgb_aucs, xgb_briers),
                             ('Logistic regression', logreg_aucs, logreg_briers)]:
        auc, brier = pd.Series(auc), pd.Series(brier)
        rows.append({'Model': name, 'Mean AUC': auc.mean(), 'AUC SD': auc.std(),
                     'AUC min': auc.min(), 'AUC max': auc.max(),
                     'Mean Brier': brier.mean(), 'Brier SD': brier.std(), 'Folds': len(auc), 'Note': ''})
    d_auc = pd.Series(xgb_aucs) - pd.Series(logreg_aucs)
    d_brier = pd.Series(xgb_briers) - pd.Series(logreg_briers)
    rows.append({'Model': 'Difference (XGBoost - logistic regression)', 'Mean AUC': d_auc.mean(),
                 'AUC SD': d_auc.std(), 'AUC min': d_auc.min(), 'AUC max': d_auc.max(),
                 'Mean Brier': d_brier.mean(), 'Brier SD': d_brier.std(), 'Folds': len(d_auc),
                 'Note': f'XGBoost higher AUC in {int((d_auc > 0).sum())} of {len(d_auc)} folds; '
                         'folds share respondents, so no p-value is given'})
    rows.append({'Model': 'Base rate only (reference)', 'Mean AUC': 0.5, 'Mean Brier': y.mean() * (1 - y.mean()),
                 'Note': f'Predicts {y.mean():.0%} willing for everyone; a useful model should beat its Brier'})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(path, index=False)
    return table


def _direction(values, shap_col):
    """+1 if high values push toward willing, -1 if away, 0 if no consistent pattern."""
    ok = values.notna().to_numpy()
    v, s = values[ok].astype(float), shap_col[ok]
    if v.nunique() < 2:
        return 0
    r = np.corrcoef(v, s)[0, 1]
    if np.isnan(r) or abs(r) < CONSISTENT:
        return 0
    return 1 if r > 0 else -1


def _interpret(subject, importance, sign, n_yes):
    if importance < NEGLIGIBLE:
        return 'Little to no effect on predictions.'
    if sign == 0:
        return 'Influences predictions, but with no consistent direction.'
    word = 'more' if sign > 0 else 'less'
    sentence = f'{subject} were predicted to be {word} willing to undergo invasive procedures.'
    if n_yes is not None and n_yes < RARE:
        sentence += f' Based on only {n_yes} respondents; interpret with caution.'
    return sentence


def shap_table(shap_values, X, path):
    """Every feature ranked by mean |SHAP|, with direction and a plain-language reading."""
    rows = []
    for j, col in enumerate(X.columns):
        values = X[col]
        sv = shap_values.values[:, j]
        importance = np.abs(sv).mean()
        binary = set(values.dropna().unique()) <= {0, 1}
        n_yes = int((values == 1).sum()) if binary else None
        sign = _direction(values, sv)
        if col.startswith('irls_Q'):
            direction = 'See combined IRLS row'
            reading = ('Overlaps with the other IRLS items, so the model splits their shared signal and this '
                       "item's separate direction is unreliable. See the combined IRLS row, and the odds-ratio "
                       "table for this item's own association.")
        elif importance < NEGLIGIBLE or sign == 0:
            direction, reading = '-', _interpret(SUBJECTS[col], importance, sign, n_yes)
        else:
            direction = f"{'Yes' if binary else 'Higher'} -> {'more' if sign > 0 else 'less'} willing"
            reading = _interpret(SUBJECTS[col], importance, sign, n_yes)
        rows.append({'Feature': LABELS[col], 'Mean |SHAP|': importance, 'Direction': direction,
                     'Interpretation': reading})

    table = pd.DataFrame(rows).sort_values('Mean |SHAP|', ascending=False)
    table.insert(0, 'Rank', range(1, len(table) + 1))

    irls_cols = [j for j, c in enumerate(X.columns) if c.startswith('irls_Q')]
    irls_sv = shap_values.values[:, irls_cols].sum(axis=1)
    irls_sign = _direction(X.iloc[:, irls_cols].sum(axis=1), irls_sv)
    combined = pd.DataFrame([{
        'Rank': '', 'Feature': 'All 10 IRLS items combined', 'Mean |SHAP|': np.abs(irls_sv).mean(),
        'Direction': f"Higher -> {'more' if irls_sign > 0 else 'less'} willing" if irls_sign else '-',
        'Interpretation': _interpret('Patients with more severe RLS overall (IRLS total)',
                                     np.abs(irls_sv).mean(), irls_sign, None),
    }])
    table = pd.concat([combined, table], ignore_index=True)
    table['Mean |SHAP|'] = table['Mean |SHAP|'].round(3)
    table.to_csv(path, index=False)
    return table


# Most common answer in each group; the other answers are compared against it.
REFERENCE = {'gender': 'gender_2', 'race': 'race_1', 'education': 'education_5',
             'employment': 'employment_4', 'living': 'living_4'}
UNITS = {'gender': 'vs. female', 'race': 'vs. White', 'education': "vs. master's degree",
         'employment': 'vs. retired', 'living': 'vs. married', 'time_of_day': 'vs. not reported'}
MIN_YES = 10   # yes/no features held by fewer people are left out (too few to estimate)


def _or_ci(model, col):
    lo, hi = np.exp(model.conf_int().loc[col])
    return np.exp(model.params[col]), lo, hi


def _fmt(or_, lo, hi):
    return f'{or_:.2f} ({lo:.2f}-{hi:.2f})'


def _fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def odds_ratio_table(X, y, path):
    """Crude and adjusted odds ratios from logistic regression (complete cases).

    The 10 IRLS items overlap too much to share one model (their ORs split and can flip sign), so:
      - main model: IRLS total + demographics + symptom timing; gives the total, demographic and timing ORs
      - each IRLS item: its own model with demographics + symptom timing, one item at a time
    Saves the formatted table; the returned frame also holds the numbers for the forest plot.
    """
    binary = [c for c in X.columns if set(X[c].dropna().unique()) <= {0, 1}]
    rare = [c for c in binary if X[c].sum() < MIN_YES]
    items = [c for c in X.columns if c.startswith('irls_Q')]
    covariates = [c for c in X.columns if c not in rare and c not in REFERENCE.values() and c not in items]

    data = X[items + covariates].copy()
    data['age'] = data['age'] / 10
    data['irls_total'] = X[items].sum(axis=1) / 5
    complete = data.notna().all(axis=1)
    data, outcome = data[complete], y[complete]

    def fit(cols):
        return sm.Logit(outcome, sm.add_constant(data[cols])).fit(disp=0)

    main = fit(['irls_total'] + covariates)
    rows = []
    for col in ['irls_total'] + items + covariates:
        if col == 'irls_total':
            unit, adjusted, note = 'per 5-point increase (0-40)', main, 'demographics, symptom timing'
        elif col in items:
            unit, adjusted = 'per 1-point increase (0-4)', fit([col] + covariates)
            note = 'demographics, symptom timing (one item at a time)'
        else:
            unit = 'per 10 years' if col == 'age' else UNITS[col.rsplit('_', 1)[0]]
            adjusted, note = main, 'IRLS total, other demographics, symptom timing'
        group = col.rsplit('_', 1)[0]
        if col in covariates and group in REFERENCE:
            crude_cols = [c for c in covariates if c.rsplit('_', 1)[0] == group]
        else:
            crude_cols = [col]
        c, a = _or_ci(fit(crude_cols), col), _or_ci(adjusted, col)
        rows.append({'Feature': LABELS[col], 'Comparison': unit,
                     'Crude OR (95% CI)': _fmt(*c), 'Adjusted OR (95% CI)': _fmt(*a),
                     'Adjusted p': _fmt_p(adjusted.pvalues[col]), 'Adjusted for': note,
                     'column': col, 'crude': c, 'adjusted': a})
    table = pd.DataFrame(rows)
    table.drop(columns=['column', 'crude', 'adjusted']).to_csv(path, index=False)
    print(f'Odds ratios: n = {len(data)} complete cases, {int(outcome.sum())} willing. '
          f'Left out (<{MIN_YES} respondents, counted with the reference group): '
          f'{", ".join(LABELS[c] for c in rare)}')
    return table
