"""Figures for the ML_RLS analysis."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap

# Answer labels from RLS_National_Survey_Questionnaire.qsf
LABELS = {
    'irls_Q9': 'Leg/arm discomfort (IRLS 1)',
    'irls_Q10': 'Need to move (IRLS 2)',
    'irls_Q11': 'Little relief from moving (IRLS 3)',
    'irls_Q12': 'Sleep disturbance (IRLS 4)',
    'irls_Q13': 'Daytime tiredness (IRLS 5)',
    'irls_Q14': 'Overall RLS severity (IRLS 6)',
    'irls_Q15': 'Symptom frequency (IRLS 7)',
    'irls_Q16': 'Severity when present (IRLS 8)',
    'irls_Q17': 'Impact on daily activities (IRLS 9)',
    'irls_Q18': 'Mood disturbance (IRLS 10)',
    'irls_total': 'IRLS total score',
    'age': 'Age (years)',
    'gender_1': 'Male',
    'gender_2': 'Female',
    'gender_3': 'Non-binary',
    'gender_4': 'Gender: prefer not to say',
    'race_1': 'White',
    'race_2': 'Black or African American',
    'race_3': 'Hispanic or Latino',
    'race_4': 'Asian',
    'race_5': 'Native American or Native Hawaiian',
    'race_6': 'Race: other',
    'education_1': 'Education: less than high school',
    'education_2': 'Education: high school/GED',
    'education_3': 'Education: associate degree',
    'education_4': "Education: bachelor's degree",
    'education_5': "Education: master's degree",
    'education_6': 'Education: doctoral degree',
    'employment_1': 'Employed full-time',
    'employment_2': 'Employed part-time',
    'employment_3': 'Contract or temporary work',
    'employment_4': 'Retired',
    'employment_5': 'Unemployed',
    'living_1': 'Lives alone',
    'living_2': 'Lives with partner',
    'living_3': 'Lives with extended family',
    'living_4': 'Married',
    'living_5': 'Married with family',
    'time_of_day_1': 'Symptoms in the morning',
    'time_of_day_2': 'Symptoms at mid-day',
    'time_of_day_3': 'Symptoms in the afternoon',
    'time_of_day_4': 'Symptoms in the evening',
    'time_of_day_5': 'Symptoms at night',
    'time_of_day_6': 'Symptoms equal at all times',
}

INK, MUTED, BAR, SURFACE = '#0b0b0b', '#52514e', '#2a78d6', '#fcfcfb'
BAR_DARK = '#184f95'
COMBINED = 'All 10 IRLS items combined'
VALUE_CMAP = LinearSegmentedColormap.from_list('low_high', ['#2a78d6', '#f0efec', '#e34948'])


def shap_summary(shap_values, X, y, xgb_aucs, logreg_aucs, path, top_n=12):
    """Importance bars (left) and SHAP beeswarm (right) for the top features.

    Adds a row for all IRLS items combined: the items overlap, so their separate
    SHAP directions can mislead, while their sum (SHAP values add up) does not.
    """
    irls = [c for c in X.columns if c.startswith('irls_Q')]
    names = [LABELS[c] for c in X.columns] + [COMBINED]
    shap_all = np.column_stack([shap_values.values, shap_values.values[:, [X.columns.get_loc(c) for c in irls]].sum(axis=1)])
    values_all = pd.concat([X, X[irls].sum(axis=1, min_count=len(irls)).rename(COMBINED)], axis=1)
    importance = pd.Series(np.abs(shap_all).mean(axis=0), index=names)
    top = importance.sort_values(ascending=False).head(top_n + 1)
    top_n = len(top)

    fig, (ax_bar, ax_swarm) = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True,
                                           gridspec_kw={'width_ratios': [1, 2.1], 'wspace': 0.04})

    ypos = np.arange(top_n)[::-1]
    ax_bar.barh(ypos, top.values, color=[BAR_DARK if n == COMBINED else BAR for n in top.index], height=0.6)
    for yv, v in zip(ypos, top.values):
        ax_bar.text(v + 0.008, yv, f'{v:.2f}', va='center', fontsize=8.5, color=MUTED)
    ax_bar.set_yticks(ypos, top.index, fontsize=10, color=INK)
    for label in ax_bar.get_yticklabels():
        if label.get_text() == COMBINED:
            label.set_fontweight('bold')
    ax_bar.set_xlabel('Mean |SHAP value|\n(overall importance)', fontsize=9.5, color=MUTED)
    ax_bar.set_xlim(0, top.max() * 1.25)

    rng = np.random.default_rng(0)
    for yv, name in zip(ypos, top.index):
        j = names.index(name)
        sv = shap_all[:, j]
        fv = values_all.iloc[:, j].astype(float)
        lo, hi = fv.quantile(0.05), fv.quantile(0.95)
        scaled = ((fv - lo) / (hi - lo if hi > lo else 1)).clip(0, 1)
        # stack points that share a SHAP value so the density is visible
        stack = pd.Series(sv).groupby(np.round(sv / 0.02)).cumcount().to_numpy()
        jitter = np.where(stack % 2, -(stack // 2 + 1), stack // 2) * 0.035
        jitter = np.clip(jitter, -0.38, 0.38) + rng.uniform(-0.02, 0.02, len(sv))
        missing = fv.isna().to_numpy()
        ax_swarm.scatter(sv[~missing], yv + jitter[~missing], c=scaled[~missing], cmap=VALUE_CMAP,
                         vmin=0, vmax=1, s=11, linewidths=0.25, edgecolors='white')
        ax_swarm.scatter(sv[missing], yv + jitter[missing], color='#898781', s=11)
    ax_swarm.axvline(0, color='#898781', lw=0.8, zorder=0)
    ax_swarm.set_xlabel('SHAP value (log-odds)\n← less likely to be willing      more likely to be willing →',
                        fontsize=9.5, color=MUTED)

    cbar = fig.colorbar(ScalarMappable(cmap=VALUE_CMAP), ax=ax_swarm, fraction=0.025, pad=0.015, ticks=[0, 1])
    cbar.ax.set_yticklabels(['Low', 'High'], fontsize=9, color=MUTED)
    cbar.set_label('Feature value', fontsize=9.5, color=MUTED)
    cbar.outline.set_visible(False)

    for ax in (ax_bar, ax_swarm):
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis='x', color='#e4e3df', lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#c3c2b7')
    ax_bar.tick_params(axis='y', length=0, colors=INK)
    ax_swarm.tick_params(axis='y', length=0)
    ax_bar.set_ylim(-0.6, top_n - 0.4)

    fig.suptitle('What predicts willingness to undergo invasive RLS procedures?',
                 x=0.06, y=1.0, ha='left', fontsize=15, fontweight='bold', color=INK)
    fig.text(0.06, 0.935,
             f'XGBoost, n = {len(X)}  ·  {int(y.sum())} willing ({y.mean():.0%})  ·  '
             f'cross-validated AUC {pd.Series(xgb_aucs).mean():.2f} (logistic regression '
             f'{pd.Series(logreg_aucs).mean():.2f}), 10 × 5-fold\n'
             'Willing = mean rating ≥ 3 (likely) across implanted PNS, SCS trial, permanent SCS and DBS  ·  '
             f'top {top_n - 1} of {X.shape[1]} features shown, plus all IRLS items combined',
             ha='left', va='top', fontsize=10, color=MUTED, linespacing=1.5)
    fig.text(0.06, -0.02,
             'The 10 IRLS items overlap, so the model splits their shared signal and single items can point either way; '
             'read RLS severity from the combined row.\n'
             'Gray dots = missing value.  SHAP describes what the model uses, not causation.',
             ha='left', va='top', fontsize=8.5, color=MUTED, linespacing=1.5)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.84, bottom=0.12)

    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    return fig


OR_GROUPS = [
    ('RLS severity (IRLS)', lambda c: c.startswith('irls_')),
    ('Age and demographics', lambda c: not c.startswith(('irls_', 'time_of_day'))),
    ('When symptoms occur', lambda c: c.startswith('time_of_day')),
]
CRUDE = '#898781'


def odds_ratio_forest(ors, path):
    """Crude vs adjusted odds ratios, one row per feature, grouped."""
    rows = []
    for title, keep in OR_GROUPS:
        rows.append(('header', title))
        rows += [('item', r) for _, r in ors[ors['column'].map(keep)].iterrows()]

    fig, ax = plt.subplots(figsize=(11, 0.34 * len(rows) + 1.6))
    y = len(rows) - 1
    for kind, row in rows:
        if kind == 'header':
            ax.text(-0.02, y, row, transform=ax.get_yaxis_transform(), ha='right', va='center',
                    fontsize=10.5, fontweight='bold', color=INK)
        else:
            ax.text(-0.02, y, f"{row['Feature']}  ", transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=9.5, color=INK,
                    fontweight='bold' if row['column'] == 'irls_total' else 'normal')
            ax.text(-0.02, y - 0.38, f"{row['Comparison']}  ", transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=7.5, color=MUTED)
            for (or_, lo, hi), dy, color, filled in [(row['crude'], 0.17, CRUDE, False),
                                                      (row['adjusted'], -0.17, BAR, True)]:
                ax.plot([lo, hi], [y + dy] * 2, color=color, lw=1.6, solid_capstyle='round')
                ax.plot(or_, y + dy, 'o', ms=6.5, color=color, mfc=color if filled else SURFACE, mew=1.6)
            ax.text(1.02, y, row['Adjusted OR (95% CI)'], transform=ax.get_yaxis_transform(),
                    ha='left', va='center', fontsize=9, color=INK)
        y -= 1

    ax.set_xscale('log')
    ax.axvline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
    ticks = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.set_xlim(0.03, 30)
    ax.set_ylim(-0.8, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xlabel('Odds ratio (log scale)\n← less likely to be willing      more likely to be willing →',
                  fontsize=9.5, color=MUTED)
    ax.text(1.02, len(rows) - 0.4, 'Adjusted OR (95% CI)', transform=ax.get_yaxis_transform(),
            ha='left', va='bottom', fontsize=9.5, fontweight='bold', color=INK)

    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='x', color='#e4e3df', lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')

    legend = [plt.Line2D([], [], color=CRUDE, marker='o', mfc=SURFACE, mew=1.6, lw=1.6,
                         label='Crude (feature alone)'),
              plt.Line2D([], [], color=BAR, marker='o', lw=1.6, label='Adjusted (see footnote)')]
    ax.legend(handles=legend, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=9.5, labelcolor=INK)
    fig.suptitle('Odds of willingness to undergo invasive RLS procedures',
                 x=0.02, y=1.0, ha='left', fontsize=15, fontweight='bold', color=INK)
    fig.text(0.02, -0.01,
             'Logistic regression, complete cases. Categories with fewer than 10 respondents omitted. '
             'Reference: female, White, master’s degree, retired, married.\n'
             'Adjusted: IRLS total, demographics and symptom timing in one model; each IRLS item adjusted for '
             'demographics and symptom timing,\none item at a time (the items overlap too much to share a model).',
             ha='left', va='top', fontsize=8.5, color=MUTED, linespacing=1.5)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.33, right=0.82, top=0.93, bottom=0.07)

    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    return fig
