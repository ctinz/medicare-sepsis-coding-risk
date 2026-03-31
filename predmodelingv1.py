### 7. Predictive Modeling
# Model Preparation
# ---------- 1) Identify DRG groups ----------
SEPSIS_DRG = {'870','871','872'}
CHF_DRG    = {'291','292','293'}   # MCC/CC/noCC flavors; adjust as needed
COPD_DRG   = {'190','191','192'}
PNA_DRG    = {'193','194','195'}
UTI_DRG    = {'689','690','691'}
RF_DRG     = {'189'}               # respiratory failure; expand if you like

def drg_bucket(code):
    c = str(code).zfill(3)
    if c in SEPSIS_DRG: return 'sepsis'
    if c in CHF_DRG:    return 'chf'
    if c in COPD_DRG:   return 'copd'
    if c in PNA_DRG:    return 'pna'
    if c in UTI_DRG:    return 'uti'
    if c in RF_DRG:     return 'rf'
    return 'other'

dfm = df_model.copy()
dfm['DRG_Code'] = dfm['DRG_Code'].astype(str).str.zfill(3)
dfm['drg_bucket'] = dfm['DRG_Code'].map(drg_bucket)

# ---------- 2) Aggregate to hospital level ----------
prov_col = next((c for c in ['Provider_ID','Provider_Id','provider_id','Provider Number','CCN'] if c in dfm.columns), None)
assert prov_col is not None, "No provider ID column found."

# counts by provider × bucket
gb = dfm.groupby([prov_col, 'drg_bucket'])['Total_Discharges'].sum().unstack(fill_value=0)
gb.columns = [f"discharges_{c}" for c in gb.columns]
gb['discharges_total'] = gb.sum(axis=1)

# DRG diversity & entropy (by provider across all DRGs)
drg_counts = (dfm.groupby([prov_col, 'DRG_Code'])['Total_Discharges']
                .sum().reset_index())
div = drg_counts.groupby(prov_col)['DRG_Code'].nunique().rename('n_drg_types')

# entropy of DRG distribution
def shannon_entropy(v):
    v = np.asarray(v, dtype=float)
    s = v.sum()
    if s <= 0: return 0.0
    p = v / s
    p = p[p>0]
    return float(-(p*np.log(p)).sum())
ent = (drg_counts.groupby(prov_col)['Total_Discharges']
       .apply(shannon_entropy).rename('entropy_drg_mix'))

# top-5 DRGs share (excluding sepsis)
tmp = (dfm[dfm['drg_bucket']!='sepsis']
       .groupby([prov_col, 'DRG_Code'])['Total_Discharges'].sum())
top5_share = (tmp.groupby(level=0)
               .apply(lambda s: s.sort_values(ascending=False).head(5).sum() / s.sum()
                      if s.sum()>0 else 0.0)
               .rename('top5_share_excl_sepsis'))

# ---------- 3) Label: high sepsis prevalence (>= 26.9%) ----------
sepsis_n = gb.get('discharges_sepsis', pd.Series(0, index=gb.index))
label = (sepsis_n / gb['discharges_total'].replace(0, np.nan)).fillna(0.0) >= 0.269
y = label.astype(int).rename('high_sepsis')

# ---------- 4) Merge hospital-level structural features ----------
# is_rural, state dummies (if already one-hot, we’ll pick them up)
struct_cols = []
if 'Is_Rural' in dfm.columns:
    struct = dfm[[prov_col, 'Is_Rural']].drop_duplicates(subset=[prov_col]).set_index(prov_col)
    struct_cols.append('Is_Rural')
else:
    struct = pd.DataFrame(index=gb.index)

state_cols = [c for c in dfm.columns if c.startswith('Provider_State_')]
if state_cols:
    states = (dfm[[prov_col] + state_cols].drop_duplicates(subset=[prov_col]).set_index(prov_col))
else:
    states = pd.DataFrame(index=gb.index)

# ---------- 5) Build hospital-level frame ----------
hosp = pd.concat([
    gb, div, ent, top5_share, struct, states
], axis=1).fillna(0.0)

# remove sepsis columns from features (to avoid leakage)
leak_cols = [c for c in hosp.columns if 'sepsis' in c.lower()]
hosp = hosp.drop(columns=leak_cols, errors='ignore')

# Derived size feature
hosp['log_total_discharges'] = np.log1p(hosp['discharges_total'])

# final X/y
X = hosp.copy()
y = y.reindex(X.index).fillna(0).astype(int)

print("Class balance (0=normal, 1=high):", Counter(y))

# ---------- 6) Preprocess & models ----------
num_cols = [c for c in X.columns if X[c].dtype.kind in 'fc']
bin_cols = [c for c in X.columns if X[c].dtype.kind in 'bi' and c not in num_cols]

# scale numeric, pass others
pre = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
], remainder='passthrough')
# Check current data
print(f"Total hospitals in model: {len(X)}")

# Identify hospitals with 0% or 100% sepsis rates
sepsis_n = gb.get('discharges_sepsis', pd.Series(0, index=gb.index))
sepsis_rate = (sepsis_n / gb['discharges_total'].replace(0, np.nan)).fillna(0.0)

# Find extreme hospitals
zero_sepsis = (sepsis_rate == 0)
all_sepsis = (sepsis_rate == 1)
extreme_hospitals = zero_sepsis | all_sepsis

print(f"Hospitals with 0% sepsis: {zero_sepsis.sum()}")
print(f"Hospitals with 100% sepsis: {all_sepsis.sum()}")
print(f"Total extreme hospitals: {extreme_hospitals.sum()}")

# Filter out extreme hospitals
mask = ~extreme_hospitals
X_filtered = X[mask]
y_filtered = y[mask]

print(f"\nAfter filtering:")
print(f"Remaining hospitals: {len(X_filtered)}")
print(f"Class balance: {y_filtered.value_counts()}")
print(f"Percentage positive class: {y_filtered.mean():.1%}")

# Re-check the size distribution
size_bins = pd.qcut(X_filtered['log_total_discharges'], q=5)
print("\nSepsis rate by hospital size (filtered):")
print(pd.crosstab(size_bins, y_filtered, normalize='index'))
# Test model performance WITHOUT size-related features
features_no_size = [col for col in X_filtered.columns 
                   if col not in ['discharges_total', 'log_total_discharges']]

X_no_size = X_filtered[features_no_size]

# Split and train a simple model
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X_no_size, y_filtered, test_size=0.3, random_state=42, stratify=y_filtered
)

# Train model without size
lr_no_size = LogisticRegression(random_state=42, max_iter=1000)
lr_no_size.fit(X_train, y_train)

# Evaluate
y_pred_prob = lr_no_size.predict_proba(X_test)[:, 1]
print("Model performance WITHOUT size features:")
print(f"AUROC: {roc_auc_score(y_test, y_pred_prob):.3f}")

# Compare to model WITH size
X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_filtered, y_filtered, test_size=0.3, random_state=42, stratify=y_filtered
)

lr_with_size = LogisticRegression(random_state=42, max_iter=1000)
lr_with_size.fit(X_train_full, y_train)
y_pred_prob_full = lr_with_size.predict_proba(X_test_full)[:, 1]

print(f"\nModel performance WITH size features:")
print(f"AUROC: {roc_auc_score(y_test, y_pred_prob_full):.3f}")

# Check feature importance without size
coef_df = pd.DataFrame({
    'feature': features_no_size,
    'coefficient': lr_no_size.coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop features predicting high sepsis (without size):")
print(coef_df.head(10))
# Compare entropy between high and low sepsis hospitals
print("DRG Entropy by sepsis coding status:")
print(y_filtered.groupby(y_filtered).apply(
    lambda x: X_filtered.loc[x.index, 'entropy_drg_mix'].describe()
))

# Look at the actual entropy distribution
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Entropy by sepsis status
X_filtered.loc[y_filtered==0, 'entropy_drg_mix'].hist(bins=30, alpha=0.5, label='Normal sepsis', ax=ax1)
X_filtered.loc[y_filtered==1, 'entropy_drg_mix'].hist(bins=30, alpha=0.5, label='High sepsis', ax=ax1)
ax1.set_xlabel('DRG Entropy')
ax1.set_title('DRG Diversity by Sepsis Coding Status')
ax1.legend()

# State effects
state_effects = coef_df[coef_df['feature'].str.contains('Provider_State')]
top_states = state_effects.head(5)['feature'].str.replace('Provider_State_', '')
bottom_states = state_effects.tail(5)['feature'].str.replace('Provider_State_', '')

print("\nTop 5 high-sepsis states:", list(top_states))
print("Bottom 5 low-sepsis states:", list(bottom_states))
# Let's properly align the data
# Get the filtered indices
filtered_indices = X_filtered.index

# Look at high sepsis hospitals
high_sepsis_mask = y_filtered == 1
high_sepsis_indices = y_filtered[high_sepsis_mask].index

# Get the corresponding rows from X_filtered
high_sepsis_data = X_filtered.loc[high_sepsis_indices]
normal_data = X_filtered.loc[y_filtered[y_filtered == 0].index]

# DRG diversity comparison
print("Average DRG diversity:")
print(f"High sepsis hospitals: {high_sepsis_data['n_drg_types'].mean():.1f} unique DRGs")
print(f"Normal hospitals: {normal_data['n_drg_types'].mean():.1f} unique DRGs")

# Disease mix analysis
disease_cols = ['discharges_chf', 'discharges_copd', 'discharges_pna', 
                'discharges_uti', 'discharges_rf', 'discharges_other']

print("\nDisease mix proportions:")
for col in disease_cols:
    if col in high_sepsis_data.columns:
        # use numeric conversion to avoid object dtype issues and guard against division by zero
        high_num = pd.to_numeric(high_sepsis_data[col], errors='coerce')
        high_total = pd.to_numeric(high_sepsis_data['discharges_total'], errors='coerce')
        normal_num = pd.to_numeric(normal_data[col], errors='coerce')
        normal_total = pd.to_numeric(normal_data['discharges_total'], errors='coerce')

        # compute per-hospital proportions, drop invalid results, then take mean
        high_props = (high_num / high_total).replace([np.inf, -np.inf], np.nan).dropna()
        normal_props = (normal_num / normal_total).replace([np.inf, -np.inf], np.nan).dropna()

        high_prop = high_props.mean() if len(high_props) > 0 else 0.0
        normal_prop = normal_props.mean() if len(normal_props) > 0 else 0.0

        print(f"{col.replace('discharges_', '')}:")
        print(f"  High sepsis: {high_prop:.1%} | Normal: {normal_prop:.1%}")

# State analysis - count hospitals by state
print("\n\nHigh sepsis hospitals by state (top 10):")
state_cols = [col for col in X_filtered.columns if col.startswith('Provider_State_')]
state_counts = {}
for state_col in state_cols:
    state = state_col.replace('Provider_State_', '')
    # ensure the columns are numeric (e.g., 0/1) before summing
    count_high = pd.to_numeric(high_sepsis_data.get(state_col, pd.Series(dtype=float)), errors='coerce').sum()
    count_total = pd.to_numeric(X_filtered.get(state_col, pd.Series(dtype=float)), errors='coerce').sum()
    # guard: if count_total is nan or zero, skip
    if pd.notna(count_total) and count_total > 0:
        state_counts[state] = (int(count_high), int(count_total), float(count_high) / float(count_total))

# Sort by rate
sorted_states = sorted(state_counts.items(), key=lambda x: x[1][2], reverse=True)
for state, (high, total, rate) in sorted_states[:10]:
    print(f"{state}: {high}/{total} = {rate:.1%}")
# Get Maine hospitals
maine_mask = X_filtered['Provider_State_ME'] == 1
maine_hospitals = X_filtered[maine_mask]

# Get their sepsis coding status
maine_y = y_filtered[maine_mask]

# Get the full data for Maine hospitals
maine_data = df_processed[df_processed['Provider_State'] == 'ME'].copy()

# Calculate sepsis rates for display
maine_sepsis = maine_data[maine_data['DRG_Code'].isin([870, 871, 872])].groupby('Provider_Id').agg({
    'Total_Discharges': 'sum',
    'Provider_Name': 'first',
    'Provider_City': 'first'
}).rename(columns={'Total_Discharges': 'Sepsis_Discharges'})

maine_total = maine_data.groupby('Provider_Id').agg({
    'Total_Discharges': 'sum',
    'DRG_Code': 'nunique'
}).rename(columns={'DRG_Code': 'Unique_DRGs'})

maine_combined = maine_total.merge(maine_sepsis, on='Provider_Id', how='left')
maine_combined['Sepsis_Discharges'].fillna(0, inplace=True)
maine_combined['Sepsis_Rate'] = maine_combined['Sepsis_Discharges'] / maine_combined['Total_Discharges']

# Flag high sepsis (using your 26.9% threshold)
maine_combined['High_Sepsis'] = maine_combined['Sepsis_Rate'] >= 0.269

# Sort by sepsis rate
maine_combined = maine_combined.sort_values('Sepsis_Rate', ascending=False)

print("Maine Hospitals with High Sepsis Coding Rates (≥26.9%):")
print("-" * 80)
high_sepsis_maine = maine_combined[maine_combined['High_Sepsis']]
for idx, row in high_sepsis_maine.iterrows():
    print(f"{row['Provider_Name']}, {row['Provider_City']}")
    print(f"  Sepsis Rate: {row['Sepsis_Rate']:.1%} | DRGs: {row['Unique_DRGs']} | Total Discharges: {row['Total_Discharges']}")
    print()

print(f"\nTotal: {len(high_sepsis_maine)} out of {len(maine_combined)} Maine hospitals")
#### 7.1 Logistic Regression
logit = Pipeline([
    ('prep', pre),
    ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga', penalty='l2'))
])
#### 7.2 HistGradientBoostingClassifier
hgbc = Pipeline([
    ('prep', pre),
    ('clf', HistGradientBoostingClassifier(
        learning_rate=0.06, max_depth=None, max_bins=255,
        min_samples_leaf=50, l2_regularization=0.0, random_state=42))
])
#### 7.3 Gradient Boosting Classifier
gbc = Pipeline([
    ('prep', pre),
    ('clf', GradientBoostingClassifier(
        learning_rate=0.05, n_estimators=400, max_depth=3, random_state=42))
])
cal_gbc = CalibratedClassifierCV(
    estimator=gbc,   # <— not base_estimator
    cv=3,
    method='isotonic'   # fallback to 'sigmoid' if isotonic complains
)
#### 7.4 Models Evaluation
def evaluate(model, X, y, name):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(model, X, y, cv=skf, method='predict_proba')[:,1]
    auroc = roc_auc_score(y, proba)
    auprc = average_precision_score(y, proba)

    # choose threshold by maximizing F1 on the pooled CV predictions
    precision, recall, thresh = precision_recall_curve(y, proba)
    f1s = 2*precision*recall / (precision+recall + 1e-9)
    best_idx = int(np.nanargmax(f1s))
    best_thr = 0 if best_idx>=len(thresh) else thresh[best_idx]
    yhat = (proba >= best_thr).astype(int)
    f1 = f1_score(y, yhat)

    return {'model': name, 'auroc': auroc, 'auprc': auprc, 'best_thr': float(best_thr), 'f1': f1}

results = []
results.append(evaluate(logit, X, y, "Logistic (L2, balanced)"))
results.append(evaluate(hgbc, X, y, "HistGBClassifier"))
results.append(evaluate(cal_gbc, X, y, "Calibrated GBoost"))

pd.DataFrame(results)
# 1. Check class balance
print("Class balance:")
print(y.value_counts())
print(f"Percentage positive class: {y.mean():.1%}")

# 2. Check if certain hospitals are too predictable
# Group by key features and check separation
print("\nSepsis rate by hospital size (log discharges):")
size_bins = pd.qcut(X['log_total_discharges'], q=5)
print(pd.crosstab(size_bins, y, normalize='index'))

# 3. Check feature importance from your best model
if hasattr(hgbc, 'feature_importances_'):
    feat_imp = pd.DataFrame({
        'feature': X.columns,
        'importance': hgbc.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 10 most important features:")
    print(feat_imp.head(10))

# 4. Check for data leakage in the groupby
# Make sure sepsis isn't included in 'other' category
print("\nVerify disease categories:")
print("Do these sum to total (excluding sepsis)?")
disease_cols = ['discharges_chf', 'discharges_copd', 'discharges_other', 
                'discharges_pna', 'discharges_rf', 'discharges_uti']
X['disease_sum'] = X[disease_cols].sum(axis=1)
print((X['disease_sum'] == X['discharges_total']).value_counts())
# keep the same CV settings used in evaluate()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def confusion_for(model, X, y, thr, name):
    # pooled CV probabilities, then threshold
    proba = cross_val_predict(model, X, y, cv=skf, method='predict_proba')[:, 1]
    yhat = (proba >= thr).astype(int)

    cm = confusion_matrix(y, yhat)
    tn, fp, fn, tp = cm.ravel()
    cm_df = pd.DataFrame(cm, index=['Actual 0','Actual 1'], columns=['Pred 0','Pred 1'])

    print(f"\n=== {name} @ threshold={thr:.2f} ===")
    print(cm_df)
    print("\nMetrics:")
    # helpful rates
    tpr = tp / (tp + fn) if (tp + fn) else np.nan  # recall / sensitivity
    tnr = tn / (tn + fp) if (tn + fp) else np.nan  # specificity
    ppv = tp / (tp + fp) if (tp + fp) else np.nan  # precision
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    acc = (tp + tn) / (tp + tn + fp + fn)
    print(f"Accuracy: {acc:.3f} | Precision: {ppv:.3f} | Recall: {tpr:.3f} | Specificity: {tnr:.3f} | NPV: {npv:.3f}")

    # optional: normalized confusion matrix (row-normalized)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cmn_df = pd.DataFrame(np.round(cm_norm, 3), index=['Actual 0','Actual 1'], columns=['Pred 0','Pred 1'])
    print("\nRow-normalized confusion matrix:")
    print(cmn_df)

    return cm_df, cmn_df

# Use tuned thresholds from the results table
thr_logit = 0.63
thr_hgb   = 0.39
thr_calgb = 0.46

_ = confusion_for(logit, X, y, thr_logit, "Logistic (L2, balanced)")
_ = confusion_for(hgbc, X, y, thr_hgb, "HistGBClassifier")
_ = confusion_for(cal_gbc, X, y, thr_calgb, "Calibrated GBoost")
# Fit once on full hospital frame (OK for interpretation since CV already used for metrics)
hgbc.fit(X, y)

imp = permutation_importance(hgbc, X, y, n_repeats=5, random_state=42)
imp_df = (pd.DataFrame({'feature': X.columns, 'importance': imp.importances_mean})
            .sort_values('importance', ascending=False))
print(imp_df.head(20))

# Partial dependence for top numeric drivers
top_numeric = [c for c in imp_df['feature'] if c in ['log_total_discharges','n_drg_types','entropy_drg_mix','top5_share_excl_sepsis']][:3]
for feat in top_numeric:
    PartialDependenceDisplay.from_estimator(hgbc, X, [feat])
    plt.tight_layout(); plt.show()
proba_hgb = cross_val_predict(hgbc, X, y, cv=skf, method='predict_proba')[:,1]
prec, rec, thr = precision_recall_curve(y, proba_hgb)
f1 = 2*prec*rec/(prec+rec+1e-9)

# Table of useful operating points
pts = pd.DataFrame({'thr': np.r_[thr, np.nan], 'precision':prec, 'recall':rec, 'f1':np.r_[f1[:-1], np.nan]})
print(pts.iloc[::max(1,len(pts)//10), :])  # sample rows
def subgroup_metrics(mask, name, proba, thr):
    y_sub = y[mask]
    yhat = (proba[mask] >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_sub, yhat).ravel()
    prec = tp/(tp+fp) if tp+fp else np.nan
    rec  = tp/(tp+fn) if tp+fn else np.nan
    spec = tn/(tn+fp) if tn+fp else np.nan
    return pd.Series({'n':len(y_sub),'precision':prec,'recall':rec,'specificity':spec})

# Example: bins by discharges, rural flag
bins = pd.qcut(X['discharges_total'], q=4, duplicates='drop')
proba_hgb = cross_val_predict(hgbc, X, y, cv=skf, method='predict_proba')[:,1]

rows = []
for b in bins.unique():
    rows.append(subgroup_metrics(bins==b, f'size_bin={b}', proba_hgb, 0.39).rename(str(b)))
if 'Is_Rural' in X.columns:
    rows.append(subgroup_metrics(X['Is_Rural']==1, 'rural=1', proba_hgb, 0.39).rename('rural=1'))
    rows.append(subgroup_metrics(X['Is_Rural']==0, 'rural=0', proba_hgb, 0.39).rename('rural=0'))

subg = pd.DataFrame(rows)
print(subg)

pred_hgb = pd.DataFrame({
    'provider': X.index,
    'proba_high_sepsis': proba_hgb
}).set_index('provider')

ranked = (pred_hgb.join(hosp[['discharges_total','n_drg_types']], how='left')
          .query('discharges_total >= 200')
          .sort_values('proba_high_sepsis', ascending=False))

ranked.head(25).to_csv("high_sepsis_review_top25.csv")
print(ranked.head(10))

# Top Linear Regression Coefficients
logit.fit(X, y)
coef_df = pd.DataFrame({
    'feature': X.columns,
    'coefficient': logit.named_steps['clf'].coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)
print("\nTop 10 Logistic Regression Coefficients:")
print(coef_df.head(10))
from sklearn.exceptions import NotFittedError

# HGB model feature importance list
try:
    imp = permutation_importance(hgbc, X, y, n_repeats=5, random_state=42)
except NotFittedError:
    print("hgbc pipeline not fitted yet — fitting on full data before computing permutation importance.")
    hgbc.fit(X, y)
    imp = permutation_importance(hgbc, X, y, n_repeats=5, random_state=42)

imp_df = (pd.DataFrame({'feature': X.columns, 'importance': imp.importances_mean})
            .sort_values('importance', ascending=False))
print("\nTop 10 features by permutation importance:")
print(imp_df.head(10))
# Logistic Regression Coefficients
try:
    logit.fit(X, y)
except NotFittedError:
    print("logit pipeline not fitted yet — fitting on full data before computing coefficients.")
    logit.fit(X, y)
coef_df = pd.DataFrame({
    'feature': X.columns,
    'coefficient': logit.named_steps['clf'].coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)
print("\nTop 10 Logistic Regression Coefficients:")
print(coef_df.head(10))