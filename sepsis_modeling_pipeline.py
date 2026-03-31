
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Set

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.utils import check_random_state
from joblib import Memory
import joblib
import os
import json

SEED: int = 42
DEFAULT_SEPSIS_DRGS = [870, 871, 872]
MIN_DISCHARGES_PER_PROVIDER = 30

# -------------------------------
# Utilities
# -------------------------------
def _clean_currency(obj: pd.Series) -> pd.Series:
    if obj.dtype == 'O':
        return pd.to_numeric(obj.astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
    return obj

def _log1p_array(X: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(X.astype(float), a_min=0, a_max=None))

# -------------------------------
# Dataset build
# -------------------------------
def build_provider_dataset(
    df_raw: pd.DataFrame,
    sepsis_drgs: Optional[List[int]] = None,
    sepsis_threshold: Optional[float] = 0.269,
    min_discharges: int = MIN_DISCHARGES_PER_PROVIDER,
    drop_states: Optional[List[str]] = None,
    exclude_sepsis_from_features: bool = True,
    drop_extreme_providers: bool = True,     # drop 0% and 100% sepsis-rate providers
) -> pd.DataFrame:
    """Aggregate to provider-level and build target.

    Required (case-insensitive):
      Provider_Id, Provider_State, DRG_Code, DRG_Definition, Total_Discharges,
      Average_Total_Payments, Average_Medicare_Payments, Average_Covered_Charges
    Optional:
      Provider_RUCA_Desc, Provider_RUCA, Total_Payment_Volume, Payment_Ratio,
      Payment_Category, Is_Payment_Outlier
    """
    sepsis_drgs = sepsis_drgs or DEFAULT_SEPSIS_DRGS

    cmap = {c.lower(): c for c in df_raw.columns}
    def has(col): return col.lower() in cmap
    def col(col): return cmap[col.lower()]

    required = [
        'Provider_Id','Provider_State',
        'DRG_Code','DRG_Definition','Total_Discharges',
        'Average_Total_Payments','Average_Medicare_Payments','Average_Covered_Charges'
    ]
    missing = [c for c in required if not has(c)]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df_raw.copy()

    for c in ['Total_Discharges','Average_Total_Payments','Average_Medicare_Payments','Average_Covered_Charges','DRG_Code']:
        df[col(c)] = _clean_currency(df[col(c)])

    if drop_states:
        df = df[~df[col('Provider_State')].isin([s.upper() for s in drop_states])].copy()

    df['is_sepsis_drg'] = df[col('DRG_Code')].isin(sepsis_drgs).astype(int)

    gb = df.groupby(col('Provider_Id'), as_index=False)
    prov = gb.agg({
        col('Provider_State'): lambda s: s.mode().iat[0] if len(s.mode()) else s.iloc[0],
        col('Total_Discharges'): 'sum'
    }).rename(columns={
        col('Provider_State'): 'Provider_State',
        col('Total_Discharges'): 'provider_total_discharges'
    })

    if has('Provider_RUCA_Desc'):
        prov = prov.merge(df[[col('Provider_Id'), col('Provider_RUCA_Desc')]].drop_duplicates(col('Provider_Id')),
                          left_on=col('Provider_Id'), right_on=col('Provider_Id'), how='left')
        prov.rename(columns={col('Provider_RUCA_Desc'):'Provider_RUCA_Desc'}, inplace=True)
    if has('Provider_RUCA'):
        prov = prov.merge(df[[col('Provider_Id'), col('Provider_RUCA')]].drop_duplicates(col('Provider_Id')),
                          left_on=col('Provider_Id'), right_on=col('Provider_Id'), how='left')
        prov.rename(columns={col('Provider_RUCA'):'Provider_RUCA'}, inplace=True)

    sepsis_counts = df[df['is_sepsis_drg'] == 1].groupby(col('Provider_Id'))[col('Total_Discharges')].sum().rename('sepsis_discharges')
    prov = prov.merge(sepsis_counts, left_on=col('Provider_Id'), right_index=True, how='left')
    prov['sepsis_discharges'] = prov['sepsis_discharges'].fillna(0)

    prov['sepsis_rate'] = np.where(prov['provider_total_discharges'] > 0,
                                   prov['sepsis_discharges'] / prov['provider_total_discharges'],
                                   0.0)

    if drop_extreme_providers:
        prov = prov[(prov['sepsis_rate'] > 0.0) & (prov['sepsis_rate'] < 1.0)].copy()

    feature_base = df[df['is_sepsis_drg'] == 0] if exclude_sepsis_from_features else df

    base_agg = feature_base.groupby(col('Provider_Id')).agg({
        col('DRG_Definition'): 'nunique',
        col('Average_Total_Payments'): ['mean','median','std'],
        col('Average_Medicare_Payments'): ['mean','median','std'],
        col('Average_Covered_Charges'): ['mean','median','std'],
        col('Total_Discharges'): ['mean','median','std','sum']
    })
    base_agg.columns = ['_'.join(c).strip() for c in base_agg.columns.values]
    base_agg = base_agg.rename(columns={
        f"{col('DRG_Definition')}_nunique": 'drg_diversity_excl',
        f"{col('Total_Discharges')}_sum": 'total_discharges_excl_sepsis'   # will be BLACKLISTED downstream
    }).reset_index().rename(columns={col('Provider_Id'):'Provider_Id'})

    prov = prov.merge(base_agg, on='Provider_Id', how='left')

    opt_numeric = []
    if has('Total_Payment_Volume'): opt_numeric.append(col('Total_Payment_Volume'))
    if has('Payment_Ratio'): opt_numeric.append(col('Payment_Ratio'))
    if has('Is_Payment_Outlier'): opt_numeric.append(col('Is_Payment_Outlier'))

    if len(opt_numeric):
        add_agg = feature_base.groupby(col('Provider_Id')).agg({c: ['mean','median','std','sum'] for c in opt_numeric})
        add_agg.columns = ['_'.join(c).strip() for c in add_agg.columns.values]
        add_agg = add_agg.reset_index().rename(columns={col('Provider_Id'):'Provider_Id'})
        prov = prov.merge(add_agg, on='Provider_Id', how='left')
        if has('Is_Payment_Outlier'):
            denom = feature_base.groupby(col('Provider_Id'))[col('Is_Payment_Outlier')].count().rename('rows_count')
            numer = feature_base.groupby(col('Provider_Id'))[col('Is_Payment_Outlier')].sum().rename('outlier_rows')
            share = (numer / denom).replace([np.inf, np.nan], 0.0).rename('share_payment_outlier')
            prov = prov.merge(share, left_on='Provider_Id', right_index=True, how='left')

    if has('Payment_Category'):
        pc = (feature_base
              .groupby([col('Provider_Id'), col('Payment_Category')])[col('Total_Discharges')]
              .sum()
              .reset_index())
        totals = pc.groupby(col('Provider_Id'))[col('Total_Discharges')].sum().rename('prov_total')
        pc = pc.merge(totals, on=col('Provider_Id'))
        pc['prop'] = np.where(pc['prov_total']>0, pc[col('Total_Discharges')]/pc['prov_total'], 0.0)
        pc_pivot = pc.pivot(index=col('Provider_Id'), columns=col('Payment_Category'), values='prop').fillna(0.0)
        pc_pivot.columns = [f"paycat_prop__{str(c)}" for c in pc_pivot.columns]
        pc_pivot = pc_pivot.reset_index().rename(columns={col('Provider_Id'):'Provider_Id'})
        prov = prov.merge(pc_pivot, on='Provider_Id', how='left')

    prov.fillna(0, inplace=True)
    prov = prov[prov['provider_total_discharges'] >= max(0, min_discharges)].copy()

    if sepsis_threshold is None:
        sepsis_threshold = np.nanpercentile(prov['sepsis_rate'], 75)
    prov['is_high_sepsis'] = (prov['sepsis_rate'] >= float(sepsis_threshold)).astype(int)

    cols_front = ['Provider_Id','Provider_State']
    if 'Provider_RUCA_Desc' in prov.columns: cols_front.append('Provider_RUCA_Desc')
    if 'Provider_RUCA' in prov.columns: cols_front.append('Provider_RUCA')
    cols_front += ['provider_total_discharges','sepsis_discharges','sepsis_rate','is_high_sepsis']
    other_cols = [c for c in prov.columns if c not in cols_front]
    provider_df = prov[cols_front + other_cols].reset_index(drop=True)
    return provider_df

# -------------------------------
# Split + preprocessing
# -------------------------------
def _detect_feature_sets(provider_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    id_like: Set[str] = {'Provider_Id'}
    target_like: Set[str] = {'is_high_sepsis','sepsis_rate','sepsis_discharges'}
    leakage_blocklist: Set[str] = {'total_discharges_excl_sepsis'}  # critical fix
    cat_candidates: List[str] = [c for c in ['Provider_State','Provider_RUCA_Desc','Provider_RUCA'] if c in provider_df.columns]

    numeric_features = [c for c in provider_df.columns
                        if c not in id_like
                        and c not in target_like
                        and c not in leakage_blocklist
                        and c not in cat_candidates
                        and pd.api.types.is_numeric_dtype(provider_df[c])]
    return numeric_features, cat_candidates

def make_train_test_split(
    provider_df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = SEED,
    persist_path: Optional[str] = None
):
    rng = check_random_state(seed)
    y = provider_df['is_high_sepsis'].astype(int).values
    provider_ids = provider_df['Provider_Id']

    numeric_features, categorical_features = _detect_feature_sets(provider_df)

    num_pipeline = Pipeline([
        ('log1p', FunctionTransformer(_log1p_array, validate=False)),
        ('scaler', StandardScaler())
    ])
    preproc = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='drop'
    )

    X = provider_df[numeric_features + categorical_features]

    if persist_path and os.path.exists(persist_path):
        with open(persist_path, 'r', encoding='utf-8') as f:
            saved = json.load(f)
        # after: saved = json.load(f)
        train_idx = np.array(saved["train_idx"])
        test_idx  = np.array(saved["test_idx"])

        # if indices don't fit current X, regenerate and overwrite
        if train_idx.max() >= len(X) or test_idx.max() >= len(X):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = next(sss.split(X, y))
            with open(persist_path, "w", encoding="utf-8") as f:
                json.dump({"train_idx": train_idx.tolist(), "test_idx": test_idx.tolist()}, f)

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y[train_idx], y[test_idx]
    train_ids, test_ids = provider_ids.iloc[train_idx].reset_index(drop=True), provider_ids.iloc[test_idx].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, train_ids, test_ids, preproc

# -------------------------------
# Modeling with FAST/BALANCED/THOROUGH modes
# -------------------------------
def _cv(seed: int = SEED, n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

def _evaluate(y_true, y_proba, y_pred, model_name: str) -> Dict[str, float]:
    return {
        'model': model_name,
        'roc_auc': roc_auc_score(y_true, y_proba),
        'pr_auc': average_precision_score(y_true, y_proba),
        'f1': f1_score(y_true, y_pred),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'brier': brier_score_loss(y_true, y_proba),
        'log_loss': log_loss(y_true, np.column_stack([1 - y_proba, y_proba]), labels=[0,1])
    }

def run_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_ids: pd.Series,
    test_ids: pd.Series,
    preproc: ColumnTransformer,
    seed: int = SEED,
    save_models: bool = True,
    outdir: str = 'sepsis_models',
    mode: str = 'fast',            # 'fast' | 'balanced' | 'thorough'
    cv_splits: Optional[int] = None,
    calibrate_best: bool = True,   # calibrate only the best model
    calibration_method: str = 'sigmoid'  # 'sigmoid' is faster than 'isotonic'
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    os.makedirs(outdir, exist_ok=True)
    memory = Memory(location=os.path.join(outdir, 'cache'), verbose=0)

    if cv_splits is None:
        cv_splits = 3 if mode == 'fast' else (5 if mode == 'balanced' else 5)
    cv_inner = _cv(seed=seed, n_splits=cv_splits)

    if mode == 'fast':
        logit_grid = {'clf__C': [0.5, 1.0, 2.0], 'clf__penalty': ['l2']}
        rf_grid    = {'clf__max_depth': [None, 10],
                      'clf__min_samples_split': [2, 5],
                      'clf__min_samples_leaf': [1, 2],
                      'clf__max_features': ['sqrt']}
        hgb_grid   = {'clf__learning_rate': [0.1],
                      'clf__max_depth': [None, 3],
                      'clf__max_iter': [300],
                      'clf__l2_regularization': [0.1]}
        rf_estimators = 300
    elif mode == 'balanced':
        logit_grid = {'clf__C': [0.1, 1.0, 10.0], 'clf__penalty': ['l2']}
        rf_grid    = {'clf__max_depth': [None, 10, 20],
                      'clf__min_samples_split': [2, 5],
                      'clf__min_samples_leaf': [1, 2],
                      'clf__max_features': ['sqrt', 'log2']}
        hgb_grid   = {'clf__learning_rate': [0.05, 0.1],
                      'clf__max_depth': [None, 3, 5],
                      'clf__max_iter': [300, 500],
                      'clf__l2_regularization': [0.0, 0.1]}
        rf_estimators = 400
    else:  # thorough
        logit_grid = {'clf__C': [0.01, 0.1, 1.0, 10.0], 'clf__penalty': ['l2']}
        rf_grid    = {'clf__max_depth': [None, 5, 10, 20],
                      'clf__min_samples_split': [2, 5, 10],
                      'clf__min_samples_leaf': [1, 2, 5],
                      'clf__max_features': ['sqrt', 'log2', None]}
        hgb_grid   = {'clf__learning_rate': [0.05, 0.1, 0.2],
                      'clf__max_depth': [None, 3, 5, 7],
                      'clf__max_iter': [200, 400, 800],
                      'clf__l2_regularization': [0.0, 0.1, 1.0]}
        rf_estimators = 500

    logit_base = Pipeline([('pre', preproc),
                           ('clf', LogisticRegression(max_iter=3000, solver='lbfgs', random_state=seed))],
                           memory=memory)
    rf_base = Pipeline([('pre', preproc),
                        ('clf', RandomForestClassifier(n_estimators=rf_estimators, random_state=seed, n_jobs=-1))],
                        memory=memory)
    hgb_base = Pipeline([('pre', preproc),
                         ('clf', HistGradientBoostingClassifier(random_state=seed, early_stopping=True,
                                                                validation_fraction=0.2))],
                         memory=memory)

    logit_gs = GridSearchCV(logit_base, logit_grid, scoring='roc_auc', cv=cv_inner, n_jobs=-1, refit=True)
    rf_gs    = GridSearchCV(rf_base, rf_grid, scoring='roc_auc', cv=cv_inner, n_jobs=-1, refit=True)
    hgb_gs   = GridSearchCV(hgb_base, hgb_grid, scoring='roc_auc', cv=cv_inner, n_jobs=-1, refit=True)

    logit_gs.fit(X_train, y_train)
    rf_gs.fit(X_train, y_train)
    hgb_gs.fit(X_train, y_train)

    models_uncal = {
        'logit': logit_gs.best_estimator_,
        'random_forest': rf_gs.best_estimator_,
        'hist_gb': hgb_gs.best_estimator_,
    }

    results = []
    preds_frames = []
    for name, model in models_uncal.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = _evaluate(y_test, proba, pred, name)
        metrics['best_params'] = (
            rf_gs.best_params_ if name=='random_forest' else
            hgb_gs.best_params_ if name=='hist_gb' else
            logit_gs.best_params_
        )
        results.append(metrics)
        preds_frames.append(pd.DataFrame({'Provider_Id': test_ids.values, 'y_true': y_test,
                                          f'{name}_proba': proba, f'{name}_pred': pred}))

    results_df = pd.DataFrame(results).sort_values('roc_auc', ascending=False).reset_index(drop=True)

    calibrated_models = {}
    if calibrate_best:
        best_name = results_df.loc[0, 'model']
        best_model = models_uncal[best_name]
        cal = CalibratedClassifierCV(best_model, cv=3, method=calibration_method)
        cal.fit(X_train, y_train)
        calibrated_models[best_name] = cal

        proba = cal.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = _evaluate(y_test, proba, pred, best_name + "_calibrated")
        results_df = pd.concat([results_df, pd.DataFrame([metrics])], ignore_index=True)

        for i, dfp in enumerate(preds_frames):
            if f'{best_name}_proba' in dfp.columns:
                preds_frames[i] = pd.DataFrame({'Provider_Id': test_ids.values, 'y_true': y_test,
                                                f'{best_name}_proba': proba, f'{best_name}_pred': pred})
                break

    preds_df = preds_frames[0]
    for pf in preds_frames[1:]:
        preds_df = preds_df.merge(pf, on=['Provider_Id','y_true'], how='inner')

    if save_models:
        os.makedirs(outdir, exist_ok=True)
        joblib.dump(models_uncal['logit'], os.path.join(outdir, 'logit_model.joblib'))
        joblib.dump(models_uncal['random_forest'], os.path.join(outdir, 'random_forest_model.joblib'))
        joblib.dump(models_uncal['hist_gb'], os.path.join(outdir, 'hist_gb_model.joblib'))
        for name, cal in calibrated_models.items():
            joblib.dump(cal, os.path.join(outdir, f'{name}_calibrated_model.joblib'))

        results_df.to_csv(os.path.join(outdir, 'model_comparison.csv'), index=False)
        preds_df.to_csv(os.path.join(outdir, 'provider_predictions.csv'), index=False)

    return results_df, preds_df, {**models_uncal, **calibrated_models}

if __name__ == '__main__':
    print('Module loaded. Import functions in your notebook.')
