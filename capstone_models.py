
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, TweedieRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# -----------------------------
# 1) Data prep
# -----------------------------

def prepare_df(df_model: pd.DataFrame,
               provider_cols: Optional[List[str]] = None,
               winsor: float = 0.995) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Build Payment_Ratio, make log target, basic features, and return df_valid, y_log, groups.
    - Handles inf/NaN, optional winsorization (two-sided, symmetric).
    """
    if provider_cols is None:
        provider_cols = ['Provider_ID','Provider_Id','provider_id','Provider Number','CCN']
    prov_col = next((c for c in provider_cols if c in df_model.columns), None)
    if prov_col is None:
        raise ValueError("No provider ID column found. Add one of: Provider_ID / Provider_Id / 'Provider Number' / CCN.")

    df = df_model.copy()
    # Target ratio
    df['Payment_Ratio'] = df['Average_Total_Payments'] / df['Average_Medicare_Payments']
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[(df['Average_Medicare_Payments'] > 0) & df['Payment_Ratio'].notna()].copy()

    # Winsorize to stabilize tails (optional)
    if winsor is not None:
        hi = df['Payment_Ratio'].quantile(winsor)
        lo = df['Payment_Ratio'].quantile(1 - winsor)
        df['Payment_Ratio'] = df['Payment_Ratio'].clip(lower=lo, upper=hi)

    # Basic engineered features
    if 'Total_Discharges' in df.columns:
        df['log_total_discharges'] = np.log1p(df['Total_Discharges'])
    if 'DRG_Code' in df.columns:
        df['DRG_Code'] = df['DRG_Code'].astype(str).str.zfill(3)

    # Optional MS-DRG weight features if present
    if 'MS_DRG_Weight' in df.columns:
        df['log_weight'] = np.log(df['MS_DRG_Weight'].where(df['MS_DRG_Weight'] > 0, np.nan))
        try:
            df['weight_bin'] = pd.qcut(df['MS_DRG_Weight'], 5, labels=False, duplicates='drop')
        except Exception:
            df['weight_bin'] = np.nan
    else:
        df['log_weight'] = np.nan
        df['weight_bin'] = np.nan

    # Wage index passthrough if present
    if 'Wage_Index' not in df.columns:
        df['Wage_Index'] = np.nan

    # Log target (distribution-aware)
    y_log = np.log(df['Payment_Ratio'])
    groups = df[prov_col].astype(str)

    return df, y_log, groups


# -----------------------------
# 2) Feature matrix builder
# -----------------------------

def build_feature_columns(df: pd.DataFrame,
                          top_k_drg: int = 40) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Return (num_cols, bin_cols, drg_oh_cols, state_cols).
    - One-hot top-K DRGs, bucket the rest as 'DRG_other'.
    - State dummies assumed already present (Provider_State_XX).
    """
    state_cols = [c for c in df.columns if c.startswith('Provider_State_') and df[c].dtype.kind in 'biu']
    # numeric/binary features
    num_cols = [c for c in ['log_total_discharges','Wage_Index','log_weight'] if c in df.columns]
    bin_cols = [c for c in ['Is_Rural'] if c in df.columns]

    # DRG one-hot (top-K)
    if 'DRG_Code' in df.columns:
        drg_counts = df['DRG_Code'].value_counts()
        top = drg_counts.head(top_k_drg).index.tolist()
        for code in top:
            col = f'DRG_{code}'
            df[col] = (df['DRG_Code'] == code).astype(int)
        df['DRG_other'] = (~df['DRG_Code'].isin(top)).astype(int)
        drg_oh_cols = [f'DRG_{code}' for code in top] + ['DRG_other']
    else:
        drg_oh_cols = []

    return num_cols, bin_cols, drg_oh_cols, state_cols


def assemble_X(df: pd.DataFrame,
               num_cols: List[str],
               bin_cols: List[str],
               drg_oh_cols: List[str],
               state_cols: List[str]) -> pd.DataFrame:
    cols = num_cols + bin_cols + drg_oh_cols + state_cols
    # ensure columns exist
    cols = [c for c in cols if c in df.columns]
    X = df[cols].copy()
    # Fill NaNs with column medians (for numeric) and 0 for binary
    for c in X.columns:
        if X[c].dtype.kind in 'fc':
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = X[c].fillna(0)
    return X


# -----------------------------
# 3) Model runners (Ridge, HGBR, Tweedie)
# -----------------------------

def _backtransform_metrics(y_log_true: pd.Series, y_log_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.exp(y_log_true)
    y_pred = np.exp(y_log_pred)
    rmse = float(mean_squared_error(y_true, y_pred, squared=False))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {'rmse_ratio': rmse, 'mae_ratio': mae, 'mape': mape}

def run_ridge(X: pd.DataFrame, y_log: pd.Series, groups: pd.Series, alpha: float = 2.0) -> Dict[str, float]:
    num_cols = [c for c in X.columns if X[c].dtype.kind in 'fc']
    # Standardize only numeric columns
    pre = ColumnTransformer([('num', StandardScaler(), num_cols)], remainder='passthrough')
    model = Pipeline([('prep', pre), ('est', Ridge(alpha=alpha, random_state=42))])

    gkf = GroupKFold(n_splits=5)
    y_pred = cross_val_predict(model, X, y_log, cv=gkf, groups=groups, method='predict')
    r2 = float(r2_score(y_log, y_pred))
    mae_log = float(mean_absolute_error(y_log, y_pred))
    back = _backtransform_metrics(y_log, y_pred)
    return {'model': 'Ridge', 'r2_log': r2, 'mae_log': mae_log, **back}

def run_hgbr(X: pd.DataFrame, y_log: pd.Series, groups: pd.Series) -> Dict[str, float]:
    model = HistGradientBoostingRegressor(
        learning_rate=0.06, max_depth=None, max_bins=255, min_samples_leaf=80,
        l2_regularization=0.0, random_state=42
    )
    gkf = GroupKFold(n_splits=5)
    y_pred = cross_val_predict(model, X, y_log, cv=gkf, groups=groups, method='predict')
    r2 = float(r2_score(y_log, y_pred))
    mae_log = float(mean_absolute_error(y_log, y_pred))
    back = _backtransform_metrics(y_log, y_pred)
    return {'model': 'HistGBR', 'r2_log': r2, 'mae_log': mae_log, **back}

def run_tweedie(X: pd.DataFrame, y_log: pd.Series, groups: pd.Series,
                power: float = 1.3, alpha: float = 0.1) -> Dict[str, float]:
    # Note: TweedieRegressor expects raw positive target; use exp(y_log)
    y = np.exp(y_log)
    num_cols = [c for c in X.columns if X[c].dtype.kind in 'fc']
    pre = ColumnTransformer([('num', StandardScaler(), num_cols)], remainder='passthrough')
    model = Pipeline([('prep', pre), ('est', TweedieRegressor(power=power, alpha=alpha, link='log', max_iter=1000))])

    gkf = GroupKFold(n_splits=5)
    # For Tweedie, predict on log scale via model.estimator_. However, cross_val_predict will return ratio units.
    y_pred_ratio = cross_val_predict(model, X, y, cv=gkf, groups=groups, method='predict')
    # Convert to log space to compute log-R2 comparable to others
    y_pred_log = np.log(y_pred_ratio.clip(min=1e-9))
    r2 = float(r2_score(y_log, y_pred_log))
    mae_log = float(mean_absolute_error(y_log, y_pred_log))
    rmse = float(mean_squared_error(y, y_pred_ratio, squared=False))
    mae = float(mean_absolute_error(y, y_pred_ratio))
    mape = float(np.mean(np.abs((y - y_pred_ratio) / y)) * 100)
    return {'model': 'Tweedie', 'r2_log': r2, 'mae_log': mae_log, 'rmse_ratio': rmse, 'mae_ratio': mae, 'mape': mape}


# -----------------------------
# 4) Driver importance & PDPs
# -----------------------------

def driver_importance_hgbr(X: pd.DataFrame, y_log: pd.Series, groups: pd.Series,
                           n_repeats: int = 3, random_state: int = 42) -> pd.DataFrame:
    # Fit once on full data (ok for interpretation; CV already handled above)
    model = HistGradientBoostingRegressor(
        learning_rate=0.06, max_depth=None, max_bins=255, min_samples_leaf=80,
        l2_regularization=0.0, random_state=random_state
    )
    model.fit(X, y_log)
    imp = permutation_importance(model, X, y_log, n_repeats=n_repeats, random_state=random_state)
    df_imp = (pd.DataFrame({'feature': X.columns, 'permutation_importance': imp.importances_mean})
                .sort_values('permutation_importance', ascending=False))
    return df_imp


# -----------------------------
# 5) Outlier finder via quantile model (tau=0.90)
# -----------------------------

def outlier_hospitals_quantile(X: pd.DataFrame,
                               y_log: pd.Series,
                               groups: pd.Series,
                               provider_ids: pd.Series,
                               tau: float = 0.90,
                               min_discharges: int = 200) -> pd.DataFrame:
    """
    Train a quantile GBM on log ratio; positive residuals above threshold suggest high-ratio outliers.
    Returns a provider-level table with median residual and count.
    """
    y = y_log.values
    model = GradientBoostingRegressor(
        loss='quantile', alpha=tau, learning_rate=0.05,
        n_estimators=400, max_depth=3, random_state=42
    )
    gkf = GroupKFold(n_splits=5)
    # CV predictions (per-row)
    preds = cross_val_predict(model, X, y, cv=gkf, groups=groups, method='predict')
    resid = y - preds  # positive => above expected at the 90th percentile

    df_resid = pd.DataFrame({
        'provider': provider_ids.values,
        'residual_log': resid
    })
    agg = (df_resid.groupby('provider')
             .agg(median_residual_log=('residual_log','median'),
                  n=('residual_log','size'))
             .reset_index())

    # Threshold: >0.20 log (~+22% on ratio) and sufficient N
    agg['median_residual_pct'] = np.exp(agg['median_residual_log']) - 1.0
    outliers = agg[(agg['median_residual_log'] > 0.20) & (agg['n'] >= min_discharges)]                .sort_values(['median_residual_log','n'], ascending=[False, False])
    return outliers, agg
