"""
ALY6140 Capstone Project Functions
Medicare IPPS Payment Analysis
Author: Christopher Tinley
Date: October 2025
"""

import pandas as pd
import numpy as np
import requests
import json
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')


def fetch_medicare_ipps_data(batch_size=1000, max_records=None, save_locally=True, filename=None, verbose=True):
    """
    Fetch Medicare IPPS data from CMS API.
    
    Dataset: Medicare Inpatient Prospective Payment System (IPPS) Provider Summary
    Source: Centers for Medicare & Medicaid Services (CMS)
    URL: https://data.cms.gov/data-api/v1/dataset/690ddc6c-2767-4618-b277-420ffb2bf27c/data
    Access: Public API, no authentication required
    Update Frequency: Annual
    Current Version: FY 2021 (most recent complete fiscal year)
    
    Parameters:
    -----------
    batch_size : int
        Number of records to fetch per API call (max 1000)
    max_records : int, optional
        Maximum number of records to fetch. If None, fetches all available
    save_locally : bool
        Whether to save data to CSV file
    filename : str
        Custom filename for saved data. If None, auto-generates
    verbose : bool
        Print extraction progress
    
    Returns:
    --------
    pandas.DataFrame
        Medicare IPPS data with standardized column names
    """
    api_url = "https://data.cms.gov/data-api/v1/dataset/690ddc6c-2767-4618-b277-420ffb2bf27c/data"
    all_data = []
    offset = 0
    
    if verbose:
        print("Fetching Medicare IPPS data from CMS API...")
        print("Expected total records: ~146,427")
        if max_records:
            print(f"Limiting to {max_records:,} records")
    
    while True:
        params = {"limit": batch_size, "offset": offset}
        
        try:
            response = requests.get(api_url, params=params)
            response.raise_for_status()
            batch = response.json()
            
            if not batch:
                break
                
            all_data.extend(batch)
            offset += len(batch)
            
            if verbose and offset % 10000 == 0:
                print(f"Progress: {offset:,} records fetched...")
            
            # Check if we've reached max_records
            if max_records and len(all_data) >= max_records:
                all_data = all_data[:max_records]
                if verbose:
                    print(f"Reached maximum records limit: {max_records:,}")
                break
                
        except Exception as e:
            print(f"Error at offset {offset}: {e}")
            break
    
    if verbose:
        print(f"Total records fetched: {len(all_data):,}")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data)
    
    # Standardize column names to match expected format
    # Handle both uppercase and lowercase variations
    column_mapping = {
        'Rndrng_Prvdr_CCN': 'Provider_Id',
        'rndrng_prvdr_ccn': 'Provider_Id',
        'Rndrng_Prvdr_Org_Name': 'Provider_Name',
        'rndrng_prvdr_org_name': 'Provider_Name',
        'Rndrng_Prvdr_St': 'Provider_Street_Address',
        'rndrng_prvdr_st': 'Provider_Street_Address',
        'Rndrng_Prvdr_City': 'Provider_City',
        'rndrng_prvdr_city': 'Provider_City',
        'Rndrng_Prvdr_State_Abrvtn': 'Provider_State',
        'rndrng_prvdr_state_abrvtn': 'Provider_State',
        'Rndrng_Prvdr_State_FIPS': 'Provider_State_FIPS',
        'rndrng_prvdr_state_fips': 'Provider_State_FIPS',
        'Rndrng_Prvdr_Zip5': 'Provider_Zip_Code',
        'rndrng_prvdr_zip5': 'Provider_Zip_Code',
        'Rndrng_Prvdr_RUCA': 'Provider_RUCA',
        'rndrng_prvdr_ruca': 'Provider_RUCA',
        'Rndrng_Prvdr_RUCA_Desc': 'Provider_RUCA_Desc',
        'rndrng_prvdr_ruca_desc': 'Provider_RUCA_Desc',
        'DRG_Cd': 'DRG_Code',
        'drg_cd': 'DRG_Code',
        'DRG_Desc': 'DRG_Definition',
        'drg_desc': 'DRG_Definition',
        'Tot_Dschrgs': 'Total_Discharges',
        'tot_dschrgs': 'Total_Discharges',
        'Avg_Submtd_Cvrd_Chrg': 'Average_Covered_Charges',
        'avg_submtd_cvrd_chrg': 'Average_Covered_Charges',
        'Avg_Tot_Pymt_Amt': 'Average_Total_Payments',
        'avg_tot_pymt_amt': 'Average_Total_Payments',
        'Avg_Mdcr_Pymt_Amt': 'Average_Medicare_Payments',
        'avg_mdcr_pymt_amt': 'Average_Medicare_Payments'
    }
    
    # Rename columns if they exist
    df.rename(columns={col: new_col for col, new_col in column_mapping.items() if col in df.columns}, inplace=True)
    
    # Convert numeric columns
    numeric_columns = ['Total_Discharges', 'Average_Covered_Charges', 
                      'Average_Total_Payments', 'Average_Medicare_Payments', 'DRG_Code']
    
    for col in numeric_columns:
        if col in df.columns:
            # Remove dollar signs and commas if present
            if col in ['Average_Covered_Charges', 'Average_Total_Payments', 'Average_Medicare_Payments']:
                df[col] = df[col].astype(str).str.replace(',', '', regex=False)
    
    # Create combined DRG definition if not present
    if 'DRG_Code' in df.columns and 'DRG_Definition' in df.columns:
        df['DRG_Full'] = df['DRG_Code'].astype(str) + ' - ' + df['DRG_Definition']
    
    if save_locally:
        if filename is None:
            filename = f"medicare_ipps_data_{len(df)}_records.csv"
        df.to_csv(filename, index=False)
        if verbose:
            print(f"Data saved to: {filename}")
    
    if verbose:
        print("\nDataset Info:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    
    return df


def clean_medicare_data(df, verbose=True):
    """
    Clean and preprocess Medicare IPPS data.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Raw Medicare data
    verbose : bool
        Print cleaning steps and statistics
    
    Returns:
    --------
    pandas.DataFrame
        Cleaned dataframe ready for analysis
    """
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    if verbose:
        print(f"Starting data shape: {df_clean.shape}")
        print(f"Missing values per column:\n{df_clean.isnull().sum()}")
        print("-" * 50)
    
    # Step 1: Handle missing values
    # For numeric columns, fill with median
    numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            if verbose:
                print(f"Filled {col} missing values with median: {median_val:.2f}")
    
    # For categorical columns, fill with mode or 'Unknown'
    categorical_columns = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        if df_clean[col].isnull().any():
            if len(df_clean[col].mode()) > 0:
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
            else:
                df_clean[col].fillna('Unknown', inplace=True)
            if verbose:
                print(f"Filled {col} missing values")
    
    # Step 2: Remove duplicates if any
    initial_rows = len(df_clean)
    df_clean.drop_duplicates(inplace=True)
    if verbose and (initial_rows - len(df_clean)) > 0:
        print(f"Removed {initial_rows - len(df_clean)} duplicate rows")
    
    # Step 3: Standardize text columns
    for col in categorical_columns:
        # Strip whitespace and convert to uppercase for consistency
        df_clean[col] = df_clean[col].str.strip().str.upper()
    
    # Step 4: Handle outliers in payment columns (using IQR method)
    payment_columns = [col for col in numeric_columns if 'payment' in col.lower() or 'amount' in col.lower()]
    for col in payment_columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]
        if verbose and len(outliers) > 0:
            print(f"Found {len(outliers)} outliers in {col} (values beyond [{lower_bound:.2f}, {upper_bound:.2f}])")
    
    # Step 5: Create additional cleaned columns
    # Ensure provider ID is string type for merging
    if 'Provider_Id' in df_clean.columns:
        df_clean['Provider_Id'] = df_clean['Provider_Id'].astype(str)
    
    if verbose:
        print("-" * 50)
        print(f"Final data shape: {df_clean.shape}")
        print("Data cleaning complete!")
    
    return df_clean


def calculate_payment_metrics(df, discharge_col='Total_Discharges', payment_col='Average_Total_Payments', 
                            drg_col='DRG_Definition', verbose=True):
    """
    Calculate derived payment metrics and features for analysis.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Cleaned Medicare data
    discharge_col : str
        Column name for discharge counts
    payment_col : str
        Column name for payment amounts
    drg_col : str
        Column name for DRG definitions
    verbose : bool
        Print calculated metrics
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with additional calculated metrics
    """
    df_metrics = df.copy()
    
    # Ensure numeric columns are actually numeric
    numeric_cols_to_check = [discharge_col, payment_col, 'Average_Covered_Charges', 
                            'Average_Medicare_Payments', 'DRG_Code']
    
    for col in numeric_cols_to_check:
        if col in df_metrics.columns and df_metrics[col].dtype == 'object':
            # Remove any currency symbols and commas
            df_metrics[col] = df_metrics[col].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
            df_metrics[col] = pd.to_numeric(df_metrics[col], errors='coerce')
            if verbose:
                print(f"Converted {col} to numeric type")
    
    # Calculate total payment volume per provider
    if discharge_col in df.columns and payment_col in df.columns:
        df_metrics['Total_Payment_Volume'] = df_metrics[discharge_col] * df_metrics[payment_col]
        if verbose:
            print(f"Calculated Total Payment Volume (mean: ${df_metrics['Total_Payment_Volume'].mean():,.2f})")
    
    # Calculate payment per discharge ratio
    if payment_col in df.columns:
        overall_avg_payment = df_metrics[payment_col].mean()
        df_metrics['Payment_Ratio'] = df_metrics[payment_col] / overall_avg_payment
        if verbose:
            print(f"Calculated Payment Ratio (mean: {df_metrics['Payment_Ratio'].mean():.2f})")
    
    # Extract DRG code if DRG definition column exists
    if drg_col in df.columns and 'DRG_Code' not in df.columns:
        # Extract numeric DRG code from definition (assumes format "XXX - Description")
        df_metrics['DRG_Code'] = df_metrics[drg_col].str.extract(r'(\d+)').astype(float)
        if verbose:
            print(f"Extracted {df_metrics['DRG_Code'].nunique()} unique DRG codes")
    
    # Calculate provider-level metrics
    if 'Provider_Id' in df.columns:
        # Count of unique DRGs per provider (complexity measure)
        provider_drg_counts = df_metrics.groupby('Provider_Id')[drg_col].nunique().reset_index()
        provider_drg_counts.columns = ['Provider_Id', 'DRG_Diversity']
        
        # Average payment per provider
        provider_avg_payment = df_metrics.groupby('Provider_Id')[payment_col].mean().reset_index()
        provider_avg_payment.columns = ['Provider_Id', 'Provider_Avg_Payment']
        
        # Total discharges per provider (size measure)
        if discharge_col in df.columns:
            provider_total_discharges = df_metrics.groupby('Provider_Id')[discharge_col].sum().reset_index()
            provider_total_discharges.columns = ['Provider_Id', 'Provider_Total_Discharges']
        
        if verbose:
            print(f"Calculated provider-level metrics for {df_metrics['Provider_Id'].nunique()} providers")
    
    # Create payment categories
    if payment_col in df.columns:
        df_metrics['Payment_Category'] = pd.qcut(df_metrics[payment_col], 
                                                q=4, 
                                                labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
        if verbose:
            print("Created payment categories (quartiles):")
            print(df_metrics['Payment_Category'].value_counts().sort_index())
    
    # Flag potential outliers
    if payment_col in df.columns:
        Q1 = df_metrics[payment_col].quantile(0.25)
        Q3 = df_metrics[payment_col].quantile(0.75)
        IQR = Q3 - Q1
        df_metrics['Is_Payment_Outlier'] = ((df_metrics[payment_col] < (Q1 - 1.5 * IQR)) | 
                                           (df_metrics[payment_col] > (Q3 + 1.5 * IQR))).astype(int)
        if verbose:
            outlier_count = df_metrics['Is_Payment_Outlier'].sum()
            print(f"Flagged {outlier_count} payment outliers ({outlier_count/len(df_metrics)*100:.1f}%)")
    
    return df_metrics


def evaluate_model_performance(y_true, y_pred, model_name="Model", cv_scores=None, verbose=True):
    """
    Evaluate model performance with multiple metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model for display
    cv_scores : array-like, optional
        Cross-validation scores if available
    verbose : bool
        Print detailed metrics
    
    Returns:
    --------
    dict
        Dictionary containing all calculated metrics
    """
    # Calculate metrics
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Calculate MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    # Create results dictionary
    results = {
        'model_name': model_name,
        'r2_score': r2,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'mean_actual': np.mean(y_true),
        'mean_predicted': np.mean(y_pred),
        'std_actual': np.std(y_true),
        'std_predicted': np.std(y_pred)
    }
    
    # Add cross-validation scores if provided
    if cv_scores is not None:
        results['cv_mean'] = np.mean(cv_scores)
        results['cv_std'] = np.std(cv_scores)
    
    if verbose:
        print(f"\n{model_name} Performance Metrics:")
        print("=" * 50)
        print(f"R² Score: {r2:.4f}")
        print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
        print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
        print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
        print(f"\nActual values - Mean: ${results['mean_actual']:,.2f}, Std: ${results['std_actual']:,.2f}")
        print(f"Predicted values - Mean: ${results['mean_predicted']:,.2f}, Std: ${results['std_predicted']:,.2f}")
        
        if cv_scores is not None:
            print(f"\nCross-validation R² Score: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})")
    
    return results


# Optional: Additional helper function for feature engineering
def create_feature_interactions(df, numeric_features, verbose=True):
    """
    Create interaction features between numeric variables.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    numeric_features : list
        List of numeric column names to create interactions
    verbose : bool
        Print created features
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with additional interaction features
    """
    df_interact = df.copy()
    interactions_created = 0
    
    # Create pairwise interactions
    for i, feat1 in enumerate(numeric_features):
        for feat2 in numeric_features[i+1:]:
            # Multiplication interaction
            interaction_name = f"{feat1}_x_{feat2}"
            df_interact[interaction_name] = df_interact[feat1] * df_interact[feat2]
            interactions_created += 1
            
            # Ratio interaction (if second feature is not zero)
            if (df_interact[feat2] != 0).all():
                ratio_name = f"{feat1}_div_{feat2}"
                df_interact[ratio_name] = df_interact[feat1] / df_interact[feat2]
                interactions_created += 1
    
    if verbose:
        print(f"Created {interactions_created} interaction features")
    
    return df_interact


# Test function to verify imports and basic functionality
if __name__ == "__main__":
    print("Medicare IPPS Analysis Functions loaded successfully!")
    print("Available functions:")
    print("- fetch_medicare_ipps_data()")
    print("- clean_medicare_data()")
    print("- calculate_payment_metrics()")
    print("- evaluate_model_performance()")
    print("- create_feature_interactions()")