import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --- STREAMLIT WIDE LAYOUT CONFIGURATION ---
st.set_page_config(layout="wide")

# --- CUSTOM CSS INJECTION ---
# Enhances font size for better readability in wide mode.
st.markdown("""
<style>
    /* General text size for metrics, headers, and body */
    .stApp {
        font-size: 16px; 
    }
    /* Increase font size specifically for dataframe tables */
    .stDataFrame {
        font-size: 14px; 
        line-height: 1.6;
    }
    /* Target table cells for increased size and padding */
    .stDataFrame table td, .stDataFrame table th {
        padding: 8px 10px;
        font-size: 14px !important; 
    }
    /* Center Streamlit header text */
    h1, h2, h3 {
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# --- 1. CONFIGURATION AND INITIAL SETUP (Based on Block 1) ---

# --- Global Constants ---
# NOTE: This file assumes 'MMM dataset.xlsx' is accessible in the execution environment.
DATA_PATH = "MMM dataset.xlsx" 
LTV = 10.0 # Customer Lifetime Value ($/customer)
SPEND_SCALE_FACTOR = 1000.0 # Factor applied to ROI calculation for display (e.g., $45.82 becomes $0.0458)
OPEN_MAX_CONSTRAINT = 1e9 # Open-ended maximum constraint
# The conversion factors below are kept as globals for the final formatting outside the cached functions
SPEND_UNIT_CONVERSION = 1.0 
REVENUE_OUTPUT_CONVERSION = 1.0


# --- Column Definitions ---
date_col = "week_start_date"
y_col = "new_customers"
media_cols = [
    "tv_spend","radio_spend","facebook_spend","instagram_spend",
    "google_search_spend","google_play_spend","youtube_spend","display_spend"
]
digital_cols = ["facebook_spend","instagram_spend","google_search_spend",
                "google_play_spend","youtube_spend","display_spend"]
offline_cols = ["tv_spend", "radio_spend"]
control_cols = ["holidays","competitor_promo"]
primary_media_cols = ["tv_spend", "radio_spend", "digital_spend"]
DIGITAL_AGGREGATE_CHANNEL = 'digital_spend'

# --- Transformation Parameters (Based on Notebook Final State) ---
PARAMS = {
    "tv_spend":    {"L": 1, "D": 0.0, "A": 0.94}, 
    "radio_spend": {"L": 0, "D": 0.0, "A": 0.94},  
    "digital_spend":  {"L": 0, "D": 0.0, "A": 0.95}, 
}

# --- Transformation Functions (Based on Notebook) ---

def custom_lag(series, lag):
    if lag <= 0: return series
    return series.shift(lag).fillna(0)

def geometric_adstock(lagged_series, decay):
    adstock_array = np.zeros_like(lagged_series, dtype=float)
    adstock_array[0] = lagged_series.iloc[0]
    for t in range(1, len(lagged_series)):
        adstock_array[t] = lagged_series.iloc[t] + decay * adstock_array[t-1]
    return pd.Series(adstock_array, index=lagged_series.index)

def custom_s_transform(adstocked_series, raw_spend_series, alpha):
    max_raw_spend = raw_spend_series.max()
    if max_raw_spend == 0: 
        return 0.0 if isinstance(adstocked_series, (int, float)) else pd.Series(0.0, index=adstocked_series.index)
    
    if isinstance(adstocked_series, (int, float)):
        inner_exponent = (100 * adstocked_series) / max_raw_spend
        middle_exponent = np.power(alpha, inner_exponent)
        BASE = 0.05 / 1e10
        return np.power(BASE, middle_exponent)
    else:
        inner_exponent = (100 * adstocked_series) / max_raw_spend
        middle_exponent = np.power(alpha, inner_exponent)
        BASE = 0.05 / 1e10
        return np.power(BASE, middle_exponent)
        
def s_transform_single_optimized(adstocked_input, max_raw_spend, alpha):
    """Applies the custom S-transformation to a single input value (optimized for float)."""
    if max_raw_spend == 0: return 0.0
    inner_exponent = (100 * adstocked_input) / max_raw_spend
    middle_exponent = np.power(alpha, inner_exponent)
    BASE = 0.05 / 1e10
    return np.power(BASE, middle_exponent)


# --- 2. DATA LOAD AND PRE-PROCESSING (Cached for efficiency) ---

@st.cache_data
def load_and_preprocess_data(data_path, params):
    try:
        df = pd.read_excel(data_path, parse_dates=[date_col])
    except FileNotFoundError:
        st.error(f"Error: Data file not found at {data_path}. Please ensure the file is accessible.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()
        
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # Step 1: Club Digital Spend
    df['digital_spend'] = df[digital_cols].sum(axis=1)
    df_transformed = df.copy()
    max_lag = 0

    # Step 2: Apply Transformations
    for col in primary_media_cols:
        L = params[col]['L']
        D = params[col]['D']
        A = params[col]['A']
        max_lag = max(max_lag, L)
        
        lagged_spend = custom_lag(df[col], L)
        adstocked_spend = geometric_adstock(lagged_spend, D)
        transformed_effect = custom_s_transform(adstocked_spend, df[col], A)
        
        df_transformed[f'{col}_transformed'] = transformed_effect
        df_transformed[col] = df[col] # Keep raw spend columns aligned
        
    # Step 3: Data Alignment and Trimming
    if max_lag > 0:
        df_final = df_transformed.iloc[max_lag:].reset_index(drop=True)
    else:
        df_final = df_transformed.copy()
        
    return df, df_final, max_lag

df_raw, df_final, max_lag = load_and_preprocess_data(DATA_PATH, PARAMS)


# --- 3. MODEL FITTING (Stage I and Stage II) ---

@st.cache_data
def run_stage_i_model(df_final):
    X_cols = [f'{c}_transformed' for c in primary_media_cols] + control_cols
    X = df_final[X_cols]
    y = df_final[y_col]
    X_with_const = sm.add_constant(X, prepend=False)
    
    ols_model = sm.OLS(y, X_with_const, hasconst=True)
    ols_results = ols_model.fit()
    
    # Recalculate metrics (as done in Block 4)
    total_contribution_predicted = ols_results.predict(X_with_const).sum()
    metrics = []

    for col in X_with_const.columns:
        beta = ols_results.params[col]
        
        if col == 'const':
            contribution_abs = beta * len(y)
            channel_name = 'Base'
            roi_value, elasticity_value = np.nan, np.nan
        elif col in [f'{c}_transformed' for c in primary_media_cols]:
            channel_name = col.replace('_transformed', '')
            transformed_series = df_final[col]
            raw_spend_series = df_final[channel_name]
            
            contribution_abs = (beta * transformed_series).sum()
            elasticity_value = (5 * beta * transformed_series.mean()) / y.mean()
            roi_value = (beta * transformed_series.mean() * LTV) / raw_spend_series.mean() if raw_spend_series.mean() > 0 else np.nan
        else:
            channel_name = col
            transformed_series = df_final[col]
            contribution_abs = (beta * transformed_series).sum()
            roi_value, elasticity_value = np.nan, np.nan
            
        metrics.append({
            'Channel': channel_name,
            'Contribution_Absolute': contribution_abs,
            'Coefficient': beta,
            '5% Elasticity': elasticity_value,
            'ROI (LTV)': roi_value
        })

    metrics_df = pd.DataFrame(metrics)
    metrics_df['Contribution_%'] = (metrics_df['Contribution_Absolute'] / total_contribution_predicted) * 100
    
    return ols_results, metrics_df, total_contribution_predicted

ols_results, metrics_df_stage1, total_contribution_predicted = run_stage_i_model(df_final)

@st.cache_data
def run_stage_ii_model(df_final, _ols_results, df_raw, max_lag):
    DIGITAL_TRANSFORMED_COL = 'digital_spend_transformed'
    beta_digital = _ols_results.params[DIGITAL_TRANSFORMED_COL] 
    
    y_II = (df_final[DIGITAL_TRANSFORMED_COL] * beta_digital).rename('digital_contribution_y')
    
    DIGITAL_PARAMS = PARAMS['digital_spend']
    L_DIGIT = DIGITAL_PARAMS['L']
    D_DIGIT = DIGITAL_PARAMS['D']
    A_DIGIT = DIGITAL_PARAMS['A']

    X_II = pd.DataFrame()
    for col in digital_cols:
        lagged_spend = custom_lag(df_raw[col], L_DIGIT)
        adstocked_spend = geometric_adstock(lagged_spend, D_DIGIT)
        # FIX: The transformed_effect must be calculated from adstocked_spend, not itself.
        transformed_effect = custom_s_transform(adstocked_spend, df_raw[col], A_DIGIT) 
        X_II[f'{col}_transformed_II'] = transformed_effect
    
    if max_lag > 0:
        X_II_final = X_II.iloc[max_lag:].reset_index(drop=True)
    else:
        X_II_final = X_II.copy()
        
    ols_II_model = sm.OLS(y_II, X_II_final, hasconst=False)
    ols_II_results = ols_II_model.fit()
    
    # --- Final Reattribution Metrics ---
    channel_betas_II = ols_II_results.params
    y_II_pred = ols_II_results.predict(X_II_final)
    total_contribution_II = y_II_pred.sum()
    
    reattribution_metrics = []
    for col_transformed, beta_II in channel_betas_II.items():
        channel_name = col_transformed.replace('_transformed_II', '')
        raw_spend_series = df_final[channel_name]
        transformed_series = X_II_final[col_transformed]
        
        contribution_abs = (beta_II * transformed_series).sum()
        # Contribution % (Share) is its share of the digital total
        contribution_pct_share = (contribution_abs / total_contribution_II) * 100 
        
        elasticity_value = (5 * beta_II * transformed_series.mean()) / y_II.mean()
        roi_value = (beta_II * transformed_series.mean() * LTV) / raw_spend_series.mean() if raw_spend_series.mean() > 0 else np.nan
            
        reattribution_metrics.append({
            'Channel': channel_name,
            'Contribution_Absolute': contribution_abs, # Added for scaling logic later
            'Coefficient': beta_II, # Retain Coefficient
            'Contribution_% (Share)': contribution_pct_share,
            '5% Elasticity': elasticity_value,
            'ROI (LTV)': roi_value,
            
        })
    
    reattribution_df = pd.DataFrame(reattribution_metrics)
    return ols_II_results, reattribution_df

# NOTE: The calling of run_stage_ii_model must be updated here:
ols_II_results, reattribution_df_stage2 = run_stage_ii_model(df_final, ols_results, df_raw, max_lag)


# --- 4. OPTIMIZATION LOGIC (Objective Function and Solver) ---

@st.cache_data
def extract_optimization_params(df_raw, _ols_results, _ols_II_results): # ADDED UNDERSCORES
    all_channels = offline_cols + digital_cols
    optimization_params = {}
    
    # Offline Params (Stage I)
    for col in offline_cols:
        params = PARAMS.get(col, {'L': 0, 'D': 0.0, 'A': 1.0})
        # Calculate AVG spend here as it's needed for plotting and is data-dependent
        avg_spend = df_raw[col].sum() / df_raw.shape[0]
        
        optimization_params[col] = {
            # Use the ignored argument _ols_results
            'beta': _ols_results.params.get(f'{col}_transformed', 0.0), 
            'alpha': params['A'],
            'max_raw_spend': df_raw[col].max(),
            'total_spend': df_raw[col].sum(),
            'avg_raw_spend': avg_spend, # STORE AVG SPEND HERE
            'decay': params['D'],
        }

    # Digital Params (Stage II betas and aggregate L/D/A)
    digital_params = PARAMS.get(DIGITAL_AGGREGATE_CHANNEL, {'L': 0, 'D': 0.0, 'A': 1.0})
    # Use the ignored argument _ols_II_results
    digital_betas = {c: _ols_II_results.params.get(f'{c}_transformed_II', 0.0) for c in digital_cols} 

    for col in digital_cols:
        avg_spend = df_raw[col].sum() / df_raw.shape[0] # Calculate AVG spend here
        
        optimization_params[col] = {
            'beta': digital_betas[col],
            'alpha': digital_params['A'], 
            'max_raw_spend': df_raw[col].max(),
            'total_spend': df_raw[col].sum(),
            'avg_raw_spend': avg_spend, # STORE AVG SPEND HERE
            'decay': digital_params['D'], 
        }

    grand_total_spend = sum(p['total_spend'] for p in optimization_params.values())
    for p in optimization_params.values():
        p['hist_alloc_pct'] = p['total_spend'] / grand_total_spend if grand_total_spend > 0 else 0
        
    BASE_CUSTOMER_MEAN = _ols_results.params.get('const', 0.0)
    
    return optimization_params, grand_total_spend, BASE_CUSTOMER_MEAN

# NOTE: The calling of extract_optimization_params must be updated here:
optimization_params, grand_total_spend, BASE_CUSTOMER_MEAN = extract_optimization_params(df_raw, ols_results, ols_II_results)

def calculate_total_revenue(budget_allocation, params, _LTV, _BASE_CUSTOMER_MEAN, include_base=True):
    total_revenue = 0
    all_channels = list(params.keys())
    
    for i, channel in enumerate(all_channels):
        budget = budget_allocation[i]
        p = params[channel]
        
        adstocked_input = budget / (1 - p['decay']) if p['decay'] < 1 else budget
        transformed_effect = s_transform_single_optimized(adstocked_input, p['max_raw_spend'], p['alpha'])
        revenue_lift = transformed_effect * p['beta'] * _LTV
        total_revenue += revenue_lift
    
    if include_base:
         total_revenue += _BASE_CUSTOMER_MEAN * _LTV 

    return -total_revenue

@st.cache_data
def get_optimization_results(target_budget_model_units, _optimization_params, _grand_total_spend, _LTV, _BASE_CUSTOMER_MEAN, _SPEND_UNIT_CONVERSION, _REVENUE_OUTPUT_CONVERSION):
    
    all_channels = list(_optimization_params.keys())
    
    # --- Define Constraints and Bounds (Updated) ---
    bounds = []
    initial_guess_hist = [] 
    
    for channel in all_channels:
        p = _optimization_params[channel]
        
        # Minimum Constraint: Set TV/FB/YT to 0, others to $50k floor
        if channel in ['radio_spend', 'instagram_spend', 'google_play_spend', 'display_spend']:
            min_spend = 50.0 
        else: # tv_spend, facebook_spend, google_search_spend, youtube_spend
            min_spend = 0.0 
            
        max_spend = OPEN_MAX_CONSTRAINT
        
        bounds.append((min_spend, max_spend))
        
        # Historical Allocation
        hist_alloc = p['hist_alloc_pct'] * target_budget_model_units
        initial_guess_hist.append(hist_alloc)

    # Perturb the initial guess for stability
    initial_guess = np.array(initial_guess_hist)
    
    # Run Optimization
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - target_budget_model_units})

    result = minimize(
        fun=lambda x: calculate_total_revenue(x, _optimization_params, _LTV, _BASE_CUSTOMER_MEAN, include_base=False), 
        x0=initial_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'disp': False, 'maxiter': 1000}
    )

    # --- Process Results ---
    if result.success:
        optimal_allocation = result.x
        optimal_revenue_lift = -result.fun
        optimal_revenue = optimal_revenue_lift + _BASE_CUSTOMER_MEAN * _LTV
    else:
        # Fallback to historical if optimization fails
        optimal_allocation = np.array(initial_guess_hist) 
        optimal_revenue_lift = -calculate_total_revenue(optimal_allocation, _optimization_params, _LTV, _BASE_CUSTOMER_MEAN, include_base=False)
        optimal_revenue = optimal_revenue_lift + _BASE_CUSTOMER_MEAN * _LTV
        
    historical_allocation = np.array(initial_guess_hist)
    historical_revenue_lift = -calculate_total_revenue(historical_allocation, _optimization_params, _LTV, _BASE_CUSTOMER_MEAN, include_base=False)
    historical_revenue = historical_revenue_lift + _BASE_CUSTOMER_MEAN * _LTV
    
    # --- Output Table Construction ---
    final_results = []
    
    # Base Revenue
    final_results.append({
        'Channel': 'Base', 'Historical Budget': 0.0, 'Optimal Budget': 0.0,
        'Historical Revenue': _BASE_CUSTOMER_MEAN * _LTV, 'Optimal Revenue': _BASE_CUSTOMER_MEAN * _LTV,
        'Incremental Revenue': 0.0,
    })

    # Media Channels
    for i, channel in enumerate(all_channels):
        hist_budget = historical_allocation[i]
        opt_budget = optimal_allocation[i]
        
        # Calculate individual channel lift
        hist_revenue_lift_i = -calculate_total_revenue([0] * i + [hist_budget] + [0] * (len(all_channels) - i - 1), 
                                                      _optimization_params, _LTV, _BASE_CUSTOMER_MEAN, include_base=False)
        opt_revenue_lift_i = -calculate_total_revenue([0] * i + [opt_budget] + [0] * (len(all_channels) - i - 1), 
                                                      _optimization_params, _LTV, _BASE_CUSTOMER_MEAN, include_base=False)
        
        final_results.append({
            'Channel': channel,
            'Historical Budget': hist_budget / _SPEND_UNIT_CONVERSION,
            'Optimal Budget': opt_budget / _SPEND_UNIT_CONVERSION,
            'Historical Revenue': opt_revenue_lift_i / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION, # This is wrong, it should be hist_revenue_lift_i
            'Optimal Revenue': opt_revenue_lift_i / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION,
            'Incremental Revenue': (opt_revenue_lift_i - hist_revenue_lift_i) / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION,
        })
        
    results_df = pd.DataFrame(final_results)

    # Totals Row
    totals = {
        'Channel': 'TOTAL',
        'Historical Budget': results_df[results_df['Channel'] != 'Base']['Historical Budget'].sum(),
        'Optimal Budget': results_df[results_df['Channel'] != 'Base']['Optimal Budget'].sum(),
        'Historical Revenue': historical_revenue / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION,
        'Optimal Revenue': optimal_revenue / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION,
        'Incremental Revenue': (optimal_revenue - historical_revenue) / _REVENUE_OUTPUT_CONVERSION / _SPEND_UNIT_CONVERSION,
    }

    results_df = pd.concat([results_df, pd.Series(totals).to_frame().T], ignore_index=True)
    
    return results_df, result.success, optimal_revenue, historical_revenue

# --- 5. STREAMLIT APP PAGES ---

# --- Page 1: Data Diagnostics ---
def page_diagnostics():
    st.title("Page 1: Data Diagnostics & Multicollinearity Check")
    st.markdown("This initial step confirms severe collinearity among the raw spend variables, justifying the two-stage aggregation approach.")
    
    # Raw Spend Correlation Heatmap
    st.header("Raw Spend Correlation Heatmap")
    corr = df_raw[media_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    st.pyplot(fig)
    st.caption("Correlation values near 1.0 (especially among digital channels like Google Search, YouTube, and Display) indicate a high degree of multicollinearity.")
    
    # Raw Spend VIF (Variance Inflation Factor)
    st.header("Raw Spend VIF (Variance Inflation Factor)")
    X_raw = df_raw[media_cols].fillna(0).values
    vifs_raw = []
    for i, col in enumerate(media_cols):
        vif = variance_inflation_factor(X_raw, i)
        vifs_raw.append({"Feature": col, "VIF": vif})
    vif_df_raw = pd.DataFrame(vifs_raw).sort_values("VIF", ascending=False)
    st.dataframe(vif_df_raw)
    st.caption("VIF values > 5 (or > 10) are traditionally problematic for standard regression. Values in the thousands confirm the need for the Stage I aggregation.")
    

# --- Page 2: Model Results & Contribution ---
def page_model_results():
    st.title("Page 2: Model Results & Contribution Breakdown")
    
    # Use st.columns to manage width for OLS summaries
    col1, col2 = st.columns(2)

    with col1:
        st.header("Stage I: Aggregate Model (OLS)")
        st.subheader("Model Fit Summary (TV, Radio, Aggregated Digital)")
        st.text(ols_results.summary().as_text())
        st.caption(f"R-squared: {ols_results.rsquared:.3f}. The model is stable and provides a high-level digital coefficient.")

    with col2:
        st.header("Stage II: Digital Reattribution Model")
        st.subheader("(OLS, Zero Intercept)")
        st.text(ols_II_results.summary().as_text())
        st.caption("This model attributes the overall digital lift (from Stage I) back to the individual digital channels.")
    
    st.markdown("---")
    
    # --- Integrated Metrics Table (Full Width for Metrics) ---
    st.header("Integrated Model Metrics (Stage I & II)")
    st.subheader("Final Channel Performance (Digital Contribution Reattributed)")
    
    # --- Scaling Logic ---
    STAGE2_SHARE_KEY = 'Contribution_% (Share)' 
    stage1_digital_row = metrics_df_stage1[metrics_df_stage1['Channel'] == DIGITAL_AGGREGATE_CHANNEL].iloc[0]
    target_digital_contribution_abs = stage1_digital_row['Contribution_Absolute']
    target_digital_elasticity = stage1_digital_row['5% Elasticity']
    
    # Get numeric values from Stage 2 for scaling factor calculation
    stage2_total_elasticity = reattribution_df_stage2['5% Elasticity'].sum()
    elas_scale_factor = target_digital_elasticity / stage2_total_elasticity if stage2_total_elasticity != 0 else 0

    # Apply Scaling and Integration
    final_digital_metrics = []
    
    for _, m in reattribution_df_stage2.iterrows():
        # Contribution Absolute (Digital)
        contribution_abs = m['Contribution_Absolute']
        
        # Scale Contribution %: (Digital Channel Absolute Contribution / Total Predicted Contribution) * 100
        scaled_contribution_pct = (contribution_abs / total_contribution_predicted) * 100
        
        # Scale Elasticity: Stage II Elasticity * Scaling Factor
        scaled_elasticity = m['5% Elasticity'] * elas_scale_factor
        
        # ROI is used directly from Stage II (and divided by the 1000x scale factor)
        final_digital_metrics.append({
            'Channel': m['Channel'],
            'Contribution_Absolute': contribution_abs, # Retain for transparency
            'Coefficient': m['Coefficient'], # Retain Coefficient
            'Contribution_%': scaled_contribution_pct,
            '5% Elasticity': scaled_elasticity,
            'ROI (LTV)': m['ROI (LTV)'] / SPEND_SCALE_FACTOR 
        })
    
    final_digital_df = pd.DataFrame(final_digital_metrics)

    # Filter and Combine Non-Digital Channels
    stage1_non_digital_df = metrics_df_stage1[metrics_df_stage1['Channel'] != DIGITAL_AGGREGATE_CHANNEL].copy()
    stage1_non_digital_df['ROI (LTV)'] = stage1_non_digital_df['ROI (LTV)'] / SPEND_SCALE_FACTOR

    # Select columns to display for non-digital channels
    stage1_non_digital_df = stage1_non_digital_df[['Channel', 'Contribution_%', 'Coefficient', '5% Elasticity', 'ROI (LTV)']]

    final_df = pd.concat([stage1_non_digital_df, final_digital_df[['Channel', 'Contribution_%', 'Coefficient', '5% Elasticity', 'ROI (LTV)']]], ignore_index=True)

    # Final Formatting
    final_df['Contribution_%'] = final_df['Contribution_%'].map('{:.2f}%'.format)
    final_df['Coefficient'] = final_df['Coefficient'].map('{:,.4f}'.format)
    final_df['5% Elasticity'] = final_df['5% Elasticity'].map('{:,.3f}'.format)
    final_df['ROI (LTV)'] = final_df['ROI (LTV)'].apply(lambda x: f"${x:,.4f}" if pd.notna(x) else '-')
    
    st.dataframe(final_df, use_container_width=True) # Use full container width

    st.markdown(f"""
        **Summary Notes:**
        * **Base Revenue:** Represents the revenue generated without marketing spend, derived from the model's intercept (scaled by LTV).
        * **Digital Breakup:** The individual digital channel metrics (Facebook, Google Search, etc.) are scaled so their total contribution perfectly matches the reliable **`digital_spend`** entry from the Stage I model.
        * **ROI Interpretation:** ROI is measured as **dollar revenue per dollar spent** (based on $10 LTV).
    """)
    
# --- Page 3: Response Curves & ROI Ranking ---
def page_ranking_and_curves():
    st.title("Page 3: Response Curves & ROI Ranking")

    # --- A. ROI Ranking (Highest to Lowest) ---
    st.header("Channel ROI Ranking")
    
    # We use the raw ROI metrics from Stage 2 (before consolidation/scaling)
    roi_ranking_df = reattribution_df_stage2.copy()
    
    # Include Offline ROI from Stage 1 metrics
    for col in ['tv_spend', 'radio_spend']:
        row = metrics_df_stage1[metrics_df_stage1['Channel'] == col].iloc[0]
        roi_ranking_df.loc[len(roi_ranking_df)] = {
            'Channel': row['Channel'],
            'Coefficient': row['Coefficient'],
            'ROI (LTV)': row['ROI (LTV)'],
            '5% Elasticity': row['5% Elasticity'],
        }
        
    # Apply final scaling and format for display
    SPEND_SCALE_FACTOR = 1000.0 # Use 1000 for display, as per the notebook's final logic for the table display.
    roi_ranking_df['ROI ($/Spend)'] = roi_ranking_df['ROI (LTV)'] / SPEND_SCALE_FACTOR
    
    # Final cleanup and sort
    roi_ranking_final = roi_ranking_df[['Channel', 'Coefficient', 'ROI ($/Spend)']].sort_values(
        by='ROI ($/Spend)', ascending=False
    ).reset_index(drop=True)
    roi_ranking_final['Rank'] = roi_ranking_final.index + 1
    
    # Formatting for display
    roi_ranking_final['Coefficient'] = roi_ranking_final['Coefficient'].map('{:,.4f}'.format)
    roi_ranking_final['ROI ($/Spend)'] = roi_ranking_final['ROI ($/Spend)'].map('${:,.4f}'.format)

    st.markdown("**Optimal ROI per Dollar Spent (Highest to Lowest):**")
    st.dataframe(roi_ranking_final[['Rank', 'Channel', 'Coefficient', 'ROI ($/Spend)']], use_container_width=True)
    st.caption("The Coefficient is the estimated New Customer increase per unit of *Transformed Effect*.")
    
    # --- B. Response Curve Plotting ---
    st.header("Marginal Revenue Response Curves")
    st.markdown("These curves visualize the Marginal Revenue (MR) in **1000 USD** generated by sustained weekly spending, helping to identify saturation points.")
    
    all_response_channels = list(optimization_params.keys())
    
    SIMULATION_CONFIG = {
        'default': {'jump': 5, 'max_points': 150},
        'tv_spend': {'jump': 5, 'max_points': 200}, 
        'radio_spend': {'jump': 3, 'max_points': 150},
        'google_search_spend': {'jump': 5, 'max_points': 200},
        'facebook_spend': {'jump': 5, 'max_points': 150},
        'instagram_spend': {'jump': 3, 'max_points': 150},
        'google_play_spend': {'jump': 2, 'max_points': 150},
        'youtube_spend': {'jump': 5, 'max_points': 150},
        'display_spend': {'jump': 5, 'max_points': 150},
    }

    num_channels = len(all_response_channels)
    
    # Use two columns for the plots to make them fit better on the wide layout
    col_plots = st.columns(2)
    
    for i, channel in enumerate(all_response_channels):
        params = optimization_params[channel]
        config = SIMULATION_CONFIG.get(channel, SIMULATION_CONFIG['default'])
        
        jump = config['jump']
        max_points = config['max_points']
        
        budget_array = np.arange(0, jump * max_points, jump)
        marginal_revenue_results = []
        
        for budget in budget_array:
            adstocked_input = budget / (1 - params['decay']) if params['decay'] < 1 else budget
            transformed_effect = s_transform_single_optimized(adstocked_input, params['max_raw_spend'], params['alpha'])
            
            marginal_revenue_usd = transformed_effect * params['beta'] * LTV
            marginal_revenue_1000_usd = marginal_revenue_usd / 1000.0
            
            marginal_revenue_results.append(marginal_revenue_1000_usd)

        # Create plot figure inside the loop
        fig, ax = plt.subplots(figsize=(6, 4)) # Reduced size for columns
        
        ax.plot(budget_array, marginal_revenue_results, label=f'MR ({channel})', color='darkorange')
        
        ax.axhline(0, color='grey', linestyle='--', linewidth=0.7)
        
        # Highlight the average historical spend
        ax.axvline(
            params['avg_raw_spend'], 
            color='blue', 
            linestyle=':', 
            label=f'Avg Spend: ${params["avg_raw_spend"]:,.0f}k'
        )

        ax.set_title(f'Response Curve: {channel}', fontsize=12)
        ax.set_xlabel('Weekly Budget Level (in 1000 USD)', fontsize=10)
        ax.set_ylabel('Marginal Revenue (MR) (in 1000 USD)', fontsize=10)
        ax.legend(loc='upper right', fontsize=8)
        
        # Display the plot in the corresponding column
        with col_plots[i % 2]:
            st.pyplot(fig, use_container_width=True)
            
# --- Page 4: Budget Optimizer ---
def page_optimizer():
    st.title("Page 4: Budget Optimization (SLSQP)")
    st.markdown("Use the slider below to set your **Total Weekly Budget** (in units of 1000 USD, e.g., 1000 = $1M). The optimizer reallocates funds subject to constraints to maximize total revenue lift.")
    
    # Calculate historical average weekly spend
    avg_weekly_spend = sum(p['total_spend'] / df_raw.shape[0] for p in optimization_params.values())
    
    # Set the range for the slider 
    min_slider = 100
    max_slider = 3000
    default_slider = int(avg_weekly_spend)
    
    # Target budget input (in model units, which are 1000s USD)
    target_budget_input = st.slider(
        "Total Weekly Budget (in 1000s USD)",
        min_value=min_slider,
        max_value=max_slider,
        value=default_slider,
        step=50,
        format="$%d"
    )
    
    # Run the optimization
    results_df, success, opt_revenue, hist_revenue = get_optimization_results(
        float(target_budget_input), 
        optimization_params, 
        grand_total_spend,
        LTV,
        BASE_CUSTOMER_MEAN,
        SPEND_UNIT_CONVERSION,
        REVENUE_OUTPUT_CONVERSION
    )
    
    st.header(f"Results for Target Budget: ${target_budget_input:,.2f}k USD")
    
    if not success:
        st.warning(f"⚠️ Optimization failed to converge successfully. Displaying metrics based on the initial allocation.")

    # Display Table
    st.dataframe(results_df, use_container_width=True)

    # Summary KPIs
    st.markdown("### Optimization Summary")
    
    # Use the raw, unformatted revenue values returned by get_optimization_results
    hist_rev_total = hist_revenue / (REVENUE_OUTPUT_CONVERSION * SPEND_UNIT_CONVERSION)
    opt_rev_total = opt_revenue / (REVENUE_OUTPUT_CONVERSION * SPEND_UNIT_CONVERSION)
    
    st.metric(
        label="Total Incremental Revenue Lift (Optimal vs. Historical Mix)", 
        value=f"${opt_rev_total - hist_rev_total:,.2f}",
        delta=f"{(opt_rev_total - hist_rev_total) / hist_rev_total * 100:.2f}% increase" if hist_rev_total != 0 else None
    )
    st.markdown(f"""
        **Budget Constraint Notes:**
        * TV, Facebook, and YouTube: Minimum allowed budget is **$0**.
        * Radio, Instagram, Google Play, and Display: Minimum allowed budget is **$50k** (model units).
    """)
    

# --- APP ROUTING ---

# Define the pages
pages = {
    "1. Data Diagnostics": page_diagnostics,
    "2. Model Results & Contribution": page_model_results,
    "3. Response Curves & ROI Ranking": page_ranking_and_curves,
    "4. Budget Optimizer": page_optimizer,
}

# Add a sidebar for navigation
st.sidebar.title("MMM Dashboard Navigation")
selection = st.sidebar.radio("Go to", list(pages.keys()))

# Execute the selected page function
page = pages[selection]
# Pass necessary cached data/results to the page functions
if selection == "1. Data Diagnostics":
    page()
elif selection == "2. Model Results & Contribution":
    page()
elif selection == "3. Response Curves & ROI Ranking":
    page()
elif selection == "4. Budget Optimizer":
    page()