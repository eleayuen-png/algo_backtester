"""
Quant Trading Interactive Dashboard
===================================
Built with Streamlit & Plotly.
Reads backtest optimization results directly from PostgreSQL!
"""

import streamlit as st
import pandas as pd
import os
import sys
import json
import ast
import plotly.express as px

import os
import sys

# 1. Get the directory where app.py is located (dashboard/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Go up one level to set the main project folder (algo_backtester/) as ROOT_DIR
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# 3. Add ROOT_DIR to the system path so Streamlit can find your other folders
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# ✅ CLEAN ABSOLUTE IMPORTS (No sys.path.append hacks!)
from core.database import load_optimization_results
from core.paths import PROJECT_ROOT

# --- PAGE CONFIG ---
st.set_page_config(page_title="AlgoTrader Dashboard", page_icon="📈", layout="wide")
st.title("🏛️ Quantitative Portfolio Dashboard")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Dashboard Controls")
market_choice = st.sidebar.radio("Select Market:", ["US Equities", "Cryptocurrency"])
is_crypto = market_choice == "Cryptocurrency"

# --- FETCH FROM POSTGRESQL ---
# We use @st.cache_data(ttl=60) so Streamlit doesn't query the database 
# every single time you move a slider, but refreshes every 60 seconds.
@st.cache_data(ttl=60)
def fetch_db_data(crypto_flag: bool):
    return load_optimization_results(is_crypto=crypto_flag)

df = fetch_db_data(is_crypto)

if df.empty:
    st.error(f"No data found in the PostgreSQL Database for {market_choice}. Please run the Bayesian Backtester first.")
    st.stop()

# --- UI INDICATOR ---
st.sidebar.success(f"🗄️ **Live Database Connection:**\n`quant_postgres` Connected")

# Interactive Filters
min_sharpe = st.sidebar.slider("Minimum Sharpe Ratio Filter", 0.0, 3.0, 1.5, 0.1)
df_filtered = df[df['Test_Sharpe'] >= min_sharpe].copy()

if df_filtered.empty:
    st.warning("No strategies met your filter criteria. Try lowering the Minimum Sharpe slider.")
    st.stop()

# --- TABS LAYOUT ---
tab1, tab2 = st.tabs(["🔬 Backtest Leaderboard", "📈 Holistic Portfolio Alpha (Fama-French)"])

# ==============================================================================
# TAB 1: BACKTEST LEADERBOARD
# ==============================================================================
with tab1:
    st.markdown("### 📊 Live Database Aggregation Metrics")
    col1, col2, col3, col4 = st.columns(4)

    avg_sharpe = df_filtered['Test_Sharpe'].mean()
    avg_return = df_filtered['Test_Return'].mean() * 100
    avg_dd = df_filtered['Max_Drawdown'].mean() * 100
    total_assets = len(df_filtered['Ticker'].unique())

    col1.metric("Average Sharpe Ratio", f"{avg_sharpe:.2f}")
    col2.metric("Average Annual Return", f"{avg_return:.2f}%")
    col3.metric("Average Max Drawdown", f"{avg_dd:.2f}%")
    col4.metric("Active Tradable Assets", total_assets)

    st.divider()
    
    st.header(f"Top Strategies ({market_choice})")
    st.dataframe(df_filtered, use_container_width=True)
    
    # --- RISK VS REWARD SCATTER ---
    st.markdown("### 🎯 Risk vs. Reward Scatter Plot")
    df_filtered['Drawdown_Pct'] = df_filtered['Max_Drawdown'].abs() * 100
    df_filtered['Return_Pct'] = df_filtered['Test_Return'] * 100

    fig_scatter = px.scatter(
        df_filtered,
        x="Drawdown_Pct",
        y="Return_Pct",
        color="Strategy",
        size="Test_Sharpe",
        hover_name="Ticker",
        hover_data=["Test_Sharpe", "Best_Parameters"],
        labels={"Drawdown_Pct": "Max Drawdown (%)", "Return_Pct": "Annualized Return (%)"},
        template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"
    )
    fig_scatter.update_xaxes(autorange="reversed") 
    st.plotly_chart(fig_scatter, use_container_width=True)

    # --- STRATEGY PIE & PARAM SENSITIVITY ---
    colA, colB = st.columns(2)
    with colA:
        st.markdown("### 🥧 Strategy Allocation")
        strategy_counts = df_filtered['Strategy'].value_counts().reset_index()
        strategy_counts.columns = ['Strategy', 'Count']
        fig_pie = px.pie(strategy_counts, values='Count', names='Strategy', hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)

    with colB:
        st.markdown("### 🔍 Parameter Sensitivity Parsing")
        selected_strategy = st.selectbox("Select Strategy to Analyze:", df_filtered['Strategy'].unique())
        strat_df = df_filtered[df_filtered['Strategy'] == selected_strategy]
        try:
            parsed_params = strat_df['Best_Parameters'].apply(ast.literal_eval).tolist()
            param_df = pd.DataFrame(parsed_params)
            st.dataframe(param_df.describe().T[['mean', 'min', '50%', 'max']], use_container_width=True)
        except Exception:
            st.warning("Could not parse parameters for this strategy.")

# ==============================================================================
# TAB 2: FAMA-FRENCH ALPHA ANALYSIS
# ==============================================================================
with tab2:
    st.header("Holistic Fama-French 5-Factor Analysis")
    st.markdown("This tab displays the aggregated Alpha and Beta tilts of your active live portfolio.")
    
    suffix = "_crypto" if is_crypto else ""
    json_path = os.path.join(ROOT_DIR, 'module_5_infrastructure', f"portfolio_ff_metrics{suffix}.json")
    returns_path = os.path.join(ROOT_DIR, 'module_5_infrastructure', f"portfolio_ff_returns{suffix}.csv")
    
    if not os.path.exists(json_path) or not os.path.exists(returns_path):
        st.warning(f"⚠️ Fama-French data not found for {market_choice}. Please run `/alpha` or `/alphacrypto` in Telegram.")
    else:
        with open(json_path, 'r') as f:
            ff_metrics = json.load(f)
            
        st.caption(f"Last Updated: {ff_metrics['last_updated']} | Strategies Analyzed: {ff_metrics['strategies_analyzed']}")
        
        col1, col2, col3, col4 = st.columns(4)
        daily_alpha_pct = ff_metrics['alpha_daily'] * 100
        p_val = ff_metrics['alpha_pvalue']
        
        col1.metric("Daily Alpha", f"{daily_alpha_pct:.3f}%", 
                    delta="Significant Edge" if p_val < 0.05 else "Insignificant (Random)",
                    delta_color="normal" if p_val < 0.05 else "off")
        col2.metric("P-Value", f"{p_val:.4f}")
        col3.metric("Market Beta (Mkt-RF)", f"{ff_metrics['market_beta']:.2f}")
        col4.metric("Model Confidence (R²)", f"{ff_metrics['r_squared']:.2f}")
        
        st.divider()
        
        st.subheader("📊 Portfolio Factor Exposures")
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        f_col1.metric("Size Tilt (SMB)", f"{ff_metrics['smb_beta']:.2f}")
        f_col2.metric("Value Tilt (HML)", f"{ff_metrics['hml_beta']:.2f}")
        f_col3.metric("Quality Tilt (RMW)", f"{ff_metrics['rmw_beta']:.2f}")
        f_col4.metric("Investment (CMA)", f"{ff_metrics['cma_beta']:.2f}")

        st.subheader("📈 Cumulative Returns: Portfolio vs. Market")
        try:
            rets_df = pd.read_csv(returns_path, index_col=0, parse_dates=True)
            cum_rets = ((1 + rets_df).cumprod() - 1) * 100 
            cum_rets.rename(columns={"Strategy_Return": "Your Portfolio", "Mkt-RF": "S&P 500 (Market)"}, inplace=True)
            
            fig_returns = px.line(cum_rets, labels={'value': 'Cumulative Return (%)', 'Date': 'Date'})
            fig_returns.update_traces(line=dict(width=2))
            fig_returns.data[0].line.color = '#00FFAA' 
            st.plotly_chart(fig_returns, use_container_width=True)
        except Exception as e:
            st.error(f"Could not load cumulative returns chart: {e}")