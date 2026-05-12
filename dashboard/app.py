import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import sys
from datetime import datetime, timedelta

# === UNIVERSAL PATH RESOLUTION ===
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =================================

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from sqlalchemy import create_engine
import config

# --- PAGE SETUP ---
st.set_page_config(page_title="Quantitative Portfolio Dashboard", layout="wide", page_icon="🏛️")

# --- INITIALIZATION ---
@st.cache_resource
def get_alpaca_clients():
    api_key = getattr(config, 'ALPACA_API_KEY', os.getenv("ALPACA_API_KEY"))
    secret_key = getattr(config, 'ALPACA_SECRET_KEY', os.getenv("ALPACA_SECRET_KEY"))
    is_paper = getattr(config, 'ALPACA_PAPER', os.getenv("ALPACA_PAPER", "True")) == "True"
    
    trade_client = TradingClient(api_key, secret_key, paper=is_paper)
    data_client = StockHistoricalDataClient(api_key, secret_key)
    return trade_client, data_client

@st.cache_resource
def get_db_engine():
    db_user = getattr(config, 'DB_USER', os.getenv('DB_USER', 'quant_admin'))
    db_pass = getattr(config, 'DB_PASS', os.getenv('DB_PASS', 'super_secure_password'))
    db_host = getattr(config, 'DB_HOST', os.getenv('DB_HOST', 'quant_postgres'))
    db_port = getattr(config, 'DB_PORT', os.getenv('DB_PORT', '5432'))
    db_name = getattr(config, 'DB_NAME', os.getenv('DB_NAME', 'quant_fund'))
    engine_url = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
    try:
        return create_engine(engine_url)
    except:
        return None

engine = get_db_engine()
try:
    trade_client, data_client = get_alpaca_clients()
except Exception as e:
    trade_client, data_client = None, None

# --- SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Dashboard Controls")
market_choice = st.sidebar.radio("Select Market:", ["US Equities", "Cryptocurrency"])

if engine:
    st.sidebar.success("🗄️ Live Database Connection:\n\n**quant_postgres Connected**")
else:
    st.sidebar.error("Database connection failed.")

min_sharpe = st.sidebar.slider("Minimum Sharpe Ratio Filter", 0.00, 3.00, 1.50, 0.01)

# --- MAIN PAGE HEADER ---
st.title("🏛️ Quantitative Portfolio Dashboard")

# --- TABS SETUP ---
tab1, tab2, tab3 = st.tabs(["📈 Backtest Leaderboard", "📊 Holistic Portfolio Alpha (Fama-French)", "📉 Benchmark Comparison"])

# ==========================================
# TAB 1: BACKTEST LEADERBOARD (Restored)
# ==========================================
with tab1:
    st.subheader("📊 Live Database Aggregation Metrics")
    
    if engine:
        table_name = "optimization_equities" if market_choice == "US Equities" else "optimization_crypto"
        try:
            df_opt = pd.read_sql(f"SELECT * FROM {table_name}", engine)
            df_filtered = df_opt[df_opt['Test_Sharpe'] >= min_sharpe]
            
            # Aggregation Math
            avg_sharpe = df_filtered['Test_Sharpe'].mean() if not df_filtered.empty else 0
            avg_return = df_filtered['Test_Return'].mean() * 100 if 'Test_Return' in df_filtered.columns and not df_filtered.empty else 0
            avg_dd = df_filtered['Max_Drawdown'].mean() * 100 if 'Max_Drawdown' in df_filtered.columns and not df_filtered.empty else 0
            active_assets = len(df_filtered)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average Sharpe Ratio", f"{avg_sharpe:.2f}")
            col2.metric("Average Annual Return", f"{avg_return:.2f}%")
            col3.metric("Average Max Drawdown", f"{avg_dd:.2f}%")
            col4.metric("Active Tradable Assets", active_assets)
            
            st.markdown("---")
            st.subheader(f"Top Strategies ({market_choice})")
            
            # Reorder columns to match your screenshot
            display_cols = ['Ticker', 'Strategy', 'Best_Parameters', 'Test_Sharpe']
            if 'Test_Return' in df_filtered.columns: display_cols.append('Test_Return')
            if 'Max_Drawdown' in df_filtered.columns: display_cols.append('Max_Drawdown')
            
            st.dataframe(df_filtered[display_cols].sort_values(by="Test_Sharpe", ascending=False), use_container_width=True)
            
            # === RESTORED RISK & FACTOR ANALYSIS ===
            st.markdown("---")
            st.subheader("🛡️ Risk Analysis & Strategy Factors")
            
            col_risk, col_factor = st.columns(2)
            
            with col_risk:
                if 'Max_Drawdown' in df_filtered.columns and 'Test_Return' in df_filtered.columns:
                    fig_risk = go.Figure()
                    fig_risk.add_trace(go.Scatter(
                        x=df_filtered['Max_Drawdown'] * 100,
                        y=df_filtered['Test_Return'] * 100,
                        mode='markers',
                        marker=dict(
                            size=12,
                            color=df_filtered['Test_Sharpe'],
                            colorscale='Viridis',
                            showscale=True,
                            colorbar=dict(title="Sharpe")
                        ),
                        text=df_filtered['Ticker'] + " (" + df_filtered['Strategy'] + ")"
                    ))
                    fig_risk.update_layout(
                        title="Risk vs Reward Profile",
                        xaxis_title="Max Drawdown (%)",
                        yaxis_title="Annual Return (%)",
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig_risk, use_container_width=True)
                else:
                    st.info("Return/Drawdown data missing for Risk scatter plot.")

            with col_factor:
                strat_counts = df_filtered['Strategy'].value_counts()
                fig_factor = go.Figure(data=[go.Pie(
                    labels=strat_counts.index, 
                    values=strat_counts.values, 
                    hole=.4,
                    marker=dict(colors=['#00ff9d', '#00b8ff', '#9d00ff', '#ff009d', '#ff9d00', '#ffea00'])
                )])
                fig_factor.update_layout(
                    title="Factor Distribution (By Strategy Model)",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_factor, use_container_width=True)
            
        except Exception as e:
            st.warning(f"Could not load data from {table_name}. Have you run the backtester yet?")

# ==========================================
# TAB 2: FAMA-FRENCH
# ==========================================
with tab2:
    st.subheader("📈 Fama-French Factor Analysis")
    st.info("Your Fama-French Regression plots and portfolio Alpha details will render here.")
    # (If you have specific Streamlit code for your FF charts, you can paste it right here!)

# ==========================================
# TAB 3: BENCHMARK COMPARISON (New!)
# ==========================================
with tab3:
    st.subheader("📉 Live Portfolio vs. SPY Benchmark")
    
    # 1. Controls specific to the chart
    col_ctrl, _ = st.columns([1, 3])
    with col_ctrl:
        period_map = {"1 Month": "1M", "3 Months": "3M", "6 Months": "6M", "1 Year": "1A"}
        selected_period = st.selectbox("Select Chart Horizon:", list(period_map.keys()), index=1)
        period_code = period_map[selected_period]
    
    st.markdown("---")
    
    # 2. Live Account Metrics
    if trade_client:
        try:
            account = trade_client.get_account()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Equity", f"${float(account.equity):,.2f}")
            c2.metric("Buying Power", f"${float(account.buying_power):,.2f}")
            c3.metric("Cash", f"${float(account.cash):,.2f}")
            day_pnl = float(account.equity) - float(account.last_equity)
            day_pnl_pct = (day_pnl / float(account.last_equity)) * 100 if float(account.last_equity) > 0 else 0
            c4.metric("Today's P&L", f"${day_pnl:,.2f}", f"{day_pnl_pct:.2f}%")
        except Exception as e:
            st.warning("Could not fetch live account metrics.")
            
    st.markdown("---")
    
    # 3. SPY vs Portfolio Chart Logic
    if trade_client and data_client:
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            hist_req = GetPortfolioHistoryRequest(period=period_code, timeframe="1D")
            portfolio_history = trade_client.get_portfolio_history(hist_req)
            
            if not portfolio_history.timestamp or len(portfolio_history.timestamp) < 2:
                st.info("⏳ Not enough account history to generate a chart yet. Check back tomorrow!")
            else:
                df_port = pd.DataFrame({'timestamp': portfolio_history.timestamp, 'Equity': portfolio_history.equity})
                df_port['Date'] = pd.to_datetime(df_port['timestamp'], unit='s').dt.date
                df_port['Date'] = pd.to_datetime(df_port['Date'])
                df_port.set_index('Date', inplace=True)
                
                # === BUG FIX 1: Bulletproof Zero & NaN Handling ===
                df_port['Equity'] = pd.to_numeric(df_port['Equity'], errors='coerce')
                df_port['Equity'] = df_port['Equity'].replace(0.0, pd.NA) # Replace 0s with NaN to prevent Infinity math
                df_port['Equity'] = df_port['Equity'].ffill().bfill()     # Backfill the $100k deposit to Feb
                
                first_equity = df_port['Equity'].iloc[0]
                if pd.notna(first_equity) and first_equity != 0:
                    df_port['Portfolio % Return'] = ((df_port['Equity'] / first_equity) - 1) * 100
                else:
                    df_port['Portfolio % Return'] = 0.0
                
                start_date = df_port.index.min()
                end_date = df_port.index.max()
                
                spy_req = StockBarsRequest(
                    symbol_or_symbols="SPY", timeframe=TimeFrame.Day,
                    start=start_date, end=end_date + timedelta(days=2),
                    feed=DataFeed.IEX 
                )
                spy_bars = data_client.get_stock_bars(spy_req)
                
                if spy_bars.data and "SPY" in spy_bars.data:
                    df_spy = spy_bars.df.reset_index()
                    close_col = 'close' if 'close' in df_spy.columns else 'Close'
                    
                    df_spy['Date'] = pd.to_datetime(df_spy['timestamp']).dt.date
                    df_spy['Date'] = pd.to_datetime(df_spy['Date'])
                    df_spy.set_index('Date', inplace=True)
                    df_spy = df_spy[~df_spy.index.duplicated(keep='last')]
                    
                    df_spy[close_col] = pd.to_numeric(df_spy[close_col], errors='coerce').ffill()
                    first_spy = df_spy[close_col].iloc[0]
                    df_spy['SPY % Return'] = ((df_spy[close_col] / first_spy) - 1) * 100
                    
                    df_merged = df_port[['Portfolio % Return']].join(df_spy[['SPY % Return']], how='outer')
                    df_merged = df_merged.ffill().bfill()
                else:
                    df_merged = df_port[['Portfolio % Return']]
                    df_merged['SPY % Return'] = 0.0

                fig = go.Figure()
                # === BUG FIX 2: Added connectgaps=True so Plotly draws through missing dates ===
                fig.add_trace(go.Scatter(x=df_merged.index, y=df_merged['Portfolio % Return'], 
                                         mode='lines', name='Algo Portfolio', line=dict(color='#00ff9d', width=3),
                                         connectgaps=True)) 
                fig.add_trace(go.Scatter(x=df_merged.index, y=df_merged['SPY % Return'], 
                                         mode='lines', name='SPY Benchmark', line=dict(color='#a0a0a0', width=2, dash='dot'),
                                         connectgaps=True))
                
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    yaxis_title="Cumulative Return (%)", xaxis_title="Date",
                    hovermode="x unified", legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
                )
                fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.1)')
                fig.update_xaxes(showgrid=False)
                
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.error(f"Failed to generate performance chart: {e}")