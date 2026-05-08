# 1. Build and start the trading environment
make build
make up

# 2. Train the AI Meta-Labeling & HMM Regime Models
make train-all

# 3. Run a Backtest to populate the PostgreSQL Database
make backtest-crypto
