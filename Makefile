# ==============================================================================
# ALGOTRADER V5.0 - AUTOMATION COMMANDS
# ==============================================================================

.PHONY: build up down logs train-equities train-crypto train-all backtest-equities backtest-crypto clean

# --- Docker Environment Controls ---
build:
	@echo "🛠️ Building Docker containers..."
	docker compose build --no-cache

up:
	@echo "🚀 Starting AlgoTrader v5.0..."
	docker compose up -d
	@echo "✅ Dashboard running at http://localhost:8501"

down:
	@echo "🛑 Stopping all containers..."
	docker compose down

logs:
	@echo "📜 Tailing Telegram Bot logs..."
	docker compose logs -f telegram_bot

# --- Machine Learning Training ---
train-equities:
	@echo "🧠 Training US Equities Models (HMM & XGBoost)..."
	docker exec -it quant_telegram_bot python ml_models/train_hmm.py
	docker exec -it quant_telegram_bot python ml_models/train_ensemble.py

train-crypto:
	@echo "🪙 Training Crypto Models (HMM & XGBoost)..."
	docker exec -it quant_telegram_bot python ml_models/train_hmm_crypto.py
	docker exec -it quant_telegram_bot python ml_models/train_ensemble_crypto.py

train-all: train-equities train-crypto
	@echo "🎉 All AI Brains successfully trained!"

# --- Bayesian Backtesting ---
backtest-equities:
	@echo "📈 Running US Equities Bayesian Optimization..."
	docker exec -it quant_telegram_bot python backtesting/run_equities_opt.py --ticker-file data/tickers.txt --strategies 1,2,3,4,5,6,7,8 --trials 50

backtest-crypto:
	@echo "🚀 Running Crypto Bayesian Optimization..."
	docker exec -it quant_telegram_bot python backtesting/run_crypto_opt.py --ticker-file data/crypto_tickers.txt --strategies 1,2,3,4,5,6,7,8 --trials 50

# --- System Cleanup ---
clean:
	@echo "🧹 Cleaning up unused Docker artifacts..."
	docker system prune -f

	# ... (保留你之前的 build, up, down 等指令)

# --- 同時執行美股與加密貨幣回測 (Parallel Backtesting) ---
# 注意：底下的縮排必須使用一個 "Tab" 鍵，不能用空白鍵
backtest-all:
	@echo "🚀 Starting PARALLEL Backtests (Equities + Crypto)..."
	$(MAKE) -j 2 backtest-equities backtest-crypto

run-stat-arb:
	python module_4_neutral/stat_arb_pipeline.py

run-crypto-arb:
	python module_4_neutral/crypto_arbitrage_bot.py