import os
import pandas as pd
from sqlalchemy import create_engine
import logging

logger = logging.getLogger(__name__)

# Fetch credentials from Docker's injected .env
DB_USER = os.getenv('POSTGRES_USER', 'quant_admin')
DB_PASS = os.getenv('POSTGRES_PASSWORD', 'super_secure_password')
DB_HOST = os.getenv('DB_HOST', 'localhost')  # Defaults to localhost if run outside Docker
DB_PORT = os.getenv('POSTGRES_PORT', '5432')
DB_NAME = os.getenv('POSTGRES_DB', 'quant_fund')

# Create the SQLAlchemy Engine
DATABASE_URI = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(DATABASE_URI)

def save_optimization_results(df: pd.DataFrame, is_crypto: bool):
    """Saves the backtest leaderboard directly into the PostgreSQL database."""
    if df.empty:
        return
        
    table_name = 'optimization_crypto' if is_crypto else 'optimization_equities'
    
    try:
        # if_exists='replace' will overwrite the old leaderboard with your latest run
        df.to_sql(table_name, engine, if_exists='replace', index=False)
        logger.info(f"✅ Successfully saved leaderboard to Database Table: {table_name}")
    except Exception as e:
        logger.error(f"❌ Database Save Error: {e}")

def load_optimization_results(is_crypto: bool) -> pd.DataFrame:
    """Loads the latest leaderboard from the PostgreSQL database."""
    table_name = 'optimization_crypto' if is_crypto else 'optimization_equities'
    
    try:
        df = pd.read_sql_table(table_name, engine)
        return df
    except ValueError:
        # ValueError happens if the table doesn't exist yet
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"❌ Database Load Error: {e}")
        return pd.DataFrame()