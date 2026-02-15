"""
Configuration module for the Intraday Direction Prediction System.
Contains all environment variables, API keys, and hyperparameters.

Author: Senior Quantitative Trading Engineer
Python 3.10+
"""

from dataclasses import dataclass, field
from typing import Dict, List
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
CACHE_DIR = PROJECT_ROOT / ".cache"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, CACHE_DIR]:
    directory.mkdir(exist_ok=True)


# ============================================================================
# DATA SOURCE CONFIGURATION
# ============================================================================

@dataclass
class DataSourceConfig:
    """Configuration for data sources and APIs."""
    
    # Alpha Vantage (Free tier: 5 calls/min, 500 calls/day)
    alpha_vantage_key: str = field(default_factory=lambda: os.getenv("QXSR2WE588UUTUF1", "demo"))
    
    # Polygon.io (Professional for real-time data)
    polygon_key: str = field(default_factory=lambda: os.getenv("POLYGON_KEY", ""))
    
    # FRED (Federal Reserve Economic Data) - Free, no key needed
    fred_base_url: str = "https://api.stlouisfed.org/fred"
    
    # News APIs
    newsapi_key: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))
    
    # Twitter/X API (for sentiment analysis)
    twitter_bearer_token: str = field(default_factory=lambda: os.getenv("TWITTER_BEARER_TOKEN", ""))
    
    # IB (Interactive Brokers) - For real-time futures data
    ib_account: str = field(default_factory=lambda: os.getenv("IB_ACCOUNT", ""))
    
    # Tiingo - Alternative data source
    tiingo_key: str = field(default_factory=lambda: os.getenv("TIINGO_KEY", ""))
    
    # Market data parameters
    equities: List[str] = field(default_factory=lambda: ["SPY", "DJI", "NASDAQ"])
    futures_symbols: List[str] = field(default_factory=lambda: ["ES", "YM", "NQ"])
    
    # Timeframes for data collection
    intraday_interval: str = "1d"  # 1min, 5min, 15min, 30min, 60min
    lookback_days: int = 730  # 1 year of trading data
    
    # API rate limiting
    api_rate_limit: Dict[str, int] = field(default_factory=lambda: {
        "alpha_vantage": 5,  # calls per minute
        "polygon": 600,
        "newsapi": 100,
    })


# ============================================================================
# FEATURE ENGINEERING CONFIGURATION
# ============================================================================

@dataclass
class FeatureEngineeringConfig:
    """Configuration for feature engineering and gap analysis."""
    
    # Gap analysis thresholds
    gap_volatility_multiplier: float = 2.0  # Number of std deviations for significant gap
    gap_mean_reversion_threshold: float = 0.6  # Min probability to classify as mean-reverting
    gap_fill_threshold: float = 0.9  # % of gap that needs to be filled
    
    # Fair Value calculation
    futures_weight: float = 0.7  # Weight of futures in FV calculation
    spot_weight: float = 0.3  # Weight of spot price
    drift_weight: float = 0.15  # Weight of pre-announcement drift
    
    # Technical indicators
    sma_periods: List[int] = field(default_factory=lambda: [20, 50, 200])
    rsi_period: int = 14
    atr_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    
    # Volatility regimes
    volatility_percentiles: List[float] = field(default_factory=lambda: [0.25, 0.75])
    
    # Lead-lag analysis
    max_lag_minutes: int = 60  # Maximum lag to test between futures and spot
    correlation_window: int = 252  # Trading days for correlation calculation
    
    # Pre-announcement drift
    drift_window_before: int = 30  # Minutes before announcement
    drift_window_after: int = 30  # Minutes after announcement


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    
    # ARIMA parameters
    arima_p: int = 1
    arima_d: int = 1
    arima_q: int = 1
    arima_seasonal: bool = True
    
    # EGARCH parameters (Exponential GARCH for asymmetric volatility)
    egarch_p: int = 1
    egarch_o: int = 1
    egarch_q: int = 1
    egarch_gamma: float = -0.1  # Leverage effect parameter
    
    # LSTM-GRU parameters
    sequence_length: int = 100  # Number of time steps
    lstm_units: int = 64
    gru_units: int = 32
    dense_units: int = 16
    dropout_rate: float = 0.3
    recurrent_dropout: float = 0.2
    
    # Training parameters
    batch_size: int = 32
    epochs: int = 50
    validation_split: float = 0.2
    learning_rate: float = 0.001
    optimizer: str = "adam"
    loss_function: str = "binary_crossentropy"
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_monitor: str = "val_auc"
    early_stopping_mode: str = "max"
    
    # Model ensemble
    use_ensemble: bool = True
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        "arima": 0.15,
        "egarch": 0.10,
        "lstm_gru": 0.50,
        "sentiment": 0.15,
        "macro": 0.10,
    })


# ============================================================================
# SENTIMENT ANALYSIS CONFIGURATION
# ============================================================================

@dataclass
class SentimentConfig:
    """Configuration for NLP sentiment analysis using FinBERT."""
    
    # Model details
    model_name: str = "yiyanghkust/finbert-tone"
    backup_model: str = "yiyanghkust/finbert-pretrain"
    
    # Data sources for sentiment
    news_sources: List[str] = field(default_factory=lambda: [
        "reuters.com", "bloomberg.com", "cnbc.com", "marketwatch.com"
    ])
    
    # Sentiment parameters
    max_sequence_length: int = 512
    batch_size_inference: int = 16
    
    # Aggregation windows
    sentiment_lookback_minutes: int = 60
    sentiment_aggregation: str = "exponential_weighted"  # or "simple_average"
    
    # Score calibration
    positive_threshold: float = 0.6
    negative_threshold: float = 0.4
    neutral_threshold: float = (0.4, 0.6)  # Range for neutral


# ============================================================================
# MACRO EVENTS CONFIGURATION
# ============================================================================

@dataclass
class MacroEventsConfig:
    """Configuration for macroeconomic event handling."""
    
    # FOMC announcement calendar
    fed_announcement_times: List[str] = field(default_factory=lambda: [
        "14:00",  # FOMC decision announcement EST
    ])
    
    # CPI announcement (typically 8:30 AM EST)
    cpi_announcement_time: str = "08:30"
    
    # Pre-announcement drift window
    pre_drift_minutes: int = 30
    post_drift_minutes: int = 30
    
    # Expected impact factors
    expected_move_fed: float = 0.003  # 0.3% expected move around Fed
    expected_move_cpi: float = 0.002  # 0.2% expected move around CPI
    
    # Calendar
    macro_calendar_source: str = "investing.com"  # or "tradingeconomics.com"


# ============================================================================
# CALIBRATION CONFIGURATION
# ============================================================================

@dataclass
class CalibrationConfig:
    """Configuration for probabilistic calibration."""
    
    # Brier Score
    calculate_brier_score: bool = True
    brier_score_window: int = 252  # Last N predictions
    
    # Isotonic Regression
    use_isotonic_regression: bool = True
    isotonic_output_bounds: tuple = (0.0, 1.0)
    
    # Calibration curve parameters
    n_bins: int = 10
    strategy: str = "uniform"  # 'uniform' or 'quantile'
    
    # Platt Scaling (alternative to isotonic)
    use_platt_scaling: bool = False
    platt_iterations: int = 100


# ============================================================================
# BACKTESTING CONFIGURATION
# ============================================================================

@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    
    # Time range
    backtest_start_date: str = "2022-01-01"
    backtest_end_date: str = "2024-12-31"
    
    # Market hours (EST)
    market_open_time: str = "09:30"
    market_close_time: str = "16:00"
    
    # Prediction window
    prediction_horizon: str = "1d"  # 1d for next trading day close
    
    # Performance metrics
    calculate_sharpe_ratio: bool = True
    calculate_sortino_ratio: bool = True
    risk_free_rate: float = 0.05  # Annual


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

@dataclass
class LoggingConfig:
    """Configuration for logging."""
    
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: Path = field(default_factory=lambda: LOGS_DIR / "trading_system.log")
    
    # Console output
    console_output: bool = True
    
    # File rotation
    max_log_size: int = 10 * 1024 * 1024  # 10 MB
    backup_count: int = 5


# ============================================================================
# INSTANTIATE GLOBAL CONFIGURATIONS
# ============================================================================

# These are instantiated at module load time
data_source_config = DataSourceConfig()
feature_engineering_config = FeatureEngineeringConfig()
model_config = ModelConfig()
sentiment_config = SentimentConfig()
macro_events_config = MacroEventsConfig()
calibration_config = CalibrationConfig()
backtest_config = BacktestConfig()
logging_config = LoggingConfig()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_config_summary() -> str:
    """Returns a summary of all configurations."""
    summary = f"""
    === INTRADAY PREDICTION SYSTEM CONFIGURATION ===
    
    PROJECT DIRECTORIES:
    - Data: {DATA_DIR}
    - Models: {MODELS_DIR}
    - Logs: {LOGS_DIR}
    
    DATA SOURCES:
    - Equities: {data_source_config.equities}
    - Futures: {data_source_config.futures_symbols}
    - Intraday Interval: {data_source_config.intraday_interval}
    
    MODEL ARCHITECTURE:
    - LSTM Units: {model_config.lstm_units}
    - GRU Units: {model_config.gru_units}
    - Sequence Length: {model_config.sequence_length}
    - Use Ensemble: {model_config.use_ensemble}
    
    SENTIMENT:
    - Model: {sentiment_config.model_name}
    - Lookback: {sentiment_config.sentiment_lookback_minutes} minutes
    
    CALIBRATION:
    - Use Isotonic Regression: {calibration_config.use_isotonic_regression}
    - Calculate Brier Score: {calibration_config.calculate_brier_score}
    
    BACKTEST PERIOD: {backtest_config.backtest_start_date} to {backtest_config.backtest_end_date}
    """
    return summary
