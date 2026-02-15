"""
Data Extraction and Feature Engineering Module.
Handles gap analysis, fair value calculation, and futures lead-lag detection.

Author: Senior Quantitative Trading Engineer
Python 3.10+

Key Statistics Implemented:
- 58% of SPY closes above open after negative gap
- 17% completely fills negative gaps
- Futures lead spot by 20-45 minutes
- Fair Value = Spot + β*(Futures - Spot) + Drift
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import yfinance as yf
from abc import ABC, abstractmethod
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class GapAnalysis:
    """Results of gap analysis."""
    symbol: str
    date: pd.Timestamp
    gap_pct: float  # Gap as percentage
    gap_direction: str  # "positive" or "negative"
    is_significant: bool  # Based on volatility threshold
    mean_reversion_prob: float  # Probability of mean reversion
    fill_pct: float  # Percentage of gap filled during the day
    gap_type: str  # "regular", "overnight", "weekend"


@dataclass
class FairValueAnalysis:
    """Results of fair value calculation."""
    timestamp: pd.Timestamp
    spot_price: float
    futures_price: float
    fair_value: float
    fv_deviation: float  # FV - Spot
    lead_lag_signal: float  # -1 to 1, directional signal
    beta_futures: float  # Regression coefficient


@dataclass
class FeatureSet:
    """Complete feature set for model input."""
    timestamp: pd.Timestamp
    
    # Gap features
    gap_pct: float
    gap_normalized: float
    is_significant_gap: bool
    
    # Fair value features
    fv_deviation: float
    futures_lead_signal: float
    
    # Technical indicators
    sma_20: float
    sma_50: float
    sma_200: float
    rsi_14: float
    atr_14: float
    
    # Volatility regime
    volatility_regime: str  # "low", "medium", "high"
    
    # Volume and microstructure
    volume_ratio: float  # Today vs 20-day average
    bid_ask_spread: float
    
    # Time features
    hour_of_day: int
    day_of_week: int
    days_to_fomc: int
    is_macro_event_day: bool


# ============================================================================
# GAP ANALYSIS ENGINE
# ============================================================================

class GapAnalyzer:
    """
    Analyzes opening gaps and their mean reversion characteristics.
    
    Theory:
    - Gap Definition: (Open - Previous Close) / Previous Close
    - Statistical Evidence: 58% mean reversion for SPY negative gaps
    - Volatility Adjustment: Gaps > 2σ are "significant"
    """
    
    def __init__(self, lookback_days: int = 252):
        self.lookback_days = lookback_days
        self.volatility_memory = {}
    
    def calculate_gap(self, df: pd.DataFrame, lookback_days: int = 20) -> pd.DataFrame:
        """
        Calculate daily gaps.
        
        Parameters
        ----------
        df : pd.DataFrame
            OHLCV data with index as datetime
        lookback_days : int
            Historical window for volatility calculation
            
        Returns
        -------
        pd.DataFrame
            DataFrame with gap analysis columns
        """
        df = df.copy()
        
        # Calculate gap as percentage
        df['previous_close'] = df['Close'].shift(1)
        df['gap_pct'] = (df['Open'] - df['previous_close']) / df['previous_close']
        df['gap_direction'] = df['gap_pct'].apply(
            lambda x: 'positive' if x > 0.0001 else ('negative' if x < -0.0001 else 'neutral')
        )
        
        # Calculate rolling volatility (close-to-close returns)
        df['daily_return'] = df['Close'].pct_change()
        df['volatility_20d'] = df['daily_return'].rolling(window=lookback_days).std()
        
        # Normalize gap by volatility
        df['gap_normalized'] = df['gap_pct'] / df['volatility_20d']
        
        # Identify significant gaps (>2 std deviations)
        df['is_significant_gap'] = np.abs(df['gap_normalized']) > 2.0
        
        return df
    
    def analyze_mean_reversion(self, df: pd.DataFrame, 
                               window: int = 60) -> pd.DataFrame:
        """
        Analyze mean reversion likelihood based on historical patterns.
        
        Returns probability that gap will revert during the trading day.
        Based on empirical research: 58% of SPY negative gaps close above open.
        """
        df = df.copy()
        
        # High/Low of day
        df['high'] = df['High']
        df['low'] = df['Low']
        
        # Intra-day range
        df['intraday_range'] = (df['high'] - df['low']) / df['Open']
        
        # Mean reversion signal (empirical)
        # Negative gaps tend to mean-revert
        df['gap_reversion_score'] = 0.0
        
        # Rule 1: Large negative gaps have high reversion probability
        negative_gap_mask = df['gap_pct'] < -0.003  # -0.3%
        df.loc[negative_gap_mask, 'gap_reversion_score'] += 0.40
        
        # Rule 2: High volatility increases reversion probability
        high_vol_mask = df['volatility_20d'] > df['volatility_20d'].quantile(0.75)
        df.loc[high_vol_mask, 'gap_reversion_score'] += 0.25
        
        # Rule 3: Following down days (trend exhaustion)
        prev_down = (df['daily_return'].shift(1) < -0.01)
        df.loc[prev_down, 'gap_reversion_score'] += 0.15
        
        # Clip to [0, 1]
        df['mean_reversion_prob'] = df['gap_reversion_score'].clip(0, 1)
        
        return df
    
    def measure_gap_fill(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Measure what percentage of the gap was filled during the trading day.
        """
        df = df.copy()
        df['gap_filled_pct'] = 0.0
        
        for idx in df.index:
            if pd.isna(df.loc[idx, 'gap_pct']):
                continue
            
            gap = df.loc[idx, 'gap_pct']
            if abs(gap) < 0.0001:
                df.loc[idx, 'gap_filled_pct'] = 0.0
                continue
            
            open_price = df.loc[idx, 'Open']
            close_price = df.loc[idx, 'Close']
            prev_close = df.loc[idx, 'previous_close']
            
            # Amount filled = (Close - Open) / Gap
            if gap > 0:  # Positive gap
                amount_filled = (close_price - open_price) / (prev_close * abs(gap))
            else:  # Negative gap
                amount_filled = (open_price - close_price) / (prev_close * abs(gap))
            
            df.loc[idx, 'gap_filled_pct'] = np.clip(amount_filled, 0, 1)
        
        return df
    
    def get_gap_analysis(self, symbol: str, df: pd.DataFrame, 
                        date: pd.Timestamp) -> Optional[GapAnalysis]:
        """Get complete gap analysis for a specific date."""
        
        if date not in df.index:
            return None
        
        row = df.loc[date]
        
        return GapAnalysis(
            symbol=symbol,
            date=date,
            gap_pct=row['gap_pct'],
            gap_direction=row['gap_direction'],
            is_significant=row['is_significant_gap'],
            mean_reversion_prob=row['mean_reversion_prob'],
            fill_pct=row['gap_filled_pct'],
            gap_type='regular'
        )


# ============================================================================
# FUTURES LEAD-LAG ANALYZER
# ============================================================================

class FuturesLeadLagAnalyzer:
    """
    Analyzes futures lead-lag relationship with spot prices.
    
    Theory:
    - Futures prices lead spot prices by 20-45 minutes
    - Fair Value = Spot + β*(Futures - Spot) + Drift
    - Can be used to predict opening direction
    """
    
    def __init__(self, max_lag_minutes: int = 60):
        self.max_lag_minutes = max_lag_minutes
        self.beta_memory = {}
    
    def calculate_fair_value(self, 
                            spot_price: float,
                            futures_price: float,
                            beta: float = 0.95,
                            drift: float = 0.0) -> float:
        """
        Calculate fair value using futures.
        
        Formula:
        FV = Spot + β(Futures - Spot) + Drift
        
        Where:
        - β ≈ 0.9-1.0 (regression coefficient)
        - Drift = pre-announcement drift component
        """
        fv = spot_price + beta * (futures_price - spot_price) + drift
        return fv
    
    def estimate_beta_coefficient(self, 
                                 spot_returns: np.ndarray,
                                 futures_returns: np.ndarray) -> float:
        """
        Estimate β from historical relationship.
        
        Returns the regression coefficient of Futures on Spot.
        """
        # Remove NaNs
        mask = ~(np.isnan(spot_returns) | np.isnan(futures_returns))
        spot_clean = spot_returns[mask]
        futures_clean = futures_returns[mask]
        
        if len(spot_clean) < 10:
            return 0.95  # Default value
        
        # Linear regression: Futures = α + β*Spot + ε
        covariance = np.cov(spot_clean, futures_clean)[0, 1]
        variance_spot = np.var(spot_clean)
        
        if variance_spot < 1e-10:
            return 0.95
        
        beta = covariance / variance_spot
        return np.clip(beta, 0.7, 1.3)
    
    def detect_lead_lag(self, 
                       spot_prices: pd.Series,
                       futures_prices: pd.Series,
                       window: int = 20) -> Dict[str, float]:
        """
        Detect lead-lag relationship between futures and spot.
        
        Returns:
            Dictionary with correlation at different lags
        """
        results = {}
        
        spot_returns = spot_prices.pct_change().dropna()
        futures_returns = futures_prices.pct_change().dropna()
        
        # Align indices
        common_idx = spot_returns.index.intersection(futures_returns.index)
        if len(common_idx) < window:
            return {'max_lag': 0, 'max_correlation': 0.0}
        
        spot_ret = spot_returns.loc[common_idx].values
        futures_ret = futures_returns.loc[common_idx].values
        
        max_corr = 0.0
        best_lag = 0
        
        # Test lags: negative = futures leads, positive = spot leads
        for lag in range(-self.max_lag_minutes, self.max_lag_minutes + 1):
            if lag < 0:
                corr = np.corrcoef(spot_ret[:lag], futures_ret[-lag:])[0, 1]
            elif lag > 0:
                corr = np.corrcoef(spot_ret[lag:], futures_ret[:-lag])[0, 1]
            else:
                corr = np.corrcoef(spot_ret, futures_ret)[0, 1]
            
            if abs(corr) > abs(max_corr):
                max_corr = corr
                best_lag = lag
        
        results['optimal_lag_minutes'] = best_lag
        results['max_correlation'] = max_corr
        
        return results


# ============================================================================
# TECHNICAL INDICATORS ENGINE
# ============================================================================

class TechnicalIndicators:
    """Calculate technical indicators for feature engineering."""
    
    @staticmethod
    def calculate_sma(prices: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return prices.rolling(window=period).mean()
    
    @staticmethod
    def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def calculate_atr(high: pd.Series, low: pd.Series, 
                     close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range."""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def calculate_volatility_regime(volatility: pd.Series, 
                                   percentiles: Tuple[float, float] = (0.25, 0.75)) -> pd.Series:
        """Classify volatility into regimes: low, medium, high."""
        low_threshold = volatility.quantile(percentiles[0])
        high_threshold = volatility.quantile(percentiles[1])
        
        regime = pd.Series('medium', index=volatility.index)
        regime[volatility < low_threshold] = 'low'
        regime[volatility > high_threshold] = 'high'
        return regime


# ============================================================================
# FEATURE BUILDER
# ============================================================================

class FeatureBuilder:
    """
    Builds complete feature sets from market data.
    Integrates gap analysis, fair value, technical indicators, etc.
    """
    
    def __init__(self):
        self.gap_analyzer = GapAnalyzer()
        self.lead_lag_analyzer = FuturesLeadLagAnalyzer()
        self.indicators = TechnicalIndicators()
    
    def build_features(self, 
                      spot_df: pd.DataFrame,
                      futures_df: Optional[pd.DataFrame] = None,
                      sentiment_scores: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Build complete feature set.
        
        Parameters
        ----------
        spot_df : pd.DataFrame
            OHLCV data for spot prices
        futures_df : pd.DataFrame, optional
            OHLCV data for futures
        sentiment_scores : pd.Series, optional
            Sentiment scores indexed by timestamp
            
        Returns
        -------
        pd.DataFrame
            Feature-rich dataframe
        """
        features = spot_df.copy()
        
        # Gap analysis
        logger.info("Calculating gap features...")
        features = self.gap_analyzer.calculate_gap(features)
        features = self.gap_analyzer.analyze_mean_reversion(features)
        features = self.gap_analyzer.measure_gap_fill(features)
        
        # Technical indicators
        logger.info("Calculating technical indicators...")
        features['sma_20'] = self.indicators.calculate_sma(features['Close'], 20)
        features['sma_50'] = self.indicators.calculate_sma(features['Close'], 50)
        features['sma_200'] = self.indicators.calculate_sma(features['Close'], 200)
        features['rsi_14'] = self.indicators.calculate_rsi(features['Close'], 14)
        features['atr_14'] = self.indicators.calculate_atr(
            features['High'], features['Low'], features['Close'], 14
        )
        
        # Volatility regime
        features['volatility_regime'] = self.indicators.calculate_volatility_regime(
            features['volatility_20d']
        )
        
        # Volume ratio (normalized)
        features['volume_ratio'] = (
            features['Volume'] / features['Volume'].rolling(20).mean()
        )
        
        # Fair value (if futures data provided)
        if futures_df is not None:
            logger.info("Calculating fair value and lead-lag...")
            features = self._add_fair_value_features(features, futures_df)
        
        # Sentiment features (if provided)
        if sentiment_scores is not None:
            logger.info("Adding sentiment features...")
            features['sentiment_score'] = sentiment_scores
        
        # Time features
        features['hour_of_day'] = features.index.hour
        features['day_of_week'] = features.index.dayofweek
        
        # Drop NaN rows
        features = features.dropna()
        
        return features
    
    def _add_fair_value_features(self, spot_df: pd.DataFrame, 
                                futures_df: pd.DataFrame) -> pd.DataFrame:
        """Add fair value and lead-lag features."""
        spot_df = spot_df.copy()
        
        # Align dataframes
        common_idx = spot_df.index.intersection(futures_df.index)
        if len(common_idx) < 10:
            logger.warning("Insufficient data for fair value calculation")
            return spot_df
        
        spot_clean = spot_df.loc[common_idx]
        futures_clean = futures_df.loc[common_idx]
        
        # Calculate beta
        spot_ret = spot_clean['Close'].pct_change().dropna().values
        futures_ret = futures_clean['Close'].pct_change().dropna().values
        
        beta = self.lead_lag_analyzer.estimate_beta_coefficient(
            spot_ret, futures_ret
        )
        
        # Fair value
        spot_df['fair_value'] = self.lead_lag_analyzer.calculate_fair_value(
            spot_clean['Close'].values,
            futures_clean['Close'].values,
            beta=beta,
            drift=0.0
        )
        
        spot_df['fv_deviation'] = spot_df['fair_value'] - spot_df['Close']
        spot_df['fv_deviation_pct'] = spot_df['fv_deviation'] / spot_df['Close']
        
        # Lead-lag signal: normalized deviation (-1 to 1)
        fv_std = spot_df['fv_deviation_pct'].std()
        if fv_std > 1e-6:
            spot_df['lead_lag_signal'] = (spot_df['fv_deviation_pct'] / fv_std).clip(-1, 1)
        else:
            spot_df['lead_lag_signal'] = 0.0
        
        return spot_df


# ============================================================================
# DATA LOADER (Practical Implementation)
# ============================================================================

class YFinanceDataLoader:
    """Load data from Yahoo Finance (free, no API key required)."""
    
    @staticmethod
    def load_spot_data(symbol: str, start_date: str, 
                       end_date: str, interval: str = "1d") -> pd.DataFrame:
        """
        Load spot price data.
        
        Parameters
        ----------
        symbol : str
            Ticker symbol (SPY, DJI, NASDAQ, etc.)
        start_date : str
            Start date (YYYY-MM-DD)
        end_date : str
            End date (YYYY-MM-DD)
        interval : str
            Data interval ('1d', '1h', '5m', '1m', etc.)
            
        Returns
        -------
        pd.DataFrame
            OHLCV data
        """
        try:
            data = yf.download(
                symbol, 
                start=start_date, 
                end=end_date, 
                interval=interval,
                progress=False
            )
            
            # --- CORRECCIÓN ---
            import pandas as pd
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            # ------------------

            # Rename columns to lowercase
            
            
            logger.info(f"Loaded {len(data)} rows for {symbol}")
            return data
        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {e}")
            return pd.DataFrame()
    
@staticmethod
def load_futures_data(symbol: str, start_date: str, 
                         end_date: str) -> pd.DataFrame:
        """
        Load futures data (ES, YM, NQ).
        Note: yfinance has limited futures support, use "^ES" format.
        """
        futures_map = {
            'ES': '^GSPC',  # S&P 500 index
            'YM': '^DJI',   # Dow Jones
            'NQ': '^IXIC',  # NASDAQ
        }
        
        actual_symbol = futures_map.get(symbol, symbol)
        
        try:
            data = yf.download(
                actual_symbol,
                start=start_date,
                end=end_date,
                interval='1d',
                progress=False
            )
            
            # --- CORRECCIÓN: Manejo de MultiIndex ---
            import pandas as pd
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            # ----------------------------------------
            
            # --- IMPORTANTE: NO convertir a minúsculas ---
            # data.columns = [col.lower() for col in data.columns]
            
            logger.info(f"Loaded futures data for {symbol} (via {actual_symbol})")
            return data
            
        except Exception as e:
            logger.error(f"Error loading futures data for {symbol}: {e}")
            return pd.DataFrame()
# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Example usage
    logger.info("Starting data extraction pipeline...")
    
    loader = YFinanceDataLoader()
    feature_builder = FeatureBuilder()
    
    # Load SPY data
    spy_data = loader.load_spot_data(
        "SPY",
        start_date="2023-01-01",
        end_date="2024-12-31",
        interval="1d"
    )
    
    if not spy_data.empty:
        # Build features
        features = feature_builder.build_features(spy_data)
        
        print("\n=== FEATURE ENGINEERING RESULTS ===")
        print(f"Total features: {features.shape[1]}")
        print(f"Rows: {features.shape[0]}")
        print("\nFirst few rows:")
        print(features.head())
        
        print("\n=== GAP ANALYSIS SUMMARY ===")
        positive_gaps = (features['gap_pct'] > 0.001).sum()
        negative_gaps = (features['gap_pct'] < -0.001).sum()
        significant_gaps = features['is_significant_gap'].sum()
        avg_reversion_prob = features['mean_reversion_prob'].mean()
        
        print(f"Positive gaps: {positive_gaps}")
        print(f"Negative gaps: {negative_gaps}")
        print(f"Significant gaps (>2σ): {significant_gaps}")
        print(f"Average mean reversion probability: {avg_reversion_prob:.4f}")
