"""
Main Orchestration Script for Intraday Direction Prediction System.

This script orchestrates the entire pipeline:
1. Data Loading
2. Feature Engineering
3. Model Training
4. Sentiment Analysis
5. Prediction Generation
6. Probability Calibration

Author: Senior Quantitative Trading Engineer
Python 3.10+
"""

import logging
import sys
from typing import Dict, Tuple, Optional
from datetime import datetime, timedelta
import argparse

import numpy as np
import pandas as pd

# Import modules
from config import (
    data_source_config, feature_engineering_config, model_config,
    sentiment_config, calibration_config, get_config_summary,
    MODELS_DIR, DATA_DIR, LOGS_DIR
)
from data_extraction import (
    FeatureBuilder, YFinanceDataLoader, GapAnalyzer, FuturesLeadLagAnalyzer
)
from hybrid_model import EnsemblePredictor, ModelEvaluator
from sentiment_analysis import SentimentPipeline, NewsSimulator
from calibration import ComprehensiveEvaluator, BrierScoreCalculator

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

def setup_logging(log_file: str = None):
    """Configure logging for the system."""
    if log_file is None:
        log_file = LOGS_DIR / "prediction_pipeline.log"
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return logging.getLogger(__name__)


logger = setup_logging()


# ============================================================================
# PREDICTION PIPELINE
# ============================================================================

class PredictionPipeline:
    """
    Complete prediction pipeline orchestration.
    """
    
    def __init__(self, symbols: list = None, 
                 start_date: str = None,
                 end_date: str = None):
        """
        Initialize pipeline.
        
        Parameters
        ----------
        symbols : list
            List of ticker symbols to predict (e.g., ['SPY', 'DJI', 'NASDAQ'])
        start_date : str
            Start date for historical data (YYYY-MM-DD)
        end_date : str
            End date for historical data (YYYY-MM-DD)
        """
        self.symbols = symbols or data_source_config.equities
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        # --- CÓDIGO CORREGIDO ---
        # Primero calculamos la fecha
        cutoff_date = datetime.now() - timedelta(days=data_source_config.lookback_days)
        
        # Luego la convertimos a texto
        self.start_date = start_date or cutoff_date.strftime("%Y-%m-%d")
        # ------------------------
        
        # Initialize components
        self.data_loader = YFinanceDataLoader()
        self.feature_builder = FeatureBuilder()
        self.sentiment_pipeline = SentimentPipeline()
        self.ensemble_model = EnsemblePredictor()
        self.evaluator = ComprehensiveEvaluator()
        self.brier_calculator = BrierScoreCalculator()
        
        # Data storage
        self.data: Dict[str, pd.DataFrame] = {}
        self.features: Dict[str, pd.DataFrame] = {}
        self.predictions: Dict[str, Dict] = {}
        
        logger.info(f"Pipeline initialized for symbols: {self.symbols}")
        logger.info(f"Date range: {self.start_date} to {self.end_date}")
    
    def load_data(self) -> None:
        """Load historical data for all symbols."""
        logger.info("=== STEP 1: Loading Historical Data ===")
        
        for symbol in self.symbols:
            try:
                logger.info(f"Loading data for {symbol}...")
                
                # Load spot data
                spot_data = self.data_loader.load_spot_data(
                    symbol,
                    start_date=self.start_date,
                    end_date=self.end_date,
                    interval=data_source_config.intraday_interval
                )
                
                if spot_data.empty:
                    logger.warning(f"No data loaded for {symbol}")
                    continue
                
                self.data[symbol] = spot_data
                logger.info(f"Loaded {len(spot_data)} rows for {symbol}")
                
            except Exception as e:
                logger.error(f"Error loading data for {symbol}: {e}")
                continue
    
    def engineer_features(self) -> None:
        """Build feature sets for all symbols."""
        logger.info("\n=== STEP 2: Feature Engineering ===")
        
        for symbol in self.symbols:
            if symbol not in self.data:
                logger.warning(f"No data for {symbol}, skipping feature engineering")
                continue
            
            try:
                logger.info(f"Engineering features for {symbol}...")
                
                spot_df = self.data[symbol]
                
                # Load futures data (if available)
                futures_symbol = self._get_futures_symbol(symbol)
                futures_df = None
                if futures_symbol:
                    try:
                        futures_df = self.data_loader.load_futures_data(
                            futures_symbol,
                            start_date=self.start_date,
                            end_date=self.end_date
                        )
                    except:
                        logger.warning(f"Could not load futures data for {futures_symbol}")
                
                # Build features
                features = self.feature_builder.build_features(
                    spot_df=spot_df,
                    futures_df=futures_df,
                    sentiment_scores=None
                )
                
                self.features[symbol] = features
                logger.info(f"Generated {features.shape[1]} features for {symbol}")
                
            except Exception as e:
                logger.error(f"Error engineering features for {symbol}: {e}")
                continue
    
    def add_sentiment_features(self) -> None:
        """Add sentiment features for all symbols."""
        logger.info("\n=== STEP 3: Sentiment Analysis ===")
        
        for symbol in self.symbols:
            if symbol not in self.features:
                logger.warning(f"No features for {symbol}, skipping sentiment")
                continue
            
            try:
                logger.info(f"Generating sentiment signals for {symbol}...")
                
                # Simulate news headlines (in production, use real API)
                headlines = NewsSimulator.generate_daily_news(
                    symbol,
                    date=datetime.now(),
                    sentiment_bias="neutral"
                )
                
                # Process headlines
                results = self.sentiment_pipeline.process_news(
                    headlines, 
                    source=f"{symbol}_news"
                )
                
                # Get sentiment score
                sentiment_score = self.sentiment_pipeline.get_sentiment_feature()
                
                # Add to features
                self.features[symbol]['sentiment_score'] = sentiment_score
                logger.info(f"Sentiment score for {symbol}: {sentiment_score:.3f}")
                
            except Exception as e:
                logger.error(f"Error in sentiment analysis for {symbol}: {e}")
                # Add neutral sentiment as fallback
                self.features[symbol]['sentiment_score'] = 0.0
    
    def train_models(self) -> None:
        """Train ensemble model."""
        logger.info("\n=== STEP 4: Model Training ===")
        
        # Aggregate all features
        all_features = pd.concat(self.features.values(), ignore_index=False)
        
        if all_features.empty:
            logger.error("No features available for training")
            return
        
        # Select feature columns
        feature_cols = [
            'gap_normalized', 'sma_20', 'sma_50', 'rsi_14', 'atr_14',
            'volume_ratio', 'sentiment_score'
        ]
        
        # Remove missing columns
        feature_cols = [col for col in feature_cols if col in all_features.columns]
        
        X = all_features[feature_cols].values
        
        # Create target (1 if close > open, 0 otherwise)
        y = (all_features['Close'].pct_change() > 0).astype(int).values
        
        logger.info(f"Training on {len(X)} samples with {X.shape[1]} features")
        logger.info(f"Class distribution: {np.mean(y):.2%} positive")
        
        try:
            self.ensemble_model.fit(
                X, y,
                sentiment_features=None,
                macro_features=None,
                epochs=model_config.epochs
            )
            logger.info("Model training completed successfully")
        except Exception as e:
            logger.error(f"Error training model: {e}")
    
    def generate_predictions(self) -> None:
        """Generate predictions for all symbols."""
        logger.info("\n=== STEP 5: Generating Predictions ===")
        
        for symbol in self.symbols:
            if symbol not in self.features:
                logger.warning(f"No features for {symbol}, skipping predictions")
                continue
            
            try:
                logger.info(f"Generating predictions for {symbol}...")
                
                features = self.features[symbol]
                
                # Select feature columns
                feature_cols = [
                    'gap_normalized', 'sma_20', 'sma_50', 'rsi_14', 'atr_14',
                    'volume_ratio', 'sentiment_score'
                ]
                feature_cols = [col for col in feature_cols if col in features.columns]
                
                X = features[feature_cols].values
                
                # Make predictions
                predictions = self.ensemble_model.predict(X)
                probabilities = self.ensemble_model.predict_proba(X)
                
                # Get model contributions
                contributions = self.ensemble_model.get_model_contributions(X)
                
                self.predictions[symbol] = {
                    'predictions': predictions,
                    'probabilities': probabilities,
                    'contributions': contributions,
                    'timestamp': datetime.now(),
                }
                
                logger.info(f"Predictions for {symbol}: {predictions[-5:].tolist()}")
                logger.info(f"Recent probabilities: {probabilities[-5:].flatten().tolist()}")
                
            except Exception as e:
                logger.error(f"Error generating predictions for {symbol}: {e}")
    
    def calibrate_predictions(self) -> None:
        """Calibrate predicted probabilities."""
        logger.info("\n=== STEP 6: Probability Calibration ===")
        
        for symbol in self.symbols:
            if symbol not in self.predictions:
                logger.warning(f"No predictions for {symbol}, skipping calibration")
                continue
            
            try:
                logger.info(f"Calibrating predictions for {symbol}...")
                
                features = self.features[symbol]
                preds_dict = self.predictions[symbol]
                
                # Create target for calibration
                y_true = (features['Close'].pct_change() > 0).astype(int).values
                y_proba = preds_dict['probabilities'].flatten()
                
                # Ensure same length
                min_len = min(len(y_true), len(y_proba))
                y_true = y_true[-min_len:]
                y_proba = y_proba[-min_len:]
                
                if len(y_true) < 10:
                    logger.warning(f"Insufficient data for calibration in {symbol}")
                    continue
                
                # Evaluate and calibrate
                metrics, cal_result = self.evaluator.evaluate(
                    y_true, y_proba,
                    calibrate=True,
                    method='isotonic'
                )
                
                # Store calibration results
                preds_dict['calibration_metrics'] = metrics
                preds_dict['calibrated_probabilities'] = cal_result.calibrated_probabilities
                
                logger.info(f"Calibration metrics for {symbol}:")
                logger.info(f"  Brier Score: {metrics.brier_score:.4f}")
                logger.info(f"  ECE: {metrics.expected_calibration_error:.4f}")
                logger.info(f"  AUC-ROC: {metrics.auc_roc:.4f}")
                
            except Exception as e:
                logger.error(f"Error calibrating predictions for {symbol}: {e}")
    
    def generate_report(self, output_file: str = None) -> str:
        """Generate comprehensive prediction report."""
        logger.info("\n=== STEP 7: Generating Report ===")
        
        if output_file is None:
            output_file = LOGS_DIR / f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        report = []
        report.append("=" * 80)
        report.append("INTRADAY DIRECTION PREDICTION SYSTEM - REPORT")
        report.append("=" * 80)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Period: {self.start_date} to {self.end_date}")
        report.append(f"Symbols: {', '.join(self.symbols)}")
        
        for symbol in self.symbols:
            if symbol not in self.predictions:
                continue
            
            report.append(f"\n{'-' * 80}")
            report.append(f"SYMBOL: {symbol}")
            report.append(f"{'-' * 80}")
            
            preds_dict = self.predictions[symbol]
            
            # Basic statistics
            predictions = preds_dict['predictions']
            probabilities = preds_dict['probabilities'].flatten()
            
            report.append(f"\nPrediction Statistics:")
            report.append(f"  Total predictions: {len(predictions)}")
            report.append(f"  UP predictions: {predictions.sum()} ({predictions.mean():.2%})")
            report.append(f"  DOWN predictions: {(1-predictions).sum()} ({(1-predictions).mean():.2%})")
            report.append(f"  Mean probability: {probabilities.mean():.4f}")
            report.append(f"  Prob std dev: {probabilities.std():.4f}")
            report.append(f"  Prob min/max: {probabilities.min():.4f} / {probabilities.max():.4f}")
            
            # Model contributions
            if 'contributions' in preds_dict:
                report.append(f"\nModel Contributions (mean):")
                for model_name, contrib in preds_dict['contributions'].items():
                    report.append(f"  {model_name}: {contrib.mean():.4f}")
            
            # Calibration metrics
            if 'calibration_metrics' in preds_dict:
                metrics = preds_dict['calibration_metrics']
                report.append(f"\nCalibration Metrics:")
                report.append(f"  Brier Score: {metrics.brier_score:.4f}")
                report.append(f"  Expected Cal. Error: {metrics.expected_calibration_error:.4f}")
                report.append(f"  Max Cal. Error: {metrics.max_calibration_error:.4f}")
                report.append(f"  AUC-ROC: {metrics.auc_roc:.4f}")
                report.append(f"  Log Loss: {metrics.log_loss:.4f}")
                report.append(f"  Accuracy: {metrics.accuracy:.4f}")
                report.append(f"  Precision: {metrics.precision:.4f}")
                report.append(f"  Recall: {metrics.recall:.4f}")
                report.append(f"  F1-Score: {metrics.f1:.4f}")
            
            # Recent predictions
            report.append(f"\nLast 10 Predictions:")
            recent_preds = predictions[-10:]
            recent_probs = probabilities[-10:]
            for i, (pred, prob) in enumerate(zip(recent_preds, recent_probs)):
                direction = "UP" if pred == 1 else "DOWN"
                report.append(f"  {i+1}: {direction} (prob: {prob:.4f})")
        
        # Overall system info
        report.append(f"\n{'-' * 80}")
        report.append("SYSTEM CONFIGURATION")
        report.append(f"{'-' * 80}")
        report.append(f"\nARIMA weights: {model_config.ensemble_weights['arima']:.2%}")
        report.append(f"EGARCH weight: {model_config.ensemble_weights['egarch']:.2%}")
        report.append(f"LSTM weight: {model_config.ensemble_weights['lstm_gru']:.2%}")
        report.append(f"Sentiment weight: {model_config.ensemble_weights['sentiment']:.2%}")
        report.append(f"Macro weight: {model_config.ensemble_weights['macro']:.2%}")
        report.append(f"\nLSTM sequence length: {model_config.sequence_length}")
        report.append(f"Gap volatility multiplier: {feature_engineering_config.gap_volatility_multiplier}")
        report.append(f"Gap mean reversion threshold: {feature_engineering_config.gap_mean_reversion_threshold}")
        
        report.append(f"\n{'=' * 80}\n")
        
        # Write to file
        report_text = "\n".join(report)
        with open(output_file, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Report saved to: {output_file}")
        return report_text
    
    def run_full_pipeline(self) -> None:
        """Execute complete prediction pipeline."""
        logger.info(get_config_summary())
        
        self.load_data()
        self.engineer_features()
        self.add_sentiment_features()
        self.train_models()
        self.generate_predictions()
        self.calibrate_predictions()
        
        report = self.generate_report()
        print(report)
    
    @staticmethod
    def _get_futures_symbol(symbol: str) -> Optional[str]:
        """Map spot symbol to futures symbol."""
        mapping = {
            'SPY': 'ES',
            'DJI': 'YM',
            'NASDAQ': 'NQ',
        }
        return mapping.get(symbol)


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Intraday Direction Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --symbols SPY
  python main.py --symbols SPY DJI NASDAQ --start 2024-01-01
  python main.py --symbols SPY --end 2024-12-31
        """
    )
    
    parser.add_argument(
        '--symbols',
        nargs='+',
        default=['SPY'],
        help='Symbols to predict (default: SPY)'
    )
    
    parser.add_argument(
        '--start',
        type=str,
        help='Start date (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end',
        type=str,
        help='End date (YYYY-MM-DD)'
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = PredictionPipeline(
        symbols=args.symbols,
        start_date=args.start,
        end_date=args.end
    )
    
    pipeline.run_full_pipeline()


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
