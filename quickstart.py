"""
QUICKSTART GUIDE - Intraday Direction Prediction System

Step-by-step instructions to get the system running in under 30 minutes.
"""

# ============================================================================
# QUICKSTART.py - Run this file to test the entire system
# ============================================================================

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# QUICKSTART TUTORIAL
# ============================================================================

def quickstart_1_data_loading():
    """Step 1: Load historical data"""
    print("\n" + "="*80)
    print("STEP 1: LOADING HISTORICAL DATA")
    print("="*80)
    
    from data_extraction import YFinanceDataLoader
    
    loader = YFinanceDataLoader()
    
    # Load SPY data for the last year
    spy_data = loader.load_spot_data(
        "SPY",
        start_date="2023-01-01",
        end_date="2024-12-31",
        interval="1d"
    )
    
    if spy_data.empty:
        print("ERROR: Could not load SPY data. Check internet connection.")
        return None
    
    print(f"✓ Loaded {len(spy_data)} days of SPY data")
    print(f"  Date range: {spy_data.index[0].date()} to {spy_data.index[-1].date()}")
    print(f"  Price range: ${spy_data['Close'].min():.2f} - ${spy_data['Close'].max():.2f}")
    
    return spy_data


def quickstart_2_feature_engineering(spy_data):
    """Step 2: Engineer features"""
    print("\n" + "="*80)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*80)
    
    from data_extraction import FeatureBuilder, GapAnalyzer
    
    feature_builder = FeatureBuilder()
    
    # Build features
    features = feature_builder.build_features(
        spot_df=spy_data,
        futures_df=None,
        sentiment_scores=None
    )
    
    print(f"✓ Generated {features.shape[1]} features from {features.shape[0]} days")
    
    # Gap analysis summary
    gap_analyzer = GapAnalyzer()
    spy_with_gaps = gap_analyzer.calculate_gap(spy_data)
    spy_with_gaps = gap_analyzer.analyze_mean_reversion(spy_with_gaps)
    
    positive_gaps = (spy_with_gaps['gap_pct'] > 0.001).sum()
    negative_gaps = (spy_with_gaps['gap_pct'] < -0.001).sum()
    significant_gaps = spy_with_gaps['is_significant_gap'].sum()
    avg_mean_reversion = spy_with_gaps['mean_reversion_prob'].mean()
    
    print(f"\nGap Analysis Summary:")
    print(f"  Positive gaps: {positive_gaps}")
    print(f"  Negative gaps: {negative_gaps}")
    print(f"  Significant gaps (>2σ): {significant_gaps}")
    print(f"  Avg mean reversion probability: {avg_mean_reversion:.2%}")
    
    return features


def quickstart_3_sentiment_analysis():
    """Step 3: Sentiment analysis"""
    print("\n" + "="*80)
    print("STEP 3: SENTIMENT ANALYSIS")
    print("="*80)
    
    from sentiment_analysis import SentimentPipeline, NewsSimulator
    
    # Initialize pipeline
    print("Initializing FinBERT sentiment analyzer...")
    pipeline = SentimentPipeline()
    
    # Simulate news headlines
    headlines = NewsSimulator.generate_daily_news(
        "SPY",
        date=datetime.now(),
        sentiment_bias="bullish"
    )
    
    print(f"\nSample headlines analyzed:")
    for i, headline in enumerate(headlines[:3], 1):
        print(f"  {i}. {headline[:60]}...")
    
    # Process headlines
    print("\nProcessing headlines through FinBERT...")
    try:
        results = pipeline.process_news(headlines, source="example")
        
        # Summary
        positive = sum(1 for r in results if r.overall_sentiment == "positive")
        negative = sum(1 for r in results if r.overall_sentiment == "negative")
        
        print(f"✓ Analysis complete")
        print(f"  Positive: {positive}, Negative: {negative}, Neutral: {len(results)-positive-negative}")
        
        sentiment_score = pipeline.get_sentiment_feature()
        print(f"  Composite sentiment score: {sentiment_score:.3f} (range: -1 to 1)")
        
    except Exception as e:
        print(f"⚠ Sentiment analysis unavailable (transformers not installed)")
        print(f"  To enable: pip install transformers torch")


def quickstart_4_train_model(features):
    """Step 4: Train prediction model"""
    print("\n" + "="*80)
    print("STEP 4: TRAINING ENSEMBLE MODEL")
    print("="*80)
    
    from hybrid_model import EnsemblePredictor, ModelEvaluator
    
    # Prepare data
    feature_cols = [
        'gap_normalized', 'sma_20', 'sma_50', 'rsi_14', 'atr_14', 'volume_ratio'
    ]
    feature_cols = [col for col in feature_cols if col in features.columns]
    
    X = features[feature_cols].values
    y = (features['Close'].pct_change() > 0).astype(int).values
    
    print(f"Training data shape: X={X.shape}, y={y.shape}")
    print(f"Class balance: {y.mean():.1%} up, {(1-y.mean()):.1%} down")
    
    # Train ensemble
    print("\nTraining ensemble (ARIMA + EGARCH + LSTM-GRU)...")
    ensemble = EnsemblePredictor()
    
    try:
        ensemble.fit(X, y, epochs=10)  # Reduced epochs for quick demo
        print("✓ Model training completed")
        
        # Make predictions
        predictions = ensemble.predict(X)
        probabilities = ensemble.predict_proba(X)
        
        # Quick metrics
        accuracy = (predictions == y).mean()
        print(f"  Accuracy: {accuracy:.2%}")
        print(f"  Predicted UP: {predictions.mean():.2%}")
        print(f"  Mean probability: {probabilities.mean():.3f}")
        
        return ensemble, X, y
        
    except Exception as e:
        print(f"⚠ Model training error: {e}")
        print(f"  Check TensorFlow installation: pip install tensorflow")
        return None, X, y


def quickstart_5_calibration(ensemble, X, y):
    """Step 5: Calibrate probabilities"""
    print("\n" + "="*80)
    print("STEP 5: PROBABILITY CALIBRATION")
    print("="*80)
    
    if ensemble is None:
        print("⚠ Skipping calibration (model not trained)")
        return
    
    from calibration import ComprehensiveEvaluator, BrierScoreCalculator
    
    # Get predictions
    probabilities = ensemble.predict_proba(X)
    predictions = ensemble.predict(X)
    
    # Evaluate
    print("Evaluating predictions...")
    evaluator = ComprehensiveEvaluator()
    metrics, cal_result = evaluator.evaluate(
        y, probabilities,
        calibrate=True,
        method='isotonic'
    )
    
    print("✓ Calibration completed")
    print(f"\nCalibration Metrics:")
    print(f"  Brier Score: {metrics.brier_score:.4f}")
    print(f"  ECE (Expected Cal. Error): {metrics.expected_calibration_error:.4f}")
    print(f"  AUC-ROC: {metrics.auc_roc:.4f}")
    print(f"  Accuracy: {metrics.accuracy:.2%}")
    print(f"  Precision: {metrics.precision:.2%}")
    print(f"  Recall: {metrics.recall:.2%}")
    print(f"  F1-Score: {metrics.f1:.2%}")
    
    # Brier decomposition
    decomp = BrierScoreCalculator.decompose(y, probabilities.flatten())
    print(f"\nBrier Score Decomposition:")
    print(f"  Calibration (overconfidence): {decomp['calibration']:.6f}")
    print(f"  Refinement (discrimination): {decomp['refinement']:.6f}")
    print(f"  Uncertainty (base entropy): {decomp['uncertainty']:.6f}")


def main():
    """Run complete quickstart tutorial"""
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + "  INTRADAY DIRECTION PREDICTION SYSTEM - QUICKSTART TUTORIAL".center(78) + "█")
    print("█" + " "*78 + "█")
    print("█"*80)
    
    print("\nThis tutorial will walk through the complete pipeline:")
    print("  1. Load historical data")
    print("  2. Engineer features")
    print("  3. Sentiment analysis")
    print("  4. Train ensemble model")
    print("  5. Calibrate probabilities")
    
    try:
        # Step 1
        spy_data = quickstart_1_data_loading()
        if spy_data is None:
            return
        
        # Step 2
        features = quickstart_2_feature_engineering(spy_data)
        
        # Step 3
        quickstart_3_sentiment_analysis()
        
        # Step 4
        ensemble, X, y = quickstart_4_train_model(features)
        
        # Step 5
        if ensemble is not None:
            quickstart_5_calibration(ensemble, X, y)
        
        # Final summary
        print("\n" + "="*80)
        print("QUICKSTART COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nNext steps:")
        print("  1. Run main.py for full pipeline:")
        print("     python main.py --symbols SPY DJI NASDAQ")
        print("\n  2. Configure real data sources in .env:")
        print("     cp .env.example .env")
        print("     # Edit .env with your API keys")
        print("\n  3. Integrate with prediction market APIs:")
        print("     - Kalshi: https://kalshi.com/api")
        print("     - Polymarket: https://polymarket.com/docs")
        print("\n  4. Read full documentation in README.md")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


# ============================================================================
# SETUP INSTRUCTIONS
# ============================================================================

"""
SETUP INSTRUCTIONS:

1. CLONE OR DOWNLOAD PROJECT
   git clone <repository-url>
   cd intraday_predictor

2. CREATE PYTHON VIRTUAL ENVIRONMENT
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   venv\Scripts\activate     # Windows

3. INSTALL DEPENDENCIES
   pip install -r requirements.txt
   
   For GPU support (optional):
   pip install torch --index-url https://download.pytorch.org/whl/cu118

4. COPY ENVIRONMENT FILE
   cp .env.example .env
   
   Edit .env with your API keys (optional for quickstart)

5. RUN QUICKSTART
   python quickstart.py

6. CONFIGURE DATA SOURCES (Optional for full pipeline)
   Edit .env with:
   - ALPHA_VANTAGE_KEY from https://www.alphavantage.co/
   - POLYGON_KEY from https://polygon.io/
   - NEWSAPI_KEY from https://newsapi.org/

7. RUN FULL PIPELINE
   python main.py --symbols SPY
   python main.py --symbols SPY DJI NASDAQ --start 2024-01-01

8. CHECK RESULTS
   cat logs/prediction_report_*.txt
   cat logs/prediction_pipeline.log

TROUBLESHOOTING:

Q: "No module named 'tensorflow'"
A: pip install tensorflow

Q: "No module named 'transformers'"
A: pip install transformers torch

Q: "Could not load SPY data"
A: Check internet connection or try different date range

Q: "CUDA out of memory"
A: Reduce batch_size in config.py or use CPU-only

Q: "Port 5900 already in use"
A: Kill existing process or change port in config

For more help, see README.md
"""
