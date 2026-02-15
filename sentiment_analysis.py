"""
Sentiment Analysis Module using FinBERT.
Processes financial news and social media to generate sentiment signals.

Model: ProsusAI/finbert-base-ESG-findings
- Trained specifically on financial text
- Outputs: positive, negative, neutral probabilities
- Can be fine-tuned on domain-specific data

Author: Senior Quantitative Trading Engineer
Python 3.10+
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

# Try importing transformers; provide fallback if not available
try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        pipeline, Pipeline
    )
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("Transformers library not installed. Install with: pip install transformers torch")


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class SentimentResult:
    """Result of sentiment analysis."""
    text: str
    positive_score: float
    negative_score: float
    neutral_score: float
    overall_sentiment: str  # "positive", "negative", "neutral"
    confidence: float
    source: str  # "news", "twitter", etc.
    timestamp: datetime


@dataclass
class AggregatedSentiment:
    """Aggregated sentiment signal over a time window."""
    timestamp: datetime
    sentiment_score: float  # -1 to 1
    positive_count: int
    negative_count: int
    neutral_count: int
    average_confidence: float
    num_articles: int
    source_breakdown: Dict[str, float]


# ============================================================================
# BASE SENTIMENT ANALYZER
# ============================================================================

class BaseSentimentAnalyzer(ABC):
    """Abstract base class for sentiment analyzers."""
    
    @abstractmethod
    def analyze(self, text: str) -> SentimentResult:
        """Analyze sentiment of text."""
        pass
    
    @abstractmethod
    def analyze_batch(self, texts: List[str]) -> List[SentimentResult]:
        """Analyze sentiment of multiple texts."""
        pass


# ============================================================================
# FINBERT SENTIMENT ANALYZER
# ============================================================================

class FinBERTAnalyzer(BaseSentimentAnalyzer):
    """
    Financial BERT-based sentiment analyzer.
    
    Uses ProsusAI/finbert-base-ESG-findings model trained on financial text.
    Outputs probabilities for positive, negative, neutral sentiment.
    """
    
    def __init__(self, model_name: str = "ProsusAI/finbert-base-ESG-findings",
                 device: str = "cpu"):
        """
        Initialize FinBERT analyzer.
        
        Parameters
        ----------
        model_name : str
            HuggingFace model identifier
        device : str
            "cpu" or "cuda" for GPU acceleration
        """
        self.model_name = model_name
        self.device = device
        self.pipeline = None
        self.tokenizer = None
        self.model = None
        
        if not HAS_TRANSFORMERS:
            logger.error("Transformers not available. Install with: pip install transformers torch")
            return
        
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Load FinBERT model and tokenizer."""
        try:
            logger.info(f"Loading FinBERT model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            
            # Move to device
            if self.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.to("cuda")
            elif self.device == "cuda":
                logger.warning("CUDA not available, falling back to CPU")
                self.device = "cpu"
            
            # Create pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("FinBERT model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading FinBERT model: {e}")
            self.pipeline = None
    
    def analyze(self, text: str, source: str = "unknown") -> SentimentResult:
        """
        Analyze sentiment of a single text.
        
        Parameters
        ----------
        text : str
            Text to analyze (news headline, tweet, etc.)
        source : str
            Source of the text (e.g., "reuters", "twitter")
            
        Returns
        -------
        SentimentResult
            Sentiment analysis result
        """
        if self.pipeline is None:
            # Return neutral if model not loaded
            return SentimentResult(
                text=text,
                positive_score=0.33,
                negative_score=0.33,
                neutral_score=0.34,
                overall_sentiment="neutral",
                confidence=0.0,
                source=source,
                timestamp=datetime.now()
            )
        
        try:
            # Truncate text to max length
            max_length = 512
            text_truncated = text[:max_length]
            
            # Run pipeline
            result = self.pipeline(text_truncated)[0]
            
            # Parse output
            label = result['label'].lower()
            score = result['score']
            
            # Map to sentiment scores
            # FinBERT output is single label with confidence
            if label == 'positive':
                positive_score = score
                negative_score = (1 - score) * 0.3
                neutral_score = (1 - score) * 0.7
            elif label == 'negative':
                negative_score = score
                positive_score = (1 - score) * 0.3
                neutral_score = (1 - score) * 0.7
            else:  # neutral
                neutral_score = score
                positive_score = (1 - score) * 0.5
                negative_score = (1 - score) * 0.5
            
            # Normalize
            total = positive_score + negative_score + neutral_score
            positive_score /= total
            negative_score /= total
            neutral_score /= total
            
            return SentimentResult(
                text=text,
                positive_score=float(positive_score),
                negative_score=float(negative_score),
                neutral_score=float(neutral_score),
                overall_sentiment=label,
                confidence=float(score),
                source=source,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            return SentimentResult(
                text=text,
                positive_score=0.33,
                negative_score=0.33,
                neutral_score=0.34,
                overall_sentiment="neutral",
                confidence=0.0,
                source=source,
                timestamp=datetime.now()
            )
    
    def analyze_batch(self, texts: List[str], 
                     sources: Optional[List[str]] = None) -> List[SentimentResult]:
        """
        Analyze sentiment of multiple texts.
        
        Parameters
        ----------
        texts : List[str]
            List of texts to analyze
        sources : List[str], optional
            Sources for each text
            
        Returns
        -------
        List[SentimentResult]
            Sentiment analysis results
        """
        if sources is None:
            sources = ["unknown"] * len(texts)
        
        results = []
        
        # Process in batches for efficiency
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_sources = sources[i:i + batch_size]
            
            for text, source in zip(batch_texts, batch_sources):
                result = self.analyze(text, source)
                results.append(result)
        
        return results


# ============================================================================
# SENTIMENT DATA AGGREGATOR
# ============================================================================

class SentimentAggregator:
    """
    Aggregates sentiment results over time windows.
    Creates time-series signals for model input.
    """
    
    def __init__(self, lookback_minutes: int = 60):
        """
        Initialize aggregator.
        
        Parameters
        ----------
        lookback_minutes : int
            Window for aggregation (in minutes)
        """
        self.lookback_minutes = lookback_minutes
        self.sentiment_history = []
    
    def add_sentiment(self, result: SentimentResult) -> None:
        """Add sentiment result to history."""
        self.sentiment_history.append(result)
    
    def aggregate(self, cutoff_time: Optional[datetime] = None) -> AggregatedSentiment:
        """
        Aggregate sentiment results within lookback window.
        
        Parameters
        ----------
        cutoff_time : datetime, optional
            Reference time; defaults to now
            
        Returns
        -------
        AggregatedSentiment
            Aggregated sentiment signal
        """
        if cutoff_time is None:
            cutoff_time = datetime.now()
        
        lookback_start = cutoff_time - timedelta(minutes=self.lookback_minutes)
        
        # Filter by time window
        recent_sentiments = [
            s for s in self.sentiment_history
            if lookback_start <= s.timestamp <= cutoff_time
        ]
        
        if not recent_sentiments:
            return AggregatedSentiment(
                timestamp=cutoff_time,
                sentiment_score=0.0,
                positive_count=0,
                negative_count=0,
                neutral_count=0,
                average_confidence=0.0,
                num_articles=0,
                source_breakdown={}
            )
        
        # Count sentiments
        positive_count = sum(1 for s in recent_sentiments if s.overall_sentiment == "positive")
        negative_count = sum(1 for s in recent_sentiments if s.overall_sentiment == "negative")
        neutral_count = sum(1 for s in recent_sentiments if s.overall_sentiment == "neutral")
        
        # Calculate composite score (-1 to 1)
        total = len(recent_sentiments)
        sentiment_score = (positive_count - negative_count) / total if total > 0 else 0.0
        
        # Average confidence
        avg_confidence = np.mean([s.confidence for s in recent_sentiments])
        
        # Source breakdown
        source_breakdown = {}
        for source in set(s.source for s in recent_sentiments):
            source_sentiments = [s for s in recent_sentiments if s.source == source]
            source_positive = sum(1 for s in source_sentiments if s.overall_sentiment == "positive")
            source_score = source_positive / len(source_sentiments) if source_sentiments else 0
            source_breakdown[source] = source_score
        
        return AggregatedSentiment(
            timestamp=cutoff_time,
            sentiment_score=float(sentiment_score),
            positive_count=positive_count,
            negative_count=negative_count,
            neutral_count=neutral_count,
            average_confidence=float(avg_confidence),
            num_articles=total,
            source_breakdown=source_breakdown
        )
    
    def get_time_series(self, interval_minutes: int = 5) -> pd.DataFrame:
        """
        Generate time series of sentiment scores.
        
        Parameters
        ----------
        interval_minutes : int
            Interval for aggregation
            
        Returns
        -------
        pd.DataFrame
            Time series of sentiment metrics
        """
        if not self.sentiment_history:
            return pd.DataFrame()
        
        # Get time range
        min_time = min(s.timestamp for s in self.sentiment_history)
        max_time = max(s.timestamp for s in self.sentiment_history)
        
        # Create time index
        time_index = pd.date_range(min_time, max_time, freq=f"{interval_minutes}min")
        
        # Aggregate for each time point
        results = []
        for t in time_index:
            # Aggregate with moving window
            window_start = t - timedelta(minutes=self.lookback_minutes)
            window_sentiments = [
                s for s in self.sentiment_history
                if window_start <= s.timestamp <= t
            ]
            
            if window_sentiments:
                pos_count = sum(1 for s in window_sentiments if s.overall_sentiment == "positive")
                neg_count = sum(1 for s in window_sentiments if s.overall_sentiment == "negative")
                total = len(window_sentiments)
                
                sentiment_score = (pos_count - neg_count) / total
                
                results.append({
                    'timestamp': t,
                    'sentiment_score': sentiment_score,
                    'positive_count': pos_count,
                    'negative_count': neg_count,
                    'num_articles': total,
                })
        
        return pd.DataFrame(results)


# ============================================================================
# NEWS DATA SIMULATOR (for testing without real API access)
# ============================================================================

class NewsSimulator:
    """
    Simulates financial news for testing sentiment analysis.
    In production, integrate with NewsAPI, Bloomberg API, etc.
    """
    
    BULLISH_HEADLINES = [
        "Stock market reaches all-time high on strong earnings",
        "Fed signals potential rate cut in upcoming decision",
        "Tech sector rallies on positive earnings surprises",
        "Economic data beats expectations, boosting investor confidence",
        "Corporate merger creates industry powerhouse",
        "Company announces record quarterly revenue",
        "Market sentiment improves amid economic recovery",
        "New policy initiatives support business growth",
    ]
    
    BEARISH_HEADLINES = [
        "Market correction deepens amid inflation concerns",
        "Fed hikes rates again, signaling continued tightening",
        "Corporate earnings disappoint, dragging indices lower",
        "Geopolitical tensions fuel risk-off sentiment",
        "Economic slowdown concerns mount heading into next quarter",
        "Tech sector faces headwinds from rising interest rates",
        "Supply chain disruptions threaten profit margins",
        "Unemployment rises unexpectedly, weighing on sentiment",
    ]
    
    @staticmethod
    def generate_daily_news(symbol: str, date: datetime, 
                           sentiment_bias: str = "neutral") -> List[str]:
        """
        Generate simulated news headlines.
        
        Parameters
        ----------
        symbol : str
            Ticker symbol
        date : datetime
            Date of news
        sentiment_bias : str
            "bullish", "bearish", or "neutral"
            
        Returns
        -------
        List[str]
            News headlines
        """
        np.random.seed(hash(f"{symbol}{date}") % 2**32)
        
        headlines = []
        
        if sentiment_bias == "bullish":
            headlines.extend(np.random.choice(
                NewsSimulator.BULLISH_HEADLINES, size=3, replace=False
            ))
            headlines.extend(np.random.choice(
                NewsSimulator.BEARISH_HEADLINES, size=1, replace=False
            ))
        elif sentiment_bias == "bearish":
            headlines.extend(np.random.choice(
                NewsSimulator.BEARISH_HEADLINES, size=3, replace=False
            ))
            headlines.extend(np.random.choice(
                NewsSimulator.BULLISH_HEADLINES, size=1, replace=False
            ))
        else:  # neutral
            headlines.extend(np.random.choice(
                NewsSimulator.BULLISH_HEADLINES, size=2, replace=False
            ))
            headlines.extend(np.random.choice(
                NewsSimulator.BEARISH_HEADLINES, size=2, replace=False
            ))
        
        return headlines


# ============================================================================
# SENTIMENT PIPELINE
# ============================================================================

class SentimentPipeline:
    """
    Complete sentiment analysis pipeline from news to model features.
    """
    
    def __init__(self, model_name: str = "ProsusAI/finbert-base-ESG-findings"):
        """Initialize sentiment pipeline."""
        self.analyzer = FinBERTAnalyzer(model_name=model_name)
        self.aggregator = SentimentAggregator(lookback_minutes=60)
    
    def process_news(self, headlines: List[str], 
                    source: str = "news") -> List[SentimentResult]:
        """
        Process news headlines through sentiment analysis.
        
        Parameters
        ----------
        headlines : List[str]
            News headlines to analyze
        source : str
            Source identifier
            
        Returns
        -------
        List[SentimentResult]
            Sentiment results for each headline
        """
        results = self.analyzer.analyze_batch(
            headlines,
            sources=[source] * len(headlines)
        )
        
        # Add to aggregator
        for result in results:
            self.aggregator.add_sentiment(result)
        
        return results
    
    def get_sentiment_feature(self, timestamp: Optional[datetime] = None) -> float:
        """
        Get current sentiment feature for model input.
        
        Returns value in [-1, 1] where:
        - -1: Very bearish
        - 0: Neutral
        - 1: Very bullish
        """
        agg = self.aggregator.aggregate(cutoff_time=timestamp)
        return agg.sentiment_score
    
    def get_sentiment_dataframe(self, interval_minutes: int = 5) -> pd.DataFrame:
        """Get time series of sentiment features."""
        return self.aggregator.get_time_series(interval_minutes=interval_minutes)


# ============================================================================
# MAIN EXECUTION / TESTING
# ============================================================================

if __name__ == "__main__":
    logger.info("Testing sentiment analysis pipeline...")
    
    # Initialize pipeline
    pipeline = SentimentPipeline()
    
    # Generate test headlines
    test_headlines = [
        "SPY reaches new all-time high amid strong economic growth",
        "Tech sector faces significant headwinds from rising rates",
        "Fed maintains neutral stance on monetary policy",
    ]
    
    logger.info(f"Analyzing {len(test_headlines)} headlines...")
    
    # Process headlines
    results = pipeline.process_news(test_headlines, source="test")
    
    # Display results
    print("\n=== SENTIMENT ANALYSIS RESULTS ===")
    for i, result in enumerate(results):
        print(f"\nHeadline {i+1}: {result.text[:60]}...")
        print(f"  Positive: {result.positive_score:.3f}")
        print(f"  Negative: {result.negative_score:.3f}")
        print(f"  Neutral: {result.neutral_score:.3f}")
        print(f"  Overall: {result.overall_sentiment}")
        print(f"  Confidence: {result.confidence:.3f}")
    
    # Get aggregated sentiment
    print("\n=== AGGREGATED SENTIMENT ===")
    agg = pipeline.aggregator.aggregate()
    print(f"Sentiment Score: {agg.sentiment_score:.3f}")
    print(f"Positive: {agg.positive_count}, Negative: {agg.negative_count}, Neutral: {agg.neutral_count}")
    print(f"Total Articles: {agg.num_articles}")
    
    # Get time series
    print("\n=== SENTIMENT TIME SERIES ===")
    ts = pipeline.get_sentiment_dataframe()
    if not ts.empty:
        print(ts.head())
    else:
        logger.info("No time series data available")
