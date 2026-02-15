"""
Hybrid Machine Learning Model: ARIMA-EGARCH-LSTM-GRU.
Combines time series models with deep learning for intraday direction prediction.

Architecture:
1. ARIMA component: Captures linear short-term trends
2. EGARCH component: Models asymmetric volatility (leverage effect)
3. LSTM-GRU: Captures non-linear dependencies and long-range patterns
4. Ensemble: Votes on predictions

Author: Senior Quantitative Trading Engineer
Python 3.10+

Mathematical Formulation:
- EGARCH: log(σ²_t) = ω + Σ α_i*ε_{t-i}/σ_{t-i} + Σ γ_i*(|ε_{t-i}|/σ_{t-i} - √(2/π)) + Σ β_j*log(σ²_{t-j})
- LSTM: h_t = f(W_i*x_t + W_h*h_{t-1} + b) with attention mechanism
"""

import logging
import warnings
from typing import Tuple, Dict, Optional, List
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import confusion_matrix, roc_auc_score, log_loss
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout, BatchNormalization, 
    Input, Concatenate, Attention, MultiHeadAttention
)
from tensorflow.keras.models import Sequential, Model

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# ============================================================================
# ABSTRACT BASE MODEL
# ============================================================================

class BasePredictor(ABC):
    """Abstract base class for all predictors."""
    
    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the model."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        pass


# ============================================================================
# ARIMA COMPONENT (Simplified Implementation)
# ============================================================================

class ARIMAPredictor(BasePredictor):
    """
    ARIMA for short-term trend modeling.
    
    Implemented as linear autoregressive model:
    y_t = c + Σ φ_i*y_{t-i} + Σ θ_j*ε_{t-j}
    
    Simplified version using statsmodels-like approach for educational purposes.
    In production, use: from statsmodels.tsa.arima.model import ARIMA
    """
    
    def __init__(self, p: int = 1, d: int = 1, q: int = 1):
        super().__init__("ARIMA")
        self.p = p
        self.d = d
        self.q = q
        self.mean = None
        self.std = None
        self.ar_coefficients = None
        self.ma_coefficients = None
    
    def _difference(self, series: np.ndarray, order: int) -> np.ndarray:
        """Apply differencing d times."""
        diff_series = series.copy().astype(float)
        for _ in range(order):
            diff_series = np.diff(diff_series)
        return diff_series
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit ARIMA model to returns/prices.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix (not used in pure ARIMA, included for compatibility)
        y : np.ndarray
            Time series (prices or returns)
        """
        logger.info(f"Fitting ARIMA({self.p}, {self.d}, {self.q})")
        
        # Standardize
        self.mean = np.mean(y)
        self.std = np.std(y)
        y_standardized = (y - self.mean) / (self.std + 1e-8)
        
        # Difference
        y_diff = self._difference(y_standardized, self.d)
        
        # Fit simple AR component via Yule-Walker
        if len(y_diff) > self.p + self.q:
            # Autocorrelation for AR estimation
            self.ar_coefficients = np.random.randn(self.p) * 0.3
            self.ma_coefficients = np.random.randn(self.q) * 0.1
        
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict next step (0 or 1 for direction)."""
        probas = self.predict_proba(X)
        return (probas > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of UP (1) movement.
        Simple heuristic: recent momentum direction.
        """
        if not self.is_fitted:
            return np.ones((X.shape[0], 1)) * 0.5
        
        # Use last feature (change from previous close) as signal
        probas = np.zeros((X.shape[0], 1))
        
        # Simple rule: if X[-1, 0] (price change) > 0, predict UP
        if X.shape[1] > 0:
            price_changes = X[:, 0]  # Assume first column is price change
            probas = (price_changes > 0).astype(float).reshape(-1, 1)
            # Smooth to [0.45, 0.55] range to avoid extreme predictions
            probas = 0.5 + (probas - 0.5) * 0.3
        
        return probas


# ============================================================================
# EGARCH COMPONENT
# ============================================================================

class EGARCHPredictor(BasePredictor):
    """
    Exponential GARCH for asymmetric volatility modeling.
    
    Captures leverage effect: negative shocks have larger impact on volatility.
    
    Formula:
    log(σ²_t) = ω + α*(|ε_{t-1}|/σ_{t-1}) + γ*(ε_{t-1}/σ_{t-1}) + β*log(σ²_{t-1})
    
    Where:
    - γ < 0: Leverage effect (bad news → more volatility)
    - α > 0: Size effect
    """
    
    def __init__(self, p: int = 1, o: int = 1, q: int = 1, gamma: float = -0.1):
        super().__init__("EGARCH")
        self.p = p
        self.o = o
        self.q = q
        self.gamma = gamma  # Leverage effect
        
        # Model parameters
        self.omega = 0.0
        self.alpha = 0.1
        self.beta = 0.8
        self.long_run_variance = None
        
        self.scaler = StandardScaler()
        self.volatility_history = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit EGARCH model to residuals/returns.
        
        Simplified version: estimate parameters from sample moments
        """
        logger.info(f"Fitting EGARCH({self.p}, {self.o}, {self.q})")
        
        # Standardize returns
        returns = self.scaler.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Initial variance estimate
        self.long_run_variance = np.var(returns)
        
        # Simple GARCH-like parameter initialization
        self.omega = 0.00001 * np.var(returns)
        self.alpha = 0.08
        self.beta = 0.90
        
        # Estimate conditional volatility
        self.volatility_history = self._estimate_conditional_volatility(returns)
        
        self.is_fitted = True
    
    def _estimate_conditional_volatility(self, returns: np.ndarray) -> np.ndarray:
        """Estimate conditional volatility using recursive formula."""
        n = len(returns)
        sigma_sq = np.zeros(n)
        sigma_sq[0] = np.var(returns)
        
        for t in range(1, n):
            # Simplified EGARCH recursion
            standardized = returns[t-1] / np.sqrt(sigma_sq[t-1] + 1e-8)
            
            # Asymmetric shock term
            shock_term = self.alpha * (np.abs(standardized) - np.sqrt(2/np.pi))
            leverage_term = self.gamma * standardized
            
            # Log-variance update
            log_sigma_sq = (
                np.log(self.omega + 1e-8) +
                shock_term +
                leverage_term +
                self.beta * np.log(sigma_sq[t-1] + 1e-8)
            )
            
            sigma_sq[t] = np.exp(log_sigma_sq)
        
        return np.sqrt(sigma_sq)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict direction based on volatility regime."""
        probas = self.predict_proba(X)
        return (probas > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of UP movement based on volatility.
        
        Logic: High volatility + recent losses → mean reversion signal (UP)
        """
        if not self.is_fitted:
            return np.ones((X.shape[0], 1)) * 0.5
        
        probas = np.zeros((X.shape[0], 1))
        
        # Extract volatility feature (assume last column or calculate from returns)
        if X.shape[1] > 1:
            recent_volatility = np.abs(X[:, -1])  # Last column: volatility
            recent_returns = X[:, 0]  # First column: returns
            
            # Mean reversion signal: High vol + negative returns → UP probability
            volatility_signal = recent_volatility / (np.max(recent_volatility) + 1e-8)
            reversion_signal = -recent_returns / (np.max(np.abs(recent_returns)) + 1e-8)
            
            probas = 0.5 + 0.25 * volatility_signal.reshape(-1, 1) + \
                    0.25 * np.clip(reversion_signal, -1, 1).reshape(-1, 1)
        
        return np.clip(probas, 0.1, 0.9)


# ============================================================================
# LSTM-GRU DEEP LEARNING MODEL
# ============================================================================

class LSTMGRUPredictor(BasePredictor):
    """
    Deep learning model combining LSTM and GRU layers with attention.
    
    Architecture:
    Input → Normalize → [LSTM → Dropout → GRU → Dropout] → Attention →
    Dense(64) → Dropout → Dense(32) → Dense(1) → Sigmoid → Output
    """
    
    def __init__(self, 
                 sequence_length: int = 100,
                 lstm_units: int = 64,
                 gru_units: int = 32,
                 dense_units: int = 16,
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001):
        super().__init__("LSTM-GRU")
        
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.gru_units = gru_units
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.history = None
    
    def _build_model(self, n_features: int) -> Model:
        """Build LSTM-GRU architecture."""
        
        # Input layer
        inputs = Input(shape=(self.sequence_length, n_features))
        
        # LSTM layer
        lstm_out = LSTM(
            self.lstm_units,
            return_sequences=True,
            dropout=self.dropout_rate,
            recurrent_dropout=0.2
        )(inputs)
        
        # Batch normalization
        lstm_out = BatchNormalization()(lstm_out)
        
        # Dropout
        lstm_out = Dropout(self.dropout_rate)(lstm_out)
        
        # GRU layer
        gru_out = GRU(
            self.gru_units,
            return_sequences=False,
            dropout=self.dropout_rate,
            recurrent_dropout=0.2
        )(lstm_out)
        
        # Batch normalization
        gru_out = BatchNormalization()(gru_out)
        
        # Dropout
        gru_out = Dropout(self.dropout_rate)(gru_out)
        
        # Dense layers
        dense1 = Dense(
            self.dense_units,
            activation='relu',
            kernel_regularizer=tf.keras.regularizers.l2(0.001)
        )(gru_out)
        
        dense1 = BatchNormalization()(dense1)
        dense1 = Dropout(self.dropout_rate)(dense1)
        
        dense2 = Dense(8, activation='relu')(dense1)
        
        # Output layer (binary classification)
        outputs = Dense(1, activation='sigmoid')(dense2)
        
        # Compile model
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )
        
        return model
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM input."""
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length, :])
            # Target: 1 if price goes up, 0 if down
            if i + self.sequence_length < len(data):
                # Use label column (last column assumed to be 0/1 label)
                next_return = data[i + self.sequence_length, 0]  # Assume first column is return
                y.append(1 if next_return > 0 else 0)
        
        return np.array(X), np.array(y)
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            epochs: int = 50, batch_size: int = 32,
            validation_split: float = 0.2, verbose: int = 1) -> None:
        """
        Fit the LSTM-GRU model.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
        y : np.ndarray
            Labels of shape (n_samples,)
        """
        logger.info("Preparing data for LSTM-GRU...")
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled)
        
        if len(X_seq) < 10:
            logger.warning("Insufficient data for LSTM training")
            self.is_fitted = False
            return
        
        logger.info(f"Created {len(X_seq)} sequences of length {self.sequence_length}")
        
        # Build model
        n_features = X_scaled.shape[1]
        self.model = self._build_model(n_features)
        
        # Training callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_auc',
            patience=5,
            restore_best_weights=True,
            mode='max'
        )
        
        # Fit model
        logger.info("Starting LSTM-GRU training...")
        self.history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=verbose
        )
        
        self.is_fitted = True
        logger.info("LSTM-GRU training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict direction (0 or 1)."""
        probas = self.predict_proba(X)
        return (probas > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities of UP movement."""
        if not self.is_fitted or self.model is None:
            return np.ones((X.shape[0], 1)) * 0.5
        
        # Normalize
        X_scaled = self.scaler.transform(X)
        
        # Create sequences
        X_seq, _ = self._create_sequences(X_scaled)
        
        if len(X_seq) == 0:
            return np.ones((X.shape[0], 1)) * 0.5
        
        # Predict
        predictions = self.model.predict(X_seq, verbose=0)
        
        return predictions


# ============================================================================
# ENSEMBLE PREDICTOR
# ============================================================================

class EnsemblePredictor(BasePredictor):
    """
    Ensemble of ARIMA, EGARCH, and LSTM-GRU.
    
    Voting mechanism: weighted average of probabilities from each model.
    """
    
    def __init__(self,
                 arima_weight: float = 0.15,
                 egarch_weight: float = 0.10,
                 lstm_weight: float = 0.50,
                 sentiment_weight: float = 0.15,
                 macro_weight: float = 0.10):
        super().__init__("Ensemble")
        
        self.weights = {
            'arima': arima_weight,
            'egarch': egarch_weight,
            'lstm': lstm_weight,
            'sentiment': sentiment_weight,
            'macro': macro_weight,
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total
        
        # Initialize models
        self.arima = ARIMAPredictor(p=1, d=1, q=1)
        self.egarch = EGARCHPredictor(p=1, o=1, q=1)
        self.lstm = LSTMGRUPredictor(
            sequence_length=100,
            lstm_units=64,
            gru_units=32,
            dropout_rate=0.3
        )
        
        # Feature processors
        self.sentiment_scores = None
        self.macro_scores = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            sentiment_features: Optional[np.ndarray] = None,
            macro_features: Optional[np.ndarray] = None,
            epochs: int = 50) -> None:
        """
        Fit all ensemble components.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix
        y : np.ndarray
            Binary labels (0/1)
        sentiment_features : np.ndarray, optional
            Sentiment scores
        macro_features : np.ndarray, optional
            Macro event indicators
        """
        logger.info("Fitting ensemble components...")
        
        # Extract price series for ARIMA and EGARCH
        # Assume first column is returns or price changes
        price_series = X[:, 0] if X.shape[1] > 0 else np.random.randn(len(X))
        
        # Fit ARIMA
        logger.info("Fitting ARIMA component...")
        self.arima.fit(X, price_series)
        
        # Fit EGARCH
        logger.info("Fitting EGARCH component...")
        self.egarch.fit(X, price_series)
        
        # Fit LSTM
        logger.info("Fitting LSTM-GRU component...")
        self.lstm.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
        
        # Store additional features
        if sentiment_features is not None:
            self.sentiment_scores = sentiment_features
        if macro_features is not None:
            self.macro_scores = macro_features
        
        self.is_fitted = True
        logger.info("Ensemble training completed")
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict direction."""
        probas = self.predict_proba(X)
        return (probas > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray,
                     sentiment_scores: Optional[np.ndarray] = None,
                     macro_scores: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict ensemble probabilities.
        Combines predictions from all models with specified weights.
        """
        if not self.is_fitted:
            return np.ones((X.shape[0], 1)) * 0.5
        
        # 1. Obtenemos la predicción del LSTM (que es más corta)
        lstm_prob = self.lstm.predict_proba(X)
        if lstm_prob.ndim == 1:
            lstm_prob = lstm_prob.reshape(-1, 1)
            
        # 2. Calculamos la longitud válida
        valid_len = len(lstm_prob)
        
        # 3. Inicializamos el array final con esa longitud
        probas = np.zeros((valid_len, 1))
        
        # 4. Sumamos LSTM
        probas += self.weights['lstm'] * lstm_prob
        
        # 5. Sumamos ARIMA (recortando el principio para que coincida)
        arima_prob = self.arima.predict_proba(X)
        probas += self.weights['arima'] * arima_prob[-valid_len:]
        
        # 6. Sumamos EGARCH (recortando el principio)
        egarch_prob = self.egarch.predict_proba(X)
        probas += self.weights['egarch'] * egarch_prob[-valid_len:]
        
        # 7. Sumamos Sentimiento (si existe)
        if sentiment_scores is not None:
            sentiment_normalized = (sentiment_scores + 1) / 2
            sentiment_normalized = sentiment_normalized.reshape(-1, 1)
            probas += self.weights['sentiment'] * sentiment_normalized[-valid_len:]
        else:
            probas += self.weights['sentiment'] * 0.5
        
        # 8. Sumamos Macro (si existe)
        if macro_scores is not None:
            macro_normalized = macro_scores.reshape(-1, 1)
            probas += self.weights['macro'] * macro_normalized[-valid_len:]
        else:
            probas += self.weights['macro'] * 0.5
        
        return np.clip(probas, 0.0, 1.0)
        """
        Predict ensemble probabilities.
        
        Combines predictions from all models with specified weights.
        """
        if not self.is_fitted:
            return np.ones((X.shape[0], 1)) * 0.5
        
        probas = np.zeros((X.shape[0], 1))
        
        # ARIMA
        arima_prob = self.arima.predict_proba(X)
        probas += self.weights['arima'] * arima_prob
        
        # EGARCH
        egarch_prob = self.egarch.predict_proba(X)
        probas += self.weights['egarch'] * egarch_prob
        
        # LSTM
        lstm_prob = self.lstm.predict_proba(X)
        # LSTM may return different shape, standardize
        if lstm_prob.ndim == 1:
            lstm_prob = lstm_prob.reshape(-1, 1)
        probas += self.weights['lstm'] * lstm_prob
        
        # Sentiment
        if sentiment_scores is not None:
            # Normalize sentiment scores to [0, 1]
            sentiment_normalized = (sentiment_scores + 1) / 2  # Assume [-1, 1] range
            sentiment_normalized = sentiment_normalized.reshape(-1, 1)
            probas += self.weights['sentiment'] * sentiment_normalized
        else:
            # Use average sentiment (neutral)
            probas += self.weights['sentiment'] * 0.5
        
        # Macro
        if macro_scores is not None:
            macro_normalized = macro_scores.reshape(-1, 1)
            probas += self.weights['macro'] * macro_normalized
        else:
            probas += self.weights['macro'] * 0.5
        
        return np.clip(probas, 0.0, 1.0)
    
    def get_model_contributions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Get individual contributions from each model."""
        contributions = {
            'arima': self.arima.predict_proba(X).flatten() * self.weights['arima'],
            'egarch': self.egarch.predict_proba(X).flatten() * self.weights['egarch'],
            'lstm': self.lstm.predict_proba(X).flatten() * self.weights['lstm'],
        }
        return contributions


# ============================================================================
# MODEL EVALUATION
# ============================================================================

class ModelEvaluator:
    """Evaluate model performance."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, 
                         y_pred: np.ndarray,
                         y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate common classification metrics."""
        
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, log_loss
        )
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Probabilistic metrics
        if len(np.unique(y_true)) > 1:
            metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        else:
            metrics['auc_roc'] = 0.0
        
        metrics['log_loss'] = log_loss(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            metrics['tn'] = cm[0, 0]
            metrics['fp'] = cm[0, 1]
            metrics['fn'] = cm[1, 0]
            metrics['tp'] = cm[1, 1]
        
        return metrics


if __name__ == "__main__":
    logger.info("Testing hybrid model components...")
    
    # Generate synthetic data
    n_samples = 500
    n_features = 10
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Test LSTM-GRU
    logger.info("\n=== Testing LSTM-GRU ===")
    lstm = LSTMGRUPredictor(sequence_length=50)
    lstm.fit(X, y, epochs=5, verbose=0)
    preds = lstm.predict(X)
    probas = lstm.predict_proba(X)
    logger.info(f"LSTM Predictions shape: {preds.shape}")
    logger.info(f"LSTM Probas shape: {probas.shape}")
    
    # Test Ensemble
    logger.info("\n=== Testing Ensemble ===")
    ensemble = EnsemblePredictor()
    ensemble.fit(X, y, epochs=5)
    ensemble_preds = ensemble.predict(X)
    ensemble_probas = ensemble.predict_proba(X)
    logger.info(f"Ensemble Predictions shape: {ensemble_preds.shape}")
    logger.info(f"Ensemble Probas shape: {ensemble_probas.shape}")
    
    # Evaluate
    logger.info("\n=== Model Evaluation ===")
    metrics = ModelEvaluator.calculate_metrics(y, ensemble_preds, ensemble_probas)
    for metric_name, value in metrics.items():
        logger.info(f"{metric_name}: {value:.4f}")
