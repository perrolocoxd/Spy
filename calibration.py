"""
Calibration and Evaluation Module.
Implements Brier Score, isotonic regression, and probability calibration.

Purpose:
- Ensure predicted probabilities match empirical frequencies
- Correct overconfidence in predictions
- Generate calibration curves for model diagnostics

Mathematical Formulations:
Brier Score: BS = (1/N) Σ(p_i - y_i)²
Isotonic Regression: minimizes Σ(y_i - ŷ_i)² subject to ŷ_i monotonically non-decreasing

Author: Senior Quantitative Trading Engineer
Python 3.10+
"""

import logging
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
# --- BLOQUE CORREGIDO ---
from sklearn.metrics import (
    brier_score_loss, roc_auc_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve  # <--- Esta es la corrección
# ------------------------
from scipy.optimize import minimize
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class CalibrationMetrics:
    """Results of calibration analysis."""
    brier_score: float
    brier_score_baseline: float  # For comparison
    expected_calibration_error: float
    max_calibration_error: float
    auc_roc: float
    log_loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    calibration_ratio: float  # Actual frequency / predicted probability


@dataclass
class CalibrationResult:
    """Result of probability calibration."""
    original_probabilities: np.ndarray
    calibrated_probabilities: np.ndarray
    calibration_method: str  # "isotonic" or "platt"
    isotonic_model: Optional[IsotonicRegression] = None


# ============================================================================
# BRIER SCORE CALCULATOR
# ============================================================================

class BrierScoreCalculator:
    """
    Calculates Brier Score and related metrics.
    
    Brier Score measures accuracy of probabilistic predictions:
    BS = (1/N) Σ(p_i - y_i)²
    
    Properties:
    - Range: [0, 1], lower is better
    - 0: Perfect predictions
    - 1: Completely wrong
    - 0.25: Random guessing for binary classification
    """
    
    @staticmethod
    def calculate(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        """
        Calculate Brier Score.
        
        Parameters
        ----------
        y_true : np.ndarray
            True binary labels (0 or 1)
        y_pred_proba : np.ndarray
            Predicted probabilities for class 1
            
        Returns
        -------
        float
            Brier Score
        """
        return brier_score_loss(y_true, y_pred_proba)
    
    @staticmethod
    def decompose(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        """
        Decompose Brier Score into calibration and refinement components.
        
        BS = Calibration + Refinement - Uncertainty
        
        Where:
        - Calibration: MSE of predicted vs observed frequencies (over-/under-confidence)
        - Refinement: variance of predictions (discrimination ability)
        - Uncertainty: entropy of true class distribution
        
        Returns
        -------
        Dict[str, float]
            Components of Brier Score
        """
        # Bin probabilities
        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        brier = brier_score_loss(y_true, y_pred_proba)
        
        # Calibration: expected squared difference between predicted and observed frequency
        calibration = 0.0
        total_samples = len(y_true)
        
        for i in range(n_bins):
            mask = (y_pred_proba >= bin_edges[i]) & (y_pred_proba < bin_edges[i + 1])
            if mask.sum() > 0:
                predicted_prob = bin_centers[i]
                observed_freq = y_true[mask].mean()
                calibration += (predicted_prob - observed_freq) ** 2 * mask.sum() / total_samples
        
        # Refinement (sharpness): variance of predictions
        refinement = np.mean(y_pred_proba * (1 - y_pred_proba))
        
        # Uncertainty: entropy of true labels
        pos_freq = y_true.mean()
        uncertainty = pos_freq * (1 - pos_freq)
        
        return {
            'brier_score': float(brier),
            'calibration': float(calibration),
            'refinement': float(refinement),
            'uncertainty': float(uncertainty),
        }
    
    @staticmethod
    def calculate_by_threshold(y_true: np.ndarray, 
                               y_pred_proba: np.ndarray,
                               thresholds: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Calculate Brier Score at different decision thresholds.
        
        Useful for finding optimal operating point.
        """
        if thresholds is None:
            thresholds = np.arange(0.0, 1.01, 0.05)
        
        results = []
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            
            bs = brier_score_loss(y_true, y_pred_proba)
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            results.append({
                'threshold': thresh,
                'brier_score': bs,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1,
            })
        
        return pd.DataFrame(results)


# ============================================================================
# CALIBRATION CURVE ANALYZER
# ============================================================================

class CalibrationCurveAnalyzer:
    """
    Analyzes calibration curves to assess probability quality.
    
    Perfect calibration: predicted probabilities match observed frequencies.
    - Perfect calibration line: y = x
    - Above line: underconfident (predictions too low)
    - Below line: overconfident (predictions too high)
    """
    
    @staticmethod
    def calculate_calibration_curve(y_true: np.ndarray, 
                                   y_pred_proba: np.ndarray,
                                   n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate calibration curve.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        n_bins : int
            Number of bins for grouping predictions
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (mean_predicted_proba, fraction_of_positives)
        """
        prob_true, prob_pred = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        return prob_pred, prob_true
    
    @staticmethod
    def calculate_expected_calibration_error(y_true: np.ndarray, 
                                            y_pred_proba: np.ndarray,
                                            n_bins: int = 10) -> float:
        """
        Calculate Expected Calibration Error (ECE).
        
        ECE = Σ |accuracy_bin - confidence_bin| * (n_bin / N)
        
        Measures average difference between confidence and accuracy.
        """
        prob_pred, prob_true = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        
        ece = np.mean(np.abs(prob_true - prob_pred))
        return float(ece)
    
    @staticmethod
    def calculate_max_calibration_error(y_true: np.ndarray, 
                                        y_pred_proba: np.ndarray,
                                        n_bins: int = 10) -> float:
        """
        Calculate Maximum Calibration Error (MCE).
        
        MCE = max(|accuracy_bin - confidence_bin|)
        
        Identifies largest miscalibration.
        """
        prob_pred, prob_true = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        
        mce = np.max(np.abs(prob_true - prob_pred))
        return float(mce)
    
    @staticmethod
    def plot_calibration_curve(y_true: np.ndarray, 
                              y_pred_proba: np.ndarray,
                              model_name: str = "Model",
                              save_path: Optional[str] = None) -> None:
        """
        Plot calibration curve.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        model_name : str
            Name of model for plotting
        save_path : str, optional
            Path to save figure
        """
        prob_pred, prob_true = calibration_curve(
            y_true, y_pred_proba, n_bins=10, strategy='uniform'
        )
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        
        # Model calibration
        ax.plot(prob_pred, prob_true, 's-', label=model_name, linewidth=2)
        
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(f'Calibration Curve - {model_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-0.05, 1.05])
        ax.set_ylim([-0.05, 1.05])
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Calibration curve saved to {save_path}")
        
        plt.show()


# ============================================================================
# ISOTONIC REGRESSION CALIBRATOR
# ============================================================================

class IsotonicCalibrator:
    """
    Calibrates probabilities using isotonic regression.
    
    Isotonic regression is a non-parametric calibration method that:
    - Fits a monotonically increasing function to data
    - Requires less data than parametric methods
    - Flexible (can fit any monotonic relationship)
    
    Formulation:
    minimize: Σ w_i(y_i - ŷ_i)²
    subject to: ŷ_1 ≤ ŷ_2 ≤ ... ≤ ŷ_n
    """
    
    def __init__(self, out_of_bounds: str = 'clip'):
        """
        Initialize isotonic calibrator.
        
        Parameters
        ----------
        out_of_bounds : str
            How to handle predictions outside [0, 1]
            Options: 'clip', 'separate'
        """
        self.isotonic_regressor = IsotonicRegression(
            out_of_bounds=out_of_bounds,
            increasing=True
        )
        self.is_fitted = False
    
    def fit(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> None:
        """
        Fit isotonic regression to predicted probabilities.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        """
        logger.info("Fitting isotonic regression calibrator...")
        
        # Ensure proper shapes
        y_true = np.asarray(y_true).flatten()
        y_pred_proba = np.asarray(y_pred_proba).flatten()
        
        # Remove NaNs
        mask = ~(np.isnan(y_true) | np.isnan(y_pred_proba))
        y_true = y_true[mask]
        y_pred_proba = y_pred_proba[mask]
        
        if len(y_true) < 2:
            logger.warning("Insufficient data for isotonic regression")
            return
        
        # Fit
        self.isotonic_regressor.fit(y_pred_proba, y_true)
        self.is_fitted = True
        
        logger.info("Isotonic regression fitting completed")
    
    def calibrate(self, y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Calibrate probabilities using fitted isotonic regression.
        
        Parameters
        ----------
        y_pred_proba : np.ndarray
            Predicted probabilities to calibrate
            
        Returns
        -------
        np.ndarray
            Calibrated probabilities
        """
        if not self.is_fitted:
            logger.warning("Isotonic regressor not fitted, returning original predictions")
            return y_pred_proba
        
        calibrated = self.isotonic_regressor.predict(y_pred_proba.flatten())
        return np.clip(calibrated, 0.0, 1.0)


# ============================================================================
# PLATT SCALING CALIBRATOR
# ============================================================================

class PlattScalingCalibrator:
    """
    Calibrates probabilities using Platt scaling (logistic calibration).
    
    Assumes calibration function is logistic:
    p_calibrated = 1 / (1 + exp(-(A*p + B)))
    
    Simpler than isotonic regression but makes parametric assumptions.
    Good when limited calibration data available.
    """
    
    def __init__(self, max_iter: int = 100):
        """
        Initialize Platt scaling calibrator.
        
        Parameters
        ----------
        max_iter : int
            Maximum iterations for optimization
        """
        self.A = None
        self.B = None
        self.max_iter = max_iter
        self.is_fitted = False
    
    def fit(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> None:
        """
        Fit Platt scaling parameters.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        """
        logger.info("Fitting Platt scaling calibrator...")
        
        y_true = np.asarray(y_true).flatten()
        y_pred_proba = np.asarray(y_pred_proba).flatten()
        
        # Remove NaNs
        mask = ~(np.isnan(y_true) | np.isnan(y_pred_proba))
        y_true = y_true[mask]
        y_pred_proba = y_pred_proba[mask]
        
        # Clip predictions to avoid log(0) and log(1)
        epsilon = 1e-15
        y_pred_proba = np.clip(y_pred_proba, epsilon, 1 - epsilon)
        
        # Objective function: negative log-likelihood
        def objective(params):
            A, B = params
            logits = A * np.log(y_pred_proba / (1 - y_pred_proba)) + B
            predictions = 1 / (1 + np.exp(-logits))
            predictions = np.clip(predictions, epsilon, 1 - epsilon)
            nll = -np.mean(
                y_true * np.log(predictions) + (1 - y_true) * np.log(1 - predictions)
            )
            return nll
        
        # Optimize
        result = minimize(objective, x0=[1.0, 0.0], method='BFGS', 
                         options={'maxiter': self.max_iter})
        
        self.A, self.B = result.x
        self.is_fitted = True
        
        logger.info(f"Platt scaling fitted: A={self.A:.4f}, B={self.B:.4f}")
    
    def calibrate(self, y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Calibrate probabilities using fitted Platt scaling.
        
        Parameters
        ----------
        y_pred_proba : np.ndarray
            Predicted probabilities to calibrate
            
        Returns
        -------
        np.ndarray
            Calibrated probabilities
        """
        if not self.is_fitted:
            logger.warning("Platt scaler not fitted, returning original predictions")
            return y_pred_proba
        
        y_pred_proba = np.asarray(y_pred_proba).flatten()
        epsilon = 1e-15
        y_pred_proba = np.clip(y_pred_proba, epsilon, 1 - epsilon)
        
        # Apply Platt scaling
        logits = self.A * np.log(y_pred_proba / (1 - y_pred_proba)) + self.B
        calibrated = 1 / (1 + np.exp(-logits))
        
        return np.clip(calibrated, 0.0, 1.0)


# ============================================================================
# COMPREHENSIVE EVALUATOR
# ============================================================================

class ComprehensiveEvaluator:
    """
    Complete evaluation and calibration pipeline.
    """
    
    def __init__(self):
        self.brier_calculator = BrierScoreCalculator()
        self.cal_curve_analyzer = CalibrationCurveAnalyzer()
        self.isotonic_calibrator = IsotonicCalibrator()
        self.platt_calibrator = PlattScalingCalibrator()
    
    def evaluate(self, y_true: np.ndarray, 
                y_pred_proba: np.ndarray,
                calibrate: bool = True,
                method: str = 'isotonic') -> Tuple[CalibrationMetrics, CalibrationResult]:
        """
        Complete evaluation and calibration.
        
        Parameters
        ----------
        y_true : np.ndarray
            True binary labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        calibrate : bool
            Whether to calibrate predictions
        method : str
            Calibration method ('isotonic' or 'platt')
            
        Returns
        -------
        Tuple[CalibrationMetrics, CalibrationResult]
            Evaluation metrics and calibrated predictions
        """
        y_true = np.asarray(y_true).flatten()
        y_pred_proba = np.asarray(y_pred_proba).flatten()
        
        # Calculate metrics
        brier = brier_score_loss(y_true, y_pred_proba)
        brier_baseline = brier_score_loss(y_true, np.ones_like(y_true) * y_true.mean())
        
        ece = self.cal_curve_analyzer.calculate_expected_calibration_error(
            y_true, y_pred_proba
        )
        mce = self.cal_curve_analyzer.calculate_max_calibration_error(
            y_true, y_pred_proba
        )
        
        try:
            auc = roc_auc_score(y_true, y_pred_proba)
        except:
            auc = 0.0
        
        from sklearn.metrics import log_loss
        ll = log_loss(y_true, y_pred_proba)
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Calibration ratio
        cal_ratio = y_true.mean() / (y_pred_proba.mean() + 1e-8)
        
        metrics = CalibrationMetrics(
            brier_score=brier,
            brier_score_baseline=brier_baseline,
            expected_calibration_error=ece,
            max_calibration_error=mce,
            auc_roc=auc,
            log_loss=ll,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            calibration_ratio=cal_ratio,
        )
        
        # Calibration
        if calibrate:
            if method == 'isotonic':
                self.isotonic_calibrator.fit(y_true, y_pred_proba)
                calibrated_proba = self.isotonic_calibrator.calibrate(y_pred_proba)
                iso_model = self.isotonic_calibrator.isotonic_regressor
            else:  # platt
                self.platt_calibrator.fit(y_true, y_pred_proba)
                calibrated_proba = self.platt_calibrator.calibrate(y_pred_proba)
                iso_model = None
            
            cal_result = CalibrationResult(
                original_probabilities=y_pred_proba,
                calibrated_probabilities=calibrated_proba,
                calibration_method=method,
                isotonic_model=iso_model,
            )
        else:
            cal_result = CalibrationResult(
                original_probabilities=y_pred_proba,
                calibrated_probabilities=y_pred_proba,
                calibration_method='none',
            )
        
        return metrics, cal_result


# ============================================================================
# MAIN EXECUTION / TESTING
# ============================================================================

if __name__ == "__main__":
    logger.info("Testing calibration and evaluation module...")
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.binomial(1, 0.5, n_samples)
    
    # Overconfident predictions
    y_pred_proba = np.random.beta(2, 2, n_samples)
    
    # Evaluate
    evaluator = ComprehensiveEvaluator()
    metrics, cal_result = evaluator.evaluate(
        y_true, y_pred_proba,
        calibrate=True,
        method='isotonic'
    )
    
    print("\n=== EVALUATION METRICS ===")
    print(f"Brier Score: {metrics.brier_score:.4f}")
    print(f"Brier Score (baseline): {metrics.brier_score_baseline:.4f}")
    print(f"Expected Calibration Error: {metrics.expected_calibration_error:.4f}")
    print(f"Max Calibration Error: {metrics.max_calibration_error:.4f}")
    print(f"AUC-ROC: {metrics.auc_roc:.4f}")
    print(f"Log Loss: {metrics.log_loss:.4f}")
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall: {metrics.recall:.4f}")
    print(f"F1 Score: {metrics.f1:.4f}")
    
    print("\n=== CALIBRATION RESULTS ===")
    print(f"Method: {cal_result.calibration_method}")
    print(f"Original mean probability: {cal_result.original_probabilities.mean():.4f}")
    print(f"Calibrated mean probability: {cal_result.calibrated_probabilities.mean():.4f}")
    
    # Brier score decomposition
    print("\n=== BRIER SCORE DECOMPOSITION ===")
    decomposition = BrierScoreCalculator.decompose(y_true, y_pred_proba)
    for key, value in decomposition.items():
        print(f"{key}: {value:.6f}")
