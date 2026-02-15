"""
MATHEMATICAL FRAMEWORK AND FORMULAS

Complete mathematical formulations for the Intraday Direction Prediction System.
Includes time series models, feature engineering formulas, and calibration methods.

Author: Senior Quantitative Trading Engineer
Python 3.10+
"""

# ============================================================================
# 1. GAP ANALYSIS - STATISTICAL FRAMEWORK
# ============================================================================

"""
GAP DEFINITION AND MEAN REVERSION

Gap Formula:
    Gap_t = (Open_t - Close_{t-1}) / Close_{t-1} × 100%

Normalized Gap (Z-score):
    Z_gap = (Gap_t - μ_gap) / σ_gap
    
    where:
    - μ_gap = mean daily gap (historical)
    - σ_gap = standard deviation of daily gaps
    - |Z_gap| > 2 indicates "significant" gap

EMPIRICAL FINDINGS (SPY):
    P(close > open | negative gap) = 58%
    P(gap completely filled | negative gap) = 17%
    Expected mean reversion: μ_reversion ≈ 0.65

Mean Reversion Probability (Heuristic):
    P(reversion_t) = α·I(Gap_t < -0.3%) + β·I(σ_t > σ_75) + γ·I(r_{t-1} < -1%)
    
    where:
    - α = 0.40 (weight for large negative gap)
    - β = 0.25 (weight for high volatility)
    - γ = 0.15 (weight for previous down day)
    - I(·) = indicator function (0 or 1)
    - σ_75 = 75th percentile historical volatility
    
Gap Fill Ratio:
    Fill_t = (Close_t - Open_t) / (Open_t - Close_{t-1})
    
    Interpretation:
    - Fill_t = 0: No fill
    - Fill_t = 1: Complete fill
    - Fill_t > 1: Gap overshoot

RISK FACTORS:
    - Overnight gaps are larger: E[|Gap|_overnight] > E[|Gap|_intraday]
    - VIX correlation: Higher VIX → Larger expected gaps
    - Fed announcement days: Expected gap increases 200-300%
"""

# ============================================================================
# 2. FUTURES LEAD-LAG AND FAIR VALUE
# ============================================================================

"""
SPOT-FUTURES RELATIONSHIP

Lead-Lag Detection:
    For lags τ ∈ [-60, 60] minutes:
    ρ(τ) = Corr(r_spot(t), r_futures(t+τ))
    
    Optimal lag: τ* = arg max |ρ(τ)|
    Empirical finding: τ* ≈ 20-45 minutes (futures lead)

FAIR VALUE CALCULATION

Classical Formula (Cost-of-carry model):
    FV_t = Spot_t × e^((r+d-y)·T)
    
    where:
    - r = risk-free rate
    - d = dividend yield
    - y = borrowing cost
    - T = time to maturity
    
Practical Formula (used in system):
    FV_t = Spot_t + β(Futures_t - Spot_t) + Drift_t
    
    where β is estimated via regression:
    Futures_t = α + β·Spot_t + ε_t
    
Beta Coefficient Estimation:
    β̂ = Cov(r_futures, r_spot) / Var(r_spot)
    
    Properties:
    - β̂ ≈ 0.95-1.05 (typically near 1)
    - β̂ changes with market regime
    - Rolling window: 252 trading days recommended

FV Deviation Signal:
    σ_FV = (FV_t - Spot_t) / Spot_t  [as percentage]
    
    Interpretation:
    - σ_FV > +0.5%: Futures overpriced → Expect DOWN
    - σ_FV < -0.5%: Futures underpriced → Expect UP
    - |σ_FV| < 0.1%: Fair value, neutral signal

Lead-Lag Signal Generation:
    Signal_{t} = Sign(σ_FV) × min(|σ_FV| / σ_threshold, 1)
    
    Normalized to [-1, 1] range for probability mapping
"""

# ============================================================================
# 3. TECHNICAL INDICATORS
# ============================================================================

"""
SIMPLE MOVING AVERAGE (SMA)
    SMA_n(t) = (1/n) Σ_{i=0}^{n-1} Close_{t-i}
    
    Used periods: n ∈ {20, 50, 200}
    
RELATIVE STRENGTH INDEX (RSI)
    RS = Avg(Gains) / Avg(Losses)
    RSI = 100 - 100/(1 + RS)
    
    Period: 14 days
    Overbought: RSI > 70
    Oversold: RSI < 30

AVERAGE TRUE RANGE (ATR)
    TR_t = max(High_t - Low_t, |High_t - Close_{t-1}|, |Low_t - Close_{t-1}|)
    ATR_n(t) = EMA(TR, n)  [Exponential Moving Average]
    
    Period: 14 days
    Interpretation: Volatility measure in price units

VOLATILITY REGIME CLASSIFICATION
    σ_20 = rolling 20-day standard deviation
    
    σ_low = 25th percentile of σ_20
    σ_high = 75th percentile of σ_20
    
    Regime assignment:
    - "low" if σ_20 < σ_low
    - "high" if σ_20 > σ_high
    - "medium" otherwise
"""

# ============================================================================
# 4. ARIMA MODEL FOR TREND
# ============================================================================

"""
AUTOREGRESSIVE INTEGRATED MOVING AVERAGE: ARIMA(p, d, q)

General Form:
    Δ^d y_t = c + Σ_{i=1}^{p} φ_i Δ^d y_{t-i} + Σ_{j=1}^{q} θ_j ε_{t-j} + ε_t
    
    where:
    - Δ^d = differencing operator applied d times
    - φ_i = AR coefficients (autoregressive)
    - θ_j = MA coefficients (moving average)
    - ε_t ~ N(0, σ²) = white noise

SYSTEM CONFIGURATION: ARIMA(1, 1, 1)
    y_t = φ_1 y_{t-1} + θ_1 ε_{t-1} + ε_t
    
    Applied to: Daily close-to-close returns
    Horizon: 1-day ahead prediction

Parameter Estimation:
    Maximum Likelihood Estimation (MLE):
    L(φ, θ | y) ∝ exp(-Σ ε_t² / 2σ²)

Stationarity Condition:
    All roots of φ(B) = 1 - φ_1 B lie outside unit circle
    (Ensured by differencing)

Expected Performance:
    - Captures linear trends (short-term momentum)
    - Fails on non-linear patterns
    - Weights recent observations equally
"""

# ============================================================================
# 5. EGARCH MODEL FOR ASYMMETRIC VOLATILITY
# ============================================================================

"""
EXPONENTIAL GENERALIZED AUTOREGRESSIVE CONDITIONAL HETEROSKEDASTICITY
EGARCH(p, o, q)

Key Feature: Models leverage effect (negative shocks → larger volatility response)

Specification:
    log(σ²_t) = ω + Σ_{i=1}^{p} α_i |ε_{t-i}/σ_{t-i}| 
              + Σ_{i=1}^{o} γ_i (ε_{t-i}/σ_{t-i})
              + Σ_{j=1}^{q} β_j log(σ²_{t-j})

Where:
    σ²_t = conditional variance
    ε_t = innovation process
    ω = intercept
    α_i > 0 = size effect (magnitude of shocks)
    γ_i < 0 = leverage effect (sign of shocks)
    β_j = persistence of volatility

SYSTEM CONFIGURATION: EGARCH(1, 1, 1)
    log(σ²_t) = ω + α_1 |ε_{t-1}/σ_{t-1}| + γ_1 (ε_{t-1}/σ_{t-1}) + β_1 log(σ²_{t-1})

Leverage Effect Interpretation:
    γ_1 < 0 (typically γ_1 ≈ -0.1):
    - Negative innovations (market decline) → increase volatility by |γ_1| factor
    - Positive innovations (market rally) → decrease volatility
    - Impact asymmetry: Bad news "scares" market more than good news

Standardized Shock Term:
    z_t = ε_t / σ_t ~ N(0, 1)
    
    Shock contribution:
    log(σ²_{t+1}) increments by: α_1|z_t| + γ_1 z_t

Example Scenario:
    If z_t = -2 (bad news):
        Contribution = 0.08 × 2 + (-0.1) × (-2) = 0.16 + 0.20 = 0.36
    
    If z_t = +2 (good news):
        Contribution = 0.08 × 2 + (-0.1) × (+2) = 0.16 - 0.20 = -0.04
    
    Ratio = 0.36 / 0.04 = 9x larger response to bad news

Estimation:
    Maximum Likelihood with numerical optimization (BFGS, Newton-Raphson)
    
Advantages over GARCH:
    1. No positivity constraints on parameters
    2. Models asymmetry directly
    3. More flexible response to shocks
"""

# ============================================================================
# 6. LSTM-GRU DEEP LEARNING ARCHITECTURE
# ============================================================================

"""
LONG SHORT-TERM MEMORY (LSTM) CELL

Forward Pass:
    Forget gate:    f_t = σ(W_f·[h_{t-1}, x_t] + b_f)
    Input gate:     i_t = σ(W_i·[h_{t-1}, x_t] + b_i)
    Candidate:      C̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c)
    Cell state:     C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
    Output gate:    o_t = σ(W_o·[h_{t-1}, x_t] + b_o)
    Hidden state:   h_t = o_t ⊙ tanh(C_t)
    
Where:
    σ = sigmoid activation
    ⊙ = element-wise multiplication
    W_* = weight matrices
    b_* = bias vectors

GATED RECURRENT UNIT (GRU) - Simplified LSTM
    Reset gate:     r_t = σ(W_r·[h_{t-1}, x_t])
    Update gate:    u_t = σ(W_u·[h_{t-1}, x_t])
    Candidate:      h̃_t = tanh(W_h·[r_t ⊙ h_{t-1}, x_t])
    Hidden state:   h_t = (1 - u_t) ⊙ h_{t-1} + u_t ⊙ h̃_t

SYSTEM ARCHITECTURE

Input Layer:
    Shape: (batch_size, sequence_length=100, n_features)
    Features: gap_normalized, sma_20, sma_50, rsi_14, atr_14, volume_ratio, sentiment

LSTM Layer 1:
    Units: 64
    Activation: tanh
    Recurrent dropout: 0.2
    Return sequences: True
    Output shape: (batch_size, 100, 64)

BatchNormalization:
    Normalize activations
    Improves training stability
    Reduces internal covariate shift

Dropout Layer:
    Probability: 0.3
    Prevents overfitting

GRU Layer:
    Units: 32
    Activation: tanh
    Recurrent dropout: 0.2
    Return sequences: False
    Output shape: (batch_size, 32)

Dense Layers:
    Dense(16, relu) with dropout(0.3)
    Dense(8, relu)
    Dense(1, sigmoid) → probability [0, 1]

Loss Function:
    Binary Cross-Entropy: BCE = -(y·log(ŷ) + (1-y)·log(1-ŷ))
    
Optimizer:
    Adam: adaptive learning rate (α=0.001)
    β_1 = 0.9, β_2 = 0.999

Metrics:
    Accuracy: (TP + TN) / (TP + TN + FP + FN)
    AUC-ROC: Area under ROC curve
"""

# ============================================================================
# 7. ENSEMBLE VOTING MECHANISM
# ============================================================================

"""
WEIGHTED ENSEMBLE COMBINATION

Components and Weights:
    P_ensemble = w_ARIMA × P_ARIMA + w_EGARCH × P_EGARCH + w_LSTM × P_LSTM 
               + w_Sentiment × P_Sentiment + w_Macro × P_Macro
    
    where Σ w_i = 1

Default Configuration:
    w_ARIMA = 0.15      (trend capture)
    w_EGARCH = 0.10     (volatility regimes)
    w_LSTM = 0.50       (complex patterns)
    w_Sentiment = 0.15  (news/social signals)
    w_Macro = 0.10      (pre-announcement drift)

Model Contribution Analysis:
    Contribution_i(t) = w_i × P_i(t)
    
    Interpretation:
    - Track which model drives predictions
    - Identify model disagreement
    - Detect when sentiment/macro override technicals

Voting Dynamics:
    Case 1: Strong consensus
        All P_i close to 0.9 → P_ensemble ≈ 0.88 (high confidence)
    
    Case 2: Disagreement
        P_LSTM = 0.8, P_Sentiment = 0.2 → P_ensemble ≈ 0.65 (moderate)
    
    Case 3: Sentiment extreme
        P_LSTM = 0.6, P_Sentiment = 0.95 → P_ensemble ≈ 0.72 (sentiment pulls up)
"""

# ============================================================================
# 8. SENTIMENT SCORING (FINBERT)
# ============================================================================

"""
FINBERT CLASSIFICATION

Model Output:
    P(positive | text) + P(negative | text) + P(neutral | text) = 1
    
    Each ∈ [0, 1]

Composite Sentiment Score:
    S_composite = P(positive) - P(negative)
    
    Range: [-1, 1]
    Interpretation:
    - S > +0.3: Bullish sentiment
    - S < -0.3: Bearish sentiment
    - -0.3 ≤ S ≤ +0.3: Neutral

Time Series Aggregation (moving window):
    S_agg(t) = Σ_{i=0}^{n-1} w_i × S_i(t-i)
    
    where w_i = exponential weights (recent news more important)
    w_i = (1-λ)λ^i / (1-λ^n)
    λ = 0.9 (decay factor)

Example Aggregation:
    Articles at: t-5min (S=-0.2), t-3min (S=+0.8), t-1min (S=+0.6)
    
    S_agg ≈ 0.1 × (-0.2) + 0.27 × (+0.8) + 0.73 × (+0.6)
          ≈ -0.02 + 0.216 + 0.438
          ≈ +0.634 (bullish)

Confidence Weighting:
    S_weighted = S_agg × avg_confidence
    
    Low confidence → downweight signal
    High confidence → upweight signal
"""

# ============================================================================
# 9. PROBABILITY CALIBRATION
# ============================================================================

"""
BRIER SCORE: ACCURACY OF PROBABILISTIC PREDICTIONS

Definition:
    BS = (1/N) Σ_{i=1}^{N} (p_i - y_i)²
    
    where:
    - p_i = predicted probability of class 1
    - y_i = actual class (0 or 1)
    - N = number of predictions

Interpretation:
    - Range: [0, 1], lower is better
    - 0: Perfect predictions
    - 1: Completely wrong
    - 0.25: Random guessing (binary balanced)
    - 0.5: Predicting always 0.5

Examples:
    Prediction: p=0.9, Actual: y=1  →  (0.9-1)² = 0.01 (good)
    Prediction: p=0.9, Actual: y=0  →  (0.9-0)² = 0.81 (bad)
    Prediction: p=0.6, Actual: y=1  →  (0.6-1)² = 0.16 (okay)

BRIER SCORE DECOMPOSITION

BS = Calibration + Refinement - Uncertainty

Calibration (overconfidence):
    Cal = (1/M) Σ_{m=1}^{M} (p_m - acc_m)² × n_m / N
    
    where M = number of bins, p_m = mean predicted prob in bin m
    acc_m = fraction of positives in bin m
    
    Interpretation:
    - Measures if predicted = observed frequencies
    - Cal = 0: Perfect calibration
    - Cal > 0: Model is miscalibrated

Refinement (discrimination):
    Ref = (1/N) Σ p_i(1 - p_i)
    
    Interpretation:
    - Measures spread of predictions
    - Ref = 0.25: All predictions 0.5 (no discrimination)
    - Ref → 0: Predictions at extremes [0 or 1] (high discrimination)

Uncertainty (base rate):
    Unc = p̄(1 - p̄)
    
    where p̄ = overall frequency of class 1
    
    Interpretation:
    - Inherent difficulty of problem
    - p̄ = 0.5: Maximum uncertainty
    - p̄ → 0 or 1: Easier problem

ISOTONIC REGRESSION CALIBRATION

Problem: Map predicted probabilities to empirical frequencies

Solution: Minimize
    min Σ w_i(y_i - ŷ_i)²
    subject to: y_1̂ ≤ y_2̂ ≤ ... ≤ y_n̂
    
    Monotonicity constraint ensures:
    Higher predicted prob → Higher empirical frequency

Algorithm:
    1. Bin predictions (10 bins: 0-0.1, 0.1-0.2, ..., 0.9-1.0)
    2. Calculate empirical frequency in each bin
    3. Fit monotonic function via isotonic regression
    4. Apply learned mapping to new predictions

Properties:
    - Non-parametric (no distributional assumptions)
    - Flexible (can fit complex relationships)
    - Requires validation set with ~200+ samples

PLATT SCALING (Alternative)

Assumes logistic functional form:
    p_calibrated = 1 / (1 + exp(-(A·p + B)))
    
    where A, B estimated via logistic regression

Advantages:
    - Parametric (only 2 parameters)
    - Requires less data (~100 samples)
    - Computationally efficient
    
Disadvantages:
    - Assumes logistic form (may not fit well)
    - Less flexible than isotonic

Usage:
    Use isotonic if plenty of calibration data
    Use Platt if limited data or simpler model preferred
"""

# ============================================================================
# 10. SUMMARY: MATHEMATICAL FLOW
# ============================================================================

"""
COMPLETE PREDICTION FLOW:

Input Data:
    OHLCV prices, futures prices, news headlines, macro events
                          ↓
Feature Engineering:
    Gap Analysis → Gap_normalized, mean_reversion_prob
    Futures Lead-Lag → fair_value, fv_deviation, lead_lag_signal
    Technical Indicators → sma_20/50/200, rsi_14, atr_14, vol_regime
    Sentiment → S_composite ∈ [-1, 1]
                          ↓
Individual Models:
    ARIMA(1,1,1) → P_ARIMA ∈ [0,1]
    EGARCH(1,1,1) → P_EGARCH ∈ [0,1]
    LSTM-GRU → P_LSTM ∈ [0,1]
    Sentiment → P_Sentiment ∈ [0,1]
    Macro → P_Macro ∈ [0,1]
                          ↓
Ensemble Combination:
    P_raw = 0.15×P_ARIMA + 0.10×P_EGARCH + 0.50×P_LSTM 
          + 0.15×P_Sentiment + 0.10×P_Macro
                          ↓
Probability Calibration:
    P_calibrated = IsotonicRegression(P_raw)
    
    Ensures: P_calibrated matches empirical frequencies
                          ↓
Output:
    Prediction: 1 if P_calibrated > 0.5 else 0
    Confidence: |P_calibrated - 0.5| × 2
    
    Ready for prediction markets (Kalshi, Polymarket)

Evaluation Metrics:
    Brier Score: BS = (1/N)Σ(p_i - y_i)²
    ECE: Expected Calibration Error
    AUC-ROC: Discrimination ability
    Accuracy, Precision, Recall, F1-Score
"""

# ============================================================================
# KEY FORMULAS QUICK REFERENCE
# ============================================================================

formulas_quick_reference = {
    "Gap Analysis": {
        "Gap %": "Gap_t = (Open_t - Close_{t-1}) / Close_{t-1}",
        "Z-score": "Z = (Gap_t - μ) / σ",
        "Significant": "|Z| > 2σ indicates significant gap",
    },
    "Fair Value": {
        "FV": "FV_t = Spot_t + β(Futures_t - Spot_t) + Drift",
        "β estimation": "β = Cov(r_futures, r_spot) / Var(r_spot)",
        "Deviation": "σ_FV = (FV_t - Spot_t) / Spot_t",
    },
    "ARIMA": {
        "Model": "Δy_t = c + Σφᵢ·Δy_{t-i} + Σθⱼ·ε_{t-j}",
        "System": "ARIMA(1,1,1) - 1 AR, 1 difference, 1 MA",
    },
    "EGARCH": {
        "Volatility": "log(σ²_t) = ω + α|ε_{t-1}/σ_{t-1}| + γ(ε_{t-1}/σ_{t-1}) + βlog(σ²_{t-1})",
        "Leverage": "γ < 0 captures negative shocks have larger impact",
    },
    "Ensemble": {
        "Weighted": "P_ens = 0.15P_ARIMA + 0.10P_EGARCH + 0.50P_LSTM + 0.15P_Sent + 0.10P_Macro",
        "Constraint": "Σweights = 1.0",
    },
    "Calibration": {
        "Brier": "BS = (1/N)Σ(p_i - y_i)²",
        "ECE": "ECE = ΣP(confidence)·|confidence - accuracy|",
        "Isotonic": "min Σ(y_i - ŷ_i)² subject to y_i monotonic",
    },
}

print("Mathematical Framework Loaded. See formulas_quick_reference dict for quick access.")
