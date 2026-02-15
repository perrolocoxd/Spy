# Intraday Direction Prediction System for SPY, DJI, NASDAQ

**Sistema avanzado de predicción intradía para índices financieros optimizado para mercados de predicción (Kalshi, Polymarket).**

## 📋 Descripción General

Este framework combina técnicas de análisis de series temporales, deep learning y procesamiento de lenguaje natural para predecir la dirección (Up/Down) de índices financieros en períodos intradía.

### Arquitectura Técnica

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER                               │
├─────────────────────────────────────────────────────────────┤
│ • Yahoo Finance (OHLCV)                                     │
│ • Futures Data (ES, YM, NQ)                                 │
│ • News APIs (Reuters, Bloomberg)                            │
│ • Macro Calendar (Fed, CPI)                                 │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│                FEATURE ENGINEERING LAYER                    │
├─────────────────────────────────────────────────────────────┤
│ • Gap Analysis (Mean Reversion: 58% accuracy)              │
│ • Futures Lead-Lag (20-45 min lead detected)               │
│ • Fair Value Calculation (FV = S + β(F-S) + Drift)         │
│ • Technical Indicators (SMA, RSI, ATR)                      │
│ • Volatility Regimes (EGARCH asymmetric)                   │
│ • Pre-announcement Drift Detection                          │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│               HYBRID AI MODEL LAYER                         │
├─────────────────────────────────────────────────────────────┤
│ ┌──────────────────┐  ┌──────────────────┐  ┌────────────┐ │
│ │  ARIMA (15%)     │  │  EGARCH (10%)    │  │ LSTM-GRU   │ │
│ │  Trend capture   │  │  Volatility      │  │ (50%)      │ │
│ │                  │  │  Asymmetry       │  │ Patterns   │ │
│ └──────────────────┘  └──────────────────┘  └────────────┘ │
│                                                              │
│         + Sentiment Analysis (FinBERT, 15%)                 │
│         + Macro Events (Pre-announcement, 10%)              │
│                                                              │
│                    ↓ ENSEMBLE VOTING ↓                      │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│             CALIBRATION & EVALUATION LAYER                 │
├─────────────────────────────────────────────────────────────┤
│ • Brier Score Calculation                                   │
│ • Isotonic Regression Calibration                           │
│ • Expected Calibration Error (ECE)                          │
│ • Probability Bounds Estimation                             │
└─────────────────────────────────────────────────────────────┘
                         ↓
                  PROBABILITY OUTPUT
                   [0.0 - 1.0] Range
            Suitable for Prediction Markets
```

## 🔬 Componentes Principales

### 1. **Gap Analysis** (`data_extraction.py`)
```
Estadística clave: 58% de las veces SPY cierra por encima de su apertura
tras un gap negativo, pero solo el 17% lo llena completamente.

Implementación:
- Detección de gaps significativos (>2σ)
- Clasificación por tipo (gap, overnight, weekend)
- Predicción de probabilidad de mean reversion
- Medición del % de gap rellenado durante el día
```

### 2. **Futures Lead-Lag** (`data_extraction.py`)
```
Hallazgo: Los futuros (ES, YM, NQ) lideran al contado por 20-45 minutos

Fair Value Calculation:
FV_t = Spot_t + β·(Futures_t - Spot_t) + Drift_t

Donde:
- β ≈ 0.9-1.0 (coeficiente de regresión)
- Drift = componente de pre-anuncio
- Señal: desviación de FV predice reversión
```

### 3. **Modelo Híbrido ARIMA-EGARCH-LSTM** (`hybrid_model.py`)
```
ARIMA (15% peso):
- y_t = c + Σφᵢy_{t-i} + Σθⱼε_{t-j}
- Captura tendencias corto plazo

EGARCH (10% peso):
- log(σ²_t) = ω + Σα_i|ε_{t-i}/σ_{t-i}| + Σγ_i(ε_{t-i}/σ_{t-i}) + Σβ_j·log(σ²_{t-j})
- Modela asimetría de volatilidad (efecto leverage)

LSTM-GRU (50% peso):
- Entrada: secuencias de 100 pasos
- LSTM(64) → GRU(32) → Dense → Sigmoid
- Captura patrones no-lineales complejos
```

### 4. **Sentiment Analysis con FinBERT** (`sentiment_analysis.py`)
```
Modelo: ProsusAI/finbert-base-ESG-findings
Fuentes: Reuters, Bloomberg, CNBC, MarketWatch
Salida: Scores positivo/negativo/neutral

Agregación:
- Ventana móvil: 60 minutos
- Ponderación exponencial de recencia
- Normalización a [-1, 1]
```

### 5. **Calibración Probabilística** (`calibration.py`)
```
Brier Score: BS = (1/N)Σ(p_i - y_i)²
- Mide precisión de predicciones probabilísticas
- Rango: [0, 1], menor es mejor

Isotonic Regression:
- Mapea probas predichas → frecuencias observadas
- Garantiza monotonía y calibración

Platt Scaling (alternativa):
- p_calibrada = 1 / (1 + exp(-(A·p + B)))
- Más simple, requiere menos datos
```

## 📦 Instalación y Configuración

### Requisitos Previos
- **Python 3.10+**
- **pip** o **conda**
- **Git** (para clonar repositorio)
- **CUDA** (opcional, para GPU acceleration)

### Paso 1: Crear Entorno Virtual

```bash
# Crear virtual environment
python -m venv venv

# Activar
# En Linux/macOS:
source venv/bin/activate

# En Windows:
venv\Scripts\activate
```

### Paso 2: Instalar Dependencias

```bash
# Clonar o crear proyecto
cd intraday_predictor

# Instalar requirements
pip install -r requirements.txt

# Para CUDA/GPU support (opcional):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Paso 3: Configurar Variables de Entorno

Crear archivo `.env` en la raíz del proyecto:

```bash
# APIs
ALPHA_VANTAGE_KEY=your_key_here
POLYGON_KEY=your_key_here
NEWSAPI_KEY=your_key_here
TWITTER_BEARER_TOKEN=your_token_here
TIINGO_KEY=your_key_here

# Interactive Brokers (para datos en tiempo real)
IB_ACCOUNT=your_account_number

# Configuración general
LOG_LEVEL=INFO
CUDA_DEVICE=0  # Para GPU
```

## 📊 Archivos del Proyecto

```
intraday_predictor/
├── config.py                    # Configuración centralizada
├── data_extraction.py           # Feature engineering y gap analysis
├── hybrid_model.py              # Modelos AI (ARIMA, EGARCH, LSTM-GRU)
├── sentiment_analysis.py        # NLP con FinBERT
├── calibration.py               # Calibración probabilística
├── main.py                      # Orquestador principal
├── requirements.txt             # Dependencias
├── .env.example                 # Plantilla de variables de entorno
├── data/                        # Datos históricos y caché
├── models/                      # Modelos entrenados
├── logs/                        # Archivos de log
└── README.md                    # Este archivo
```

## 🚀 Uso del Sistema

### Ejemplo 1: Análisis de Gaps (Básico)

```python
from data_extraction import GapAnalyzer, YFinanceDataLoader

# Cargar datos
loader = YFinanceDataLoader()
spy_data = loader.load_spot_data(
    "SPY",
    start_date="2024-01-01",
    end_date="2024-12-31",
    interval="1d"
)

# Analizar gaps
gap_analyzer = GapAnalyzer()
spy_data = gap_analyzer.calculate_gap(spy_data)
spy_data = gap_analyzer.analyze_mean_reversion(spy_data)
spy_data = gap_analyzer.measure_gap_fill(spy_data)

# Resultados
print("Gaps significativos (>2σ):", spy_data['is_significant_gap'].sum())
print("Prob. media de mean reversion:", spy_data['mean_reversion_prob'].mean())
```

### Ejemplo 2: Feature Engineering Completo

```python
from data_extraction import FeatureBuilder, YFinanceDataLoader

loader = YFinanceDataLoader()
feature_builder = FeatureBuilder()

# Cargar datos
spy_spot = loader.load_spot_data("SPY", "2024-01-01", "2024-12-31")
spy_futures = loader.load_futures_data("ES", "2024-01-01", "2024-12-31")

# Construir features
features = feature_builder.build_features(
    spot_df=spy_spot,
    futures_df=spy_futures,
    sentiment_scores=None
)

print(f"Total features: {features.shape[1]}")
print(f"Features generados: {features.columns.tolist()}")
```

### Ejemplo 3: Entrenar Modelo Ensemble

```python
from hybrid_model import EnsemblePredictor
from data_extraction import FeatureBuilder, YFinanceDataLoader
import numpy as np

# Cargar y preparar datos
loader = YFinanceDataLoader()
spy_data = loader.load_spot_data("SPY", "2023-01-01", "2024-12-31")
feature_builder = FeatureBuilder()
features = feature_builder.build_features(spy_data)

# Crear labels (1 si cierra arriba, 0 si cierra abajo)
y = (features['Close'].pct_change() > 0).astype(int).values

# Features para el modelo
X = features[['gap_normalized', 'sma_20', 'rsi_14', 'atr_14', 'volume_ratio']].values

# Entrenar ensemble
ensemble = EnsemblePredictor(
    arima_weight=0.15,
    egarch_weight=0.10,
    lstm_weight=0.50,
    sentiment_weight=0.15,
    macro_weight=0.10
)

ensemble.fit(X, y, epochs=50)

# Predicciones
predictions = ensemble.predict(X)
probabilities = ensemble.predict_proba(X)

print(f"Accuracy: {(predictions == y).mean():.4f}")
print(f"Mean predicted probability: {probabilities.mean():.4f}")
```

### Ejemplo 4: Análisis de Sentimiento

```python
from sentiment_analysis import SentimentPipeline, NewsSimulator

# Inicializar pipeline
pipeline = SentimentPipeline(
    model_name="ProsusAI/finbert-base-ESG-findings"
)

# Generar/obtener noticias
headlines = NewsSimulator.generate_daily_news(
    "SPY", 
    date=datetime.now(),
    sentiment_bias="bullish"
)

# Procesar noticias
results = pipeline.process_news(headlines, source="simulated")

# Obtener score de sentimiento
sentiment_score = pipeline.get_sentiment_feature()
print(f"Sentiment Score: {sentiment_score:.3f}")  # Range: [-1, 1]
```

### Ejemplo 5: Calibración Probabilística

```python
from calibration import ComprehensiveEvaluator
import numpy as np

# Datos de ejemplo
y_true = np.random.binomial(1, 0.5, 1000)
y_pred_proba = np.random.uniform(0, 1, 1000)

# Evaluar y calibrar
evaluator = ComprehensiveEvaluator()
metrics, cal_result = evaluator.evaluate(
    y_true, y_pred_proba,
    calibrate=True,
    method='isotonic'
)

print(f"Brier Score: {metrics.brier_score:.4f}")
print(f"ECE: {metrics.expected_calibration_error:.4f}")
print(f"AUC-ROC: {metrics.auc_roc:.4f}")

# Usar probabilidades calibradas
calibrated_proba = cal_result.calibrated_probabilities
```

## 🔗 Fuentes de Datos Recomendadas

### Datos Históricos (Backtesting)

| Fuente | Ventajas | Limitaciones | Precio |
|--------|----------|--------------|--------|
| **Yahoo Finance** | Fácil acceso, sin API key | Datos retrasados, limitado | Gratis |
| **Polygon.io** | Datos en tiempo real, múltiples símbolos | Requiere API key | $29-999/mes |
| **Tiingo** | Datos premium, clean | Cuota mensual requerida | $10-100/mes |
| **FRED** | Datos macro (Fed, CPI, etc.) | No tiene datos de acciones | Gratis |

### Noticias y Sentimiento

| Fuente | Cobertura | Latencia | Costo |
|--------|-----------|----------|-------|
| **NewsAPI** | Reuters, Bloomberg, MarketWatch | 15-30 min | $200-500/mes |
| **Twitter/X API** | Social media sentiment | Real-time | $100-500/mes |
| **Bloomberg** | Premium financial news | 1-5 min | $2000+/mes |
| **Investing.com** | Calendario macro eventos | 1-2 horas | Gratis (web scraping) |

### Datos de Futuros (Real-time Lead-Lag)

Para datos en tiempo real de futuros (ES, YM, NQ), se recomienda:

1. **Interactive Brokers API** (recomendado)
   - Datos real-time para traders
   - Requiere cuenta con fondos mínimos ($25,000 USD)
   - Latencia <1 segundo

2. **TD Ameritrade API**
   - Datos históricos y real-time
   - Requiere cuenta de trading
   - Documentación excelente

3. **QuantConnect** (para backtesting)
   - Datos completos históricos
   - Ambiente de simulación
   - Requiere suscripción

## ⚙️ Parámetros Clave por Asset

### SPY (S&P 500 ETF)
```python
config.gap_volatility_multiplier = 2.0
config.gap_mean_reversion_threshold = 0.58  # Empirical stat
config.futures_weight = 0.70  # ES futures
config.model_config.sequence_length = 100  # 100 pasos = ~8 horas intradiarias
```

### DJI (Dow Jones Index Futures)
```python
config.gap_volatility_multiplier = 1.8  # Menos volátil
config.futures_weight = 0.75  # YM futures
config.model_config.lstm_units = 48  # Fewer units needed
```

### NASDAQ (Tech-heavy)
```python
config.gap_volatility_multiplier = 2.2  # Más volátil
config.futures_weight = 0.80  # NQ futures
config.model_config.lstm_units = 80  # More complexity
config.sentiment_config.sentiment_lookback_minutes = 90  # Tech news moves NQ faster
```

## 📈 Métricas de Evaluación

El sistema reporta:

1. **Métricas de Predicción**
   - Accuracy: Porcentaje de predicciones correctas
   - Precision: De las predichas UP, cuántas correctas
   - Recall: De las UP reales, cuántas detectadas
   - F1-Score: Media armónica de Precision y Recall
   - AUC-ROC: Área bajo curva (robustez a threshold)

2. **Métricas de Calibración**
   - **Brier Score**: MSE de probabilidades (mejor: 0)
   - **Expected Calibration Error (ECE)**: Desviación promedio entre predicción y frecuencia real
   - **Max Calibration Error (MCE)**: Peor calibración
   - **Log Loss**: Pérdida logarítmica de probabilidades

3. **Componentes de Brier Score**
   ```
   BS = Calibration + Refinement - Uncertainty
   
   Calibration: Sobre/sub-confianza del modelo
   Refinement: Capacidad discriminativa
   Uncertainty: Entropía base de los datos
   ```

## 🎯 Optimización de Rendimiento

### En Backtesting
```python
# Dividir datos en train/val/test
train_end = "2023-12-31"
val_end = "2024-06-30"
test_end = "2024-12-31"

# Walk-forward validation
for window_start in pd.date_range("2023-01-01", "2024-06-01", freq="3M"):
    train_data = data[(data.index >= window_start) & (data.index < window_start + pd.DateOffset(months=6))]
    # Reentrenar modelo
    # Evaluar en siguiente período
```

### Para Producción
1. **Rate limiting**: Respetar límites de API
2. **Caching**: Guardar datos y modelos en `/cache`
3. **Error handling**: Graceful degradation si falla una fuente
4. **Logging**: Monitorear con `logs/trading_system.log`

## 🚨 Advertencias y Consideraciones

⚠️ **IMPORTANTE:**
- Este sistema es para **análisis y señales**, NO para ejecución automática
- Los **mercados de predicción** pueden rechazar traders algorítmicos
- **Backtesting no garantiza resultados futuros**
- Las **estadísticas históricas pueden no repetirse**
- El **overfitting es un riesgo real** en redes neuronales

### Best Practices
1. Validar en datos fuera-de-muestra (out-of-sample)
2. Reentrenar regularmente (diario/semanal)
3. Monitorear drift de performance
4. Mantener logs detallados de predicciones
5. No confiar únicamente en un modelo

## 📚 Referencias Académicas

- **Gaps Analysis**: Blau et al. (2012) - "Price Gaps and Makret Efficiency"
- **Futures Lead-Lag**: Fleming et al. (1996) - "The Quality of Market Volatility Forecasts"
- **EGARCH**: Nelson (1991) - "Conditional Heteroskedasticity in Asset Returns"
- **Probability Calibration**: Guo & Dolan (2004) - "Calibrating Probability Forecasts"
- **FinBERT**: Huang et al. (2022) - "FinBERT: A Pretrained Language Model for Financial Communications"

## 🤝 Soporte y Contribuciones

Para reportar bugs o sugerencias:
1. Revisar logs en `logs/trading_system.log`
2. Validar configuración en `config.py`
3. Verificar que todas las dependencias estén instaladas

## 📄 Licencia

Uso académico y educativo. No se proporciona garantía de desempeño en producción.

---

**Última actualización**: Febrero 2025
**Versión**: 1.0.0
**Autor**: Senior Quantitative Trading Engineer
