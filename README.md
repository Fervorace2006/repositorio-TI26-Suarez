# Predicción de Fallas Industriales mediante Machine Learning

**Universidad del Valle — LI22: Proyecto ML + Exposición**  
**Estudiante:** Johnny Suarez Abasto  
**Escenario asignado:** N.º 14 — Predicción de fallas industriales  
**Dataset:** IndFD-PM-DT (*Industrial Fault Detection - Predictive Maintenance*, Kaggle)

---

## 1. Descripción del proyecto

Este repositorio implementa una solución integral de Machine Learning orientada a la predicción de fallas y optimización del mantenimiento en equipos industriales, combinando tres paradigmas complementarios:

* **Aprendizaje Supervisado (Naive Bayes):** Clasificación de equipos según su probabilidad de presentar fallas a partir de lecturas de temperatura, vibración, presión, desgaste, tasa de utilización y horas de funcionamiento.
* **Aprendizaje No Supervisado (DBSCAN):** Detección de comportamientos atípicos multivariados en sensores sin el uso de etiquetas durante el entrenamiento, para identificar condiciones anormales previas a una falla.
* **Aprendizaje por Refuerzo (Q-Learning):** Simulación de un agente de mantenimiento en un entorno interactivo (`IndustrialMaintenanceEnv`) que decide cuándo continuar operando, inspeccionar o ejecutar mantenimiento preventivo considerando costos operativos y riesgo de falla catastrófica.

---

## 2. Dataset y preprocesamiento

* **Fuente:** Kaggle (`datasetengineer/indfd-pm-dt`)
* **Dimensiones originales:** 43.825 registros horarios (del `2019-01-01` al `2024-01-01`) y 38 columnas (27 numéricas continuas, 10 categóricas/discretas y 1 temporal `Datetime`).
* **Integridad:** 0 valores nulos y 0 filas duplicadas.
* **Transformaciones aplicadas (`02_preprocessing.ipynb`):**
  * Ordenamiento cronológico de la serie temporal por `Datetime`.
  * Ingeniería de características: extracción de `Hour`, `DayOfWeek`, `Month`, creación de `Operating_Hours_Since_Maint` (horas acumuladas desde el último mantenimiento) y la etiqueta binaria `Fault_Binary` (`0 = Sin falla`, `1 = Con falla`).
  * Codificación *One-Hot Encoding* sobre `Operator_Shift_Data` (`Shift_1`, `Shift_2`, `Shift_3`).
  * Estandarización mediante `StandardScaler` sobre las 31 variables numéricas continuas.
  * Exportación de los conjuntos procesados (`indfd_clean_encoded.csv` e `indfd_scaled.csv`, dimensión final `43.825 x 45`) en `data/processed/`.

---

## 3. Estructura del repositorio

```text
repositorio-TI26-Suarez/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── IndFD-PM-DT dataset.csv
│   └── processed/
│       ├── indfd_clean_encoded.csv
│       └── indfd_scaled.csv
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_supervised_model.ipynb
│   ├── 04_unsupervised_model.ipynb
│   ├── 05_reinforcement_learning.ipynb
│   └── 06_model_comparison.ipynb
└── docs/
    ├── informe_final.pdf
    └── presentacion.pdf
```

---

## 4. Resumen de resultados obtenidos

### 4.1 Aprendizaje Supervisado — Gaussian Naive Bayes (`03_supervised_model.ipynb`)
Entrenado con división estratificada 80/20 (35.060 entrenamiento / 8.765 prueba) sobre las 6 variables principales (`Temperature_Readings`, `Vibration_Level`, `Pressure_Data`, `Operating_Hours_Since_Maint`, `Tool_Wear_Rate`, `Machine_Utilization_Rate`).

| Configuración | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multiclase (`Fault_Diagnosis`, 5 clases) | 0.6966 | 0.4853 | 0.6966 | 0.5721 | 0.4947 |
| Binario (`Fault_Binary`, *priors* por defecto) | 0.6967 | 0.6667 | 0.0008 | 0.0015 | 0.4904 |
| Binario (`Fault_Binary`, *priors* balanceados 0.5/0.5) | 0.5597 | 0.2985 | 0.3343 | 0.3154 | 0.4904 |

El desbalance de clases (69.67% sin falla frente a 30.33% con falla) y la baja correlación lineal entre sensores y etiquetas en el dataset sintético hacen que el modelo por defecto priorice la clase mayoritaria; al balancear los *priors*, el *recall* de detección de fallas aumenta de `0.0008` a `0.3343`.

### 4.2 Aprendizaje No Supervisado — DBSCAN (`04_unsupervised_model.ipynb`)
Ejecutado sin etiquetas sobre los 6 sensores estandarizados:

* **Clúster 0 (Operación normal):** 43.765 registros (99.86%).
* **Clúster -1 (Anomalías / ruido):** 60 registros (0.14%), caracterizados por valores extremos de vibración (`+4.08 σ`) y horas acumuladas desde el último mantenimiento (`+2.85 σ`).
* **Silhouette Score (muestra n=10.000):** `0.5525`.
* **Validación *post-hoc*:** La tasa real de fallas en los puntos atípicos (`-1`) alcanza el **36.67%**, superior al **30.33%** del clúster normal (`0`). El 63.33% restante corresponde a anomalías operativas sin falla confirmada, validando que el ruido detectado por DBSCAN actúa como alerta temprana y no como diagnóstico automático.

### 4.3 Aprendizaje por Refuerzo — Q-Learning (`05_reinforcement_learning.ipynb`)
Entorno interactivo `IndustrialMaintenanceEnv` calibrado con estadísticas del dataset (5 estados discretos de degradación y 3 acciones: *Operar*, *Inspeccionar*, *Mantenimiento Preventivo*).

| Estrategia evaluada | Recompensa promedio por episodio | Tasa promedio de fallas |
| :--- | :---: | :---: |
| Agente Aleatorio | -183.785 | 0.730 |
| Política Solo Operar (sin mantenimiento) | -7.300 | 1.000 |
| **Agente Q-Learning (Óptimo)** | **+172.025** | **0.710** |

El agente entrenado con Q-Learning logra maximizar la recompensa acumulada equilibrando el ingreso productivo de operar con el costo del mantenimiento preventivo antes de alcanzar estados críticos de falla.

---

## 5. Requisitos y ejecución

Instalar las dependencias del proyecto:

```bash
pip install -r requirements.txt
```

Ejecutar los notebooks en orden secuencial dentro de `notebooks/`:
1. `01_EDA.ipynb` — Análisis exploratorio de datos.
2. `02_preprocessing.ipynb` — Limpieza, ingeniería de características, codificación y escalado.
3. `03_supervised_model.ipynb` — Entrenamiento y evaluación de Naive Bayes.
4. `04_unsupervised_model.ipynb` — Detección de anomalías con DBSCAN.
5. `05_reinforcement_learning.ipynb` — Simulación y entrenamiento del agente Q-Learning.
6. `06_model_comparison.ipynb` — Comparación integral y arquitectura de mantenimiento predictivo.
