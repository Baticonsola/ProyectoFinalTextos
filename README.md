# 📰 Detección Automática de Noticias Falsas en Español

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14wWwiSwiu-v60SivoCo78cilPdl55q3C?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)
![HuggingFace](https://img.shields.io/badge/Transformers-BETO-yellow.svg)
![UNAM](https://img.shields.io/badge/FI--UNAM-Procesamiento%20de%20Textos-navy.svg)

Proyecto final para la asignatura **Análisis y Procesamiento Inteligente de Textos** (Facultad de Ingeniería, UNAM).  
Este repositorio contiene el código reproducible para la clasificación automática de noticias verdaderas y falsas (*fake news*) en español, comparando representaciones léxicas clásicas, ingeniería de rasgos estilométricos (estudio de ablación completo) y ajuste fino (*fine-tuning*) del modelo *Transformer* monolingüe **BETO**.

---

## 👥 Integrantes del Equipo

* **Ángel Rubén Sánchez Lavárez**
* **Oscar Mario Hernández Hernández**
* **Gabriela Velasco Suárez**

**Profesor:** M. en C. Octavio Augusto Sánchez Velázquez  
**Institución:** Facultad de Ingeniería, Universidad Nacional Autónoma de México (UNAM)

---

## 📊 Resultados Experimentales en Prueba ($n = 188$)

Todos los experimentos se evaluaron sobre el **Spanish Fake News Corpus** ($N = 1\,248$ noticias únicas balanceadas: $624$ reales y $624$ falsas) con una partición estratificada fija (`random_state = 42`: 70% entrenamiento, 15% validación, 15% prueba).

| Modelo / Configuración | Accuracy | Prec. Macro | Rec. Macro | F1 Real (0) | F1 Fake (1) | **F1-Macro** | Entorno |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp. 1:** Multinomial NB (BoW) | 0.7021 | 0.7036 | 0.7021 | 0.7143 | 0.6889 | **0.7016** | CPU (0.016 s) |
| **Exp. 2a:** Regresión Logística (Solo TF-IDF) | **0.7819** | 0.7827 | **0.7819** | **0.7760** | 0.7876 | **0.7818** | CPU (0.619 s) |
| **Exp. 2b:** Regresión Logística (TF-IDF + Estilom.) | 0.7553 | 0.7554 | 0.7553 | 0.7527 | 0.7579 | **0.7553** | CPU (1.293 s) |
| **Exp. 2c:** SVM Lineal (TF-IDF + Estilom.) | **0.7819** | **0.7845** | **0.7819** | 0.7709 | **0.7919** | **0.7814** | CPU (3.623 s) |
| **Exp. 2d:** SVM Lineal (Solo TF-IDF) | **0.7819** | 0.7827 | **0.7819** | **0.7760** | 0.7876 | **0.7818** | CPU |
| **Exp. 2e:** Regresión Logística (Solo Estilometría) | — | — | — | — | — | **0.6755** | CPU |
| **Exp. 3:** BETO Afinado (`bert-base-spanish-wwm-uncased`) | 0.7553 | 0.7572 | 0.7553 | 0.7653 | 0.7444 | **0.7549** | GPU T4 (152.96 s) |

### 💡 Hallazgos principales
* **Mejor balance rendimiento-costo:** Tanto la **Regresión Logística** como el **SVM Lineal con TF-IDF (1-gramas y 2-gramas)** alcanzaron el mayor $\text{F1-macro}$ (`0.7818`), entrenando ~247 veces más rápido que BETO sin requerir GPU.
* **Ablación estilométrica:** Aunque los rasgos tipográficos por sí solos logran `0.6755` de $\text{F1-macro}$ (las notas falsas son más cortas y usan casi $4\times$ más signos de exclamación), su señal es redundante frente a los $n$-gramas de TF-IDF y no mejora los modelos lineales al concatenarse.
* **Desplazamiento temporal del corpus:** Al desglosar el conjunto de prueba según la entrega del corpus, la Regresión Logística alcanza $\text{F1-macro} = 0.8499$ en la versión original de 2018 ($n = 100$), pero desciende a $0.7044$ en la ampliación 2020–2021 ($n = 88$, dominada por noticias de COVID-19).
* **Comportamiento de BETO:** Alcanzó `0.8073` de $\text{F1-macro}$ en validación en la época 3 (`Val Loss: 0.4579 → 0.4285 → 0.4546`), mostrando ligero sobreajuste en prueba (`0.7549`) debido al tamaño moderado del corpus ($873$ notas de entrenamiento) y al truncamiento a $256$ tokens.

---

## 🗂️ Estructura del Repositorio

```text
ProyectoFinalTextos/
├── ProyectoFinalTextos.ipynb   # Cuaderno ejecutable con descarga, ablación y BETO
└── README.md                   # Documentación y resumen de resultados
