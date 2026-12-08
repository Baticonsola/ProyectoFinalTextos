# ProyectoFinalTextos
Proyecto Final de la Materia de Analisis y procesamiento de textos
# 📰 Detector Automático de Noticias Falsas en Español

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Baticonsola/ProyectoFinalTextos/blob/main/ProyectoFinalTextos.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)
![HuggingFace](https://img.shields.io/badge/Transformers-BETO-yellow.svg)
![UNAM](https://img.shields.io/badge/FI--UNAM-Procesamiento%20de%20Textos-navy.svg)

Proyecto final para la asignatura **Análisis y Procesamiento Inteligente de Textos** (Facultad de Ingeniería, UNAM).  
Este repositorio contiene el pipeline reproducible para la clasificación automática de noticias verdaderas y falsas (*fake news*) en español, comparando representaciones léxicas clásicas, ingeniería de rasgos estilométricos (estudio de ablación) y ajuste fino (*fine-tuning*) de un modelo *Transformer* monolingüe (**BETO**).

---

## 👥 Integrantes del Equipo

* **Ángel Rubén Sánchez Lavárez**
* **Oscar Mario Hernández Hernández**
* **Gabriela Velasco Suárez**

**Profesor:** M. en C. Octavio Augusto Sánchez Velázquez  
**Institución:** Facultad de Ingeniería, Universidad Nacional Autónoma de México (UNAM)

---

## 📊 Resumen de Resultados Experimentales

Todos los experimentos se evaluaron sobre el corpus depurado **Spanish Fake News Corpus** ($N = 1\,248$ noticias únicas balanceadas: $624$ reales y $624$ falsas) utilizando una partición estratificada fija (`random_state = 42`: 70% entrenamiento, 15% validación, 15% prueba).

| Modelo / Configuración | Accuracy | Precisión Macro | Recall Macro | F1 Real (0) | F1 Fake (1) | **F1-Macro** | Tiempo Entrenamiento |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp. 1:** Multinomial Naive Bayes (BoW) | 0.7021 | 0.7036 | 0.7021 | 0.7143 | 0.6889 | **0.7016** | 0.0164 s (CPU) |
| **Exp. 2a:** Regresión Logística (Solo TF-IDF) | **0.7819** | 0.7827 | **0.7819** | **0.7760** | 0.7876 | **0.7818** | 0.6194 s (CPU) |
| **Exp. 2b:** Regresión Logística (TF-IDF + Estilometría) | 0.7553 | 0.7554 | 0.7553 | 0.7527 | 0.7579 | **0.7553** | 1.2925 s (CPU) |
| **Exp. 2c:** SVM Lineal (TF-IDF + Estilometría) | **0.7819** | **0.7845** | **0.7819** | 0.7709 | **0.7919** | **0.7814** | 3.6231 s (CPU) |
| **Exp. 3:** BETO Afinado (`bert-base-spanish-wwm-uncased`) | 0.7553 | 0.7572 | 0.7553 | 0.7653 | 0.7444 | **0.7549** | 152.96 s (GPU T4) |

### 💡 Hallazgos principales
* **Mejor balance rendimiento-costo:** La **Regresión Logística con TF-IDF (1-gramas y 2-gramas)** alcanzó el mayor $\text{F1-macro}$ (`0.7818`), siendo ~247 veces más rápida de entrenar que BETO sin requerir GPU.
* **Estudio de ablación estilométrica:** Agregar rasgos tipográficos superficiales (longitud, mayúsculas, signos de exclamación/interrogación y dígitos) no incrementó el desempeño global, confirmando que las noticias falsas del corpus imitan el formato ortográfico formal de la prensa tradicional.
* **Comportamiento de BETO:** Aunque alcanzó `0.8073` de $\text{F1-macro}$ en validación, mostró ligero sobreajuste en prueba (`0.7549`) debido a la cardinalidad moderada del corpus ($873$ instancias de entrenamiento) y al truncamiento a $256$ tokens.

---

## 🗂️ Estructura del Repositorio

```text
├── Proyecto_FakeNews_FI_UNAM.ipynb   # Notebook completo con descarga, limpieza, ablación y BETO
├── README.md                         # Documentación del proyecto
└── requirements.txt                  # Dependencias de Python para ejecución local
