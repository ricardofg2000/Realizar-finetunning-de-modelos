# Informe Técnico: Fine-Tuning de DistilBERT para Clasificación de Rendimiento Académico

**Práctica de NLP — Fine-Tuning con Transformers**
**Autor:** Ricardo Fernández
**Fecha:** Marzo 2026

---

## Índice

1. [Introducción y objetivos](#1-introducción-y-objetivos)
2. [Estructura del proyecto](#2-estructura-del-proyecto)
3. [Selección y justificación de datasets](#3-selección-y-justificación-de-datasets)
4. [Preprocesado y tokenización](#4-preprocesado-y-tokenización)
5. [Diseño experimental: hiperparámetros y variables controladas](#5-diseño-experimental-hiperparámetros-y-variables-controladas)
6. [Resultados por dataset](#6-resultados-por-dataset)
7. [Comparativa global de mejores modelos](#7-comparativa-global-de-mejores-modelos)
8. [Análisis de pérdida y visualizaciones](#8-análisis-de-pérdida-y-visualizaciones)
9. [Matrices de confusión: diagnóstico por clase](#9-matrices-de-confusión-diagnóstico-por-clase)
10. [Análisis del impacto del tamaño, desequilibrio y generalización](#10-análisis-del-impacto-del-tamaño-desequilibrio-y-generalización)
11. [Conclusiones técnicas y reflexión crítica](#11-conclusiones-técnicas-y-reflexión-crítica)

---

## 1. Introducción y objetivos

Este informe documenta el proceso completo de fine-tuning del modelo preentrenado **DistilBERT** (`distilbert-base-uncased`) para la tarea de **clasificación multiclase de rendimiento académico** usando tres datasets distintos de Hugging Face.

El objetivo principal es demostrar que un modelo de lenguaje preentrenado puede adaptarse eficazmente a dominios especializados mediante fine-tuning, y que la calidad de los datos tiene más impacto en el rendimiento final que la elección de hiperparámetros, dentro de los rangos razonables explorados.

**Objetivos específicos:**

- Evaluar el rendimiento de DistilBERT sobre 3 datasets bien diferenciados en tamaño, distribución y estructura.
- Realizar búsqueda sistemática de hiperparámetros sobre 16 combinaciones por dataset (48 modelos entrenados en total).
- Comparar el impacto del tamaño de muestra, el desequilibrio de clases y la señal predictiva sobre el rendimiento final.
- Seleccionar el mejor modelo por dataset y justificar la elección con métricas cuantitativas.
- Analizar los fallos del modelo mediante matrices de confusión y proponer mejoras concretas.

---

## 2. Estructura del proyecto

El proyecto sigue una organización modular en cuatro capas claramente separadas: datos, modelos, cuadernos de análisis y reportes. Esta estructura facilita la reproducibilidad y la trazabilidad completa desde la descarga de datos hasta los resultados finales.

```
proyecto/
│
├── data/                                        # Datos crudos y tokenizados por dataset
│   ├── student_performance_larsen0966/
│   │   ├── raw/                                 # Dataset original descargado de HuggingFace
│   │   └── tokenized/                           # Dataset tokenizado y guardado con save_to_disk()
│   ├── students_performance_rabieelkharoua/
│   │   ├── raw/
│   │   └── tokenized/
│   └── students_performance_spscientist/
│       ├── raw/
│       └── tokenized/
│
├── models/                                      # Modelos entrenados por dataset y combinación
│   ├── student_performance_larsen0966/
│   │   ├── lr2e-05_bs16_ep3_wd0.0/              # Un directorio por cada combinación de hiperparámetros
│   │   ├── lr2e-05_bs16_ep3_wd0.01/
│   │   └── ...                                  # 16 combinaciones × 3 datasets = 48 modelos
│   ├── students_performance_rabieelkharoua/
│   └── students_performance_spscientist/
│
├── notebooks/                                   # Cuadernos Jupyter ordenados por etapa
│   ├── 01_descarga_datasets.ipynb               # Descarga y exploración inicial de los 3 datasets
│   ├── 02_preprocesado.ipynb                    # Normalización, textualización y tokenización
│   ├── 03_fine_tuning_entrenamiento.ipynb       # Búsqueda en rejilla de hiperparámetros (48 modelos)
│   └── 04_evaluacion.ipynb                      # Evaluación, comparativas, gráficas y matrices
│
└── reports/
    └── evaluacion/                              # CSVs y JSONs generados automáticamente
        ├── evaluacion_student_performance_larsen0966.csv
        ├── evaluacion_student_performance_larsen0966.json
        ├── evaluacion_students_performance_rabieelkharoua.csv
        ├── evaluacion_students_performance_rabieelkharoua.json
        ├── evaluacion_students_performance_spscientist.csv
        ├── evaluacion_students_performance_spscientist.json
        ├── comparativa_mejores_modelos_por_dataset.csv
        ├── comparativa_enriquecida_investigacion.csv
        ├── analisis_tamano_balance_datasets.json
        └── analisis_estabilidad_generalizacion.csv
```

### 2.1 Decisiones de diseño de la estructura

**Separación `raw/` vs `tokenized/`:** Los datos originales se conservan intactos en `raw/` y la versión procesada se guarda aparte en `tokenized/`. Esto permite reprocesar con diferentes configuraciones de tokenización sin perder los datos de origen y facilita la auditoría del preprocesado.

**Un directorio por combinación en `models/`:** Cada modelo entrenado se guarda en una carpeta con nombre descriptivo que codifica todos sus hiperparámetros (`lr2e-05_bs16_ep3_wd0.0`). Este convenio de nomenclatura permite identificar la configuración del modelo sin consultar metadatos adicionales, y es parseado automáticamente por los scripts de evaluación mediante expresión regular (`^lr.+_bs.+_ep.+_wd.+$`).

**Cuadernos numerados y autocontenidos:** El flujo secuencial `01 → 02 → 03 → 04` refleja el pipeline completo. Cada cuaderno es independiente en la medida de lo posible: detecta rutas automáticamente (`data/`, `models/`) y puede cargarse desde la raíz del proyecto o desde la subcarpeta `notebooks/`.

**Reportes en CSV y JSON:** Todos los resultados numéricos se exportan en formatos legibles por máquina. Los CSV permiten inspección directa y carga con pandas; los JSON preservan tipos y facilitan la integración con otras herramientas. Los archivos `_errores.json` registran cualquier fallo durante la evaluación (modelos corruptos, incompatibilidades de versión) para facilitar la depuración.

---

## 3. Selección y justificación de datasets

Se seleccionaron tres datasets públicos de Hugging Face, todos relacionados con rendimiento académico pero con características estructurales marcadamente distintas. Esta diferenciación es necesaria para evaluar la robustez del pipeline de fine-tuning en condiciones variadas.

### 3.1 students_performance_rabieelkharoua

| Propiedad | Valor |
|---|---|
| Autor | rabieelkharoua |
| Tarea | Clasificación multiclase (3 clases: Low, Medium, High) |
| Tamaño total | ~2.392 registros |
| Split validación (20%) | 479 muestras |
| Distribución clases (val) | Low: 264 (55.1%), Medium: 156 (32.6%), High: 59 (12.3%) |
| F1 mejor modelo | **0.839402** |

**Justificación de elección:** Dataset grande con etiquetado de calidad y señal predictiva clara. Su tamaño proporciona estimaciones de métricas estables.

---

### 3.2 students_performance_spscientist

| Propiedad | Valor |
|---|---|
| Autor | spscientist |
| Tarea | Clasificación multiclase (3 clases: Low, Medium, High) |
| Tamaño total | ~1.000 registros |
| Split validación (20%) | 200 muestras |
| Distribución clases (val) | Low: 52 (26.0%), Medium: 105 (52.5%), High: 43 (21.5%) |
| F1 mejor modelo | **0.433457** |

**Justificación de elección:** Dataset de tamaño medio con menor desequilibrio formal pero rendimiento claramente inferior. Su inclusión es clave porque permite contrastar el efecto de la **calidad de señal predictiva** frente al desequilibrio. El bajo F1 obtenido a pesar de tener menor desequilibrio que el primer dataset revela que el problema es la separabilidad de las clases, no la distribución.

---

### 3.3 student_performance_larsen0966

| Propiedad | Valor |
|---|---|
| Autor | larsen0966 |
| Tarea | Clasificación multiclase (3 clases: Low, Medium, High) |
| Tamaño total | ~650 registros |
| Split validación (20%) | 130 muestras |
| Distribución clases (val) | Low: 39 (30.0%), Medium: 74 (56.9%), High: 17 (13.1%) |
| F1 mejor modelo | **0.883358** |

**Justificación de elección:** Dataset pequeño (el menor de los tres) que obtiene el mejor rendimiento global. Es el caso más interesante: demuestra que con señal predictiva de alta calidad es posible superar datasets más grandes. Proporciona el caso de estudio más claro del impacto de la calidad de datos frente a la cantidad.

---

### 3.4 Comparativa de características estructurales

| Dataset | n_val  | Señal predictiva | F1 final |
|---|---|---|---|
| rabieelkharoua | 479 | Alta | 0.839 |
| spscientist | 200 | Baja | 0.433 |
| larsen0966 | 130 | Muy alta | 0.883 |

La diversidad de estos tres datasets (tamaño grande/medio/pequeño, desequilibrio alto/bajo/alto, rendimiento alto/bajo/muy alto) permite analizar de forma independiente el efecto de cada variable estructural sobre el rendimiento del modelo.

---

## 4. Preprocesado y tokenización

El proceso de preprocesado fue idéntico para los tres datasets, asegurando comparabilidad:

1. **Unificación del campo de texto:** concatenación de columnas relevantes en un único campo `text` por fila.
![Unificacion_texto](imagenes_readme/UnificacionTexto.png)

2. **Normalización de etiquetas:** mapeo a enteros (0=Low, 1=Medium, 2=High) mediante `ClassLabel` de HuggingFace Datasets.
![NormalizacionEtiquetas](imagenes_readme/NormalizacionEtiquetas.png)

3. **Tokenización** con `AutoTokenizer.from_pretrained('distilbert-base-uncased')`:
   - `max_length=128` (suficiente para registros tabulares textualizados)
   - `truncation=True`, `padding='max_length'`
![Tokenizacion](imagenes_readme/Tokenizacion.png)
4. **Split reproducible:** `train_test_split(test_size=0.2, seed=42)` — mismo split para entrenamiento y evaluación.
5. **Guardado en disco** con `save_to_disk()` bajo `data/<dataset>/tokenized/`.

El uso de `seed=42` garantiza que todos los modelos de un mismo dataset se evalúan sobre exactamente el mismo conjunto de validación, haciendo comparables los resultados.

---

## 5. Diseño experimental: hiperparámetros y variables controladas

### 5.1 Espacio de búsqueda

Se entrenaron **16 combinaciones de hiperparámetros** por dataset (48 modelos en total), mediante búsqueda en rejilla completa:

| Hiperparámetro | Valores explorados |
|---|---|
| Learning rate | `2e-5`, `3e-5` |
| Batch size | `16`, `32` |
| Epochs | `3`, `4` |
| Weight decay | `0.0`, `0.01` |

**Justificación de los rangos:**

- **Learning rate (2e-5 / 3e-5):** Rango estándar para fine-tuning de transformers. Tasas más bajas (< 1e-5) convergen muy lento; tasas más altas (> 5e-5) producen degradación catastrófica del preentrenamiento.
- **Batch size (16 / 32):** Lotes pequeños dan actualizaciones más frecuentes pero con mayor ruido; lotes grandes estabilizan el gradiente pero requieren más memoria.
- **Epochs (3 / 4):** Fine-tuning eficaz generalmente converge en 2-5 épocas. Más épocas aumentan el riesgo de sobreajuste sobre el conjunto de entrenamiento pequeño.
- **Weight decay (0.0 / 0.01):** Regularización L2 suave. Se incluye para evaluar si la regularización adicional mejora la generalización en los tres contextos.

![Entrenamiento](imagenes_readme/Entrenamiento.png)


### 5.2 Variables controladas

Para garantizar la validez de la comparación, se fijaron los siguientes elementos:

- **Modelo base:** `distilbert-base-uncased` en todos los casos.
- **Split de datos:** mismo `seed=42` y `test_size=0.2` para los tres datasets.
- **Métrica de selección:** F1 weighted como métrica principal; accuracy como criterio de desempate.
- **Evaluación:** `trainer.predict()` sobre el split de validación fijo (no se usa evaluate() con callbacks).
- **Infraestructura:** misma máquina y versión de librerías en todos los experimentos.

**Nota:** Para evitar tener que entrenar todos los modelos si se paró en algún momento a mitad por falta de tiempo o lo que sea esta implementado que lea los modelos ya entrenados y se salte este entrenamiento
![Nota0](imagenes_readme/Nota0.png)
![Nota1](imagenes_readme/Nota1.png)

### 5.3 Métrica principal: F1 weighted

Se escoge F1 weighted (en lugar de accuracy) como métrica principal porque:

- El problema es multiclase con posible desequilibrio de clases.
- F1 weighted pondera la contribución de cada clase por su frecuencia, equilibrando precision y recall.
- Accuracy puede ser engañosa: un clasificador que predice siempre la clase mayoritaria puede alcanzar accuracy elevada sin aprender nada útil.

---

## 6. Resultados por dataset

### 6.1 Dataset: students_performance_rabieelkharoua

**Resumen de las 16 combinaciones:**

![metricas1](imagenes_readme/metricas1.png)


**Mejor modelo:** `lr2e-05_bs32_ep3_wd0.0`
- F1: **0.839402** | Accuracy: **0.837161** | Precision: **0.848416** | Recall: **0.837161** | Loss: **0.368774**

**Análisis de resultados:**

- Rango de F1 entre las 16 combinaciones: **0.818 – 0.839** (rango de 0.021). Variabilidad baja → el modelo es relativamente estable en este dataset.
- f1_std = **0.006**: las configuraciones producen resultados consistentes, lo que indica que la señal predictiva es suficientemente rica para que el modelo aprenda sin depender críticamente de los hiperparámetros.
- Las mejores configuraciones se concentran con **lr=2e-05**, sugiriendo que una tasa más conservadora estabiliza mejor el fine-tuning en este dataset de mayor tamaño.
- 3 épocas son suficientes: aumentar a 4 no produce mejora consistente en F1.
- weight_decay=0.0 domina en el top del ranking: la regularización adicional no fue necesaria, probablemente por el tamaño adecuado del conjunto de entrenamiento.

---

### 6.2 Dataset: students_performance_spscientist

**Resumen de las 16 combinaciones:**

![metricas2](imagenes_readme/metricas2.png)


**Mejor modelo:** `lr3e-05_bs16_ep4_wd0.0`
- F1: **0.433457** | Accuracy: **0.525000** | Precision: **0.399008** | Recall: **0.525000** | Loss: **0.999425**

**Análisis de resultados:**

- Rango de F1: **0.361 – 0.433** (rango de 0.072). Mayor variabilidad relativa que el dataset 1.
- f1_std = **0.026**: el modelo es más sensible a los hiperparámetros, señal de señal predictiva más débil.
- El eval_loss ronda **1.0** en todas las configuraciones: el modelo no converge bien probabilísticamente. Un loss cercano a log(3) ≈ 1.099 correspondería a predicción aleatoria entre 3 clases, lo que confirma aprendizaje limitado.
- Accuracy moderada (52.5%) se explica por el sesgo hacia la clase Medium: al predecir casi siempre Medium, el modelo acierta la mitad de las veces por inercia estadística.
- La discrepancia entre accuracy (0.525) y F1 (0.433) es la evidencia más clara de que el modelo no ha aprendido a discriminar clases minoritarias.

**Diagnóstico:** El bajo rendimiento no es atribuible a los hiperparámetros sino a la baja calidad de señal del dataset. Las features disponibles no son suficientemente discriminativas para separar las tres clases usando representaciones textuales de DistilBERT.

---

### 6.3 Dataset: student_performance_larsen0966

**Resumen de las 16 combinaciones:**

![metricas3](imagenes_readme/metricas3.png)


**Mejor modelo:** `lr2e-05_bs16_ep3_wd0.0` (seleccionado entre empates por menor eval_loss)
- F1: **0.883358** | Accuracy: **0.884615** | Precision: **0.886156** | Recall: **0.884615** | Loss: **0.373870**

**Análisis de resultados:**

- Rango de F1: **0.751 – 0.883** (rango de 0.132). Alta variabilidad total, pero el bloque superior es muy estable.
- Un grupo de varias configuraciones empata en F1=0.883, indicando que el umbral de rendimiento máximo es robusto en este dataset.
- La peor configuración (`lr2e-05_bs32_ep3_wd0.01`) cae drásticamente a F1=0.751: la combinación de batch grande + regularización L2 es perjudicial en este dataset pequeño (posiblemente sobreregularización con pocos datos de entrenamiento).
- f1_std = **0.032**: mayor dispersión que el dataset 1 pero con techo muy alto, lo que refleja la sensibilidad a batch_size y weight_decay en datasets pequeños.

---

## 7. Comparativa global de mejores modelos

### 7.1 Tabla comparativa de mejores modelos por dataset

![metrica4](imagenes_readme/metrica4.png)


### 7.2 Tabla de estabilidad entre hiperparámetros

![metricas5](imagenes_readme/metricas5.png)


### 7.3 Mejor modelo global

El **mejor modelo global** del experimento es:

- **Dataset:** `student_performance_larsen0966`
- **Configuración:** `lr2e-05_bs16_ep3_wd0.0`
- **F1:** 0.883358
- **Accuracy:** 0.884615

---

## 8. Análisis de pérdida y visualizaciones

### 8.1 Eval loss del mejor modelo por dataset

![valoss2](imagenes_readme/valoss2.png)


```
larsen0966      : ████████████░░░░░░░░  0.374
rabieelkharoua  : ████████████░░░░░░░░  0.369
spscientist     : ████████████████████  0.999
```

**Observación clave:** La pérdida de `spscientist` (≈ 1.0) es prácticamente igual a la entropía de un clasificador uniforme sobre 3 clases (ln(3) ≈ 1.099). Esto confirma que el modelo no aprende distribuciones de probabilidad útiles para ese dataset.

### 8.2 Relación eval_loss — F1 (todas las combinaciones)

![valoss3](imagenes_readme/valoss3.png)


La relación entre eval_loss y F1 es consistentemente **inversa** dentro de cada dataset (a menor pérdida, mayor F1), pero la pendiente y posición de cada nube de puntos varía drásticamente entre datasets:

- **larsen0966:** nube compacta en zona superior izquierda (bajo loss, alto F1). Una configuración outlier desplazada a la derecha confirma el efecto de weight_decay+batch_grande.
- **rabieelkharoua:** nube compacta y estable en zona media. Poca varianza en ambos ejes.
- **spscientist:** nube compacta en zona inferior derecha (alto loss, bajo F1). Separada completamente de las otras dos nubes.

**Conclusión del análisis de pérdida:** La separación entre las tres nubes de puntos en el scatter loss-F1 es la visualización más directa de que los tres datasets pertenecen a regímenes de dificultad distintos, independientemente de los hiperparámetros utilizados.

### 8.3 Distribución de eval_loss (boxplot, 16 combinaciones por dataset)

![valoss](imagenes_readme/valoss.png)


- **larsen0966:** IQR pequeño, un outlier superior visible (configuración con weight_decay=0.01 y bs=32).
- **rabieelkharoua:** IQR muy pequeño, distribución muy apretada → máxima estabilidad.
- **spscientist:** IQR pequeño y toda la distribución desplazada hacia valores altos → el problema es sistémico, no de una configuración concreta.

---

## 9. Matrices de confusión: diagnóstico por clase

### 9.1 students_performance_rabieelkharoua — lr2e-05_bs32_ep3_wd0.0

![confu1](imagenes_readme/confu1.png)


**Análisis:**

- **Low (93.6% recall):** Clase mayoritaria con excelente discriminación. El modelo identifica claramente los patrones asociados al bajo rendimiento.
- **Medium (68.6% recall):** Principal fuente de error. 35 de 156 muestras Medium se predicen como High, indicando solapamiento semántico entre los niveles medio y alto. Este es el error esperado en clasificación ordinal: las fronteras entre categorías adyacentes son difusas.
- **High (79.7% recall):** Razonable para una clase minoritaria (59 muestras). Ningún caso High se clasifica como Low, lo que demuestra separación correcta de los extremos.

**Diagnóstico:** Patrón típico de clasificación ordinal correcta. Los errores se producen entre clases contiguas (Medium↔High), nunca entre extremos (Low↔High). El modelo ha aprendido la estructura ordinal del problema.

**Métricas por clase:**

| Clase | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0.946 | 0.936 | 0.941 |
| Medium | 0.787 | 0.686 | 0.733 |
| High | 0.573 | 0.797 | 0.667 |

---

### 9.2 students_performance_spscientist — lr3e-05_bs16_ep4_wd0.0

![confu2](imagenes_readme/confu2.png)


**Análisis:**

- **Low (25.0% recall):** El modelo falla masivamente. 39 de 52 muestras Low se predicen como Medium. Recall del 25% indica una discriminación prácticamente aleatoria para esta clase.
- **Medium (87.6% recall):** Buen rendimiento por ser la clase dominante (52.5% del conjunto). El modelo ha desarrollado un sesgo estructural hacia Medium.
- **High (0.0% recall):** **Colapso total.** Ninguna muestra High (43 en total) se clasifica correctamente. Todas se predicen como Medium (40) o Low (3). La clase de alto rendimiento es completamente indetectable para el modelo.

**Diagnóstico crítico:** Este es un caso de **colapso hacia la clase mayoritaria** inducido por desequilibrio + señal débil. El modelo aprende que predecir siempre Medium minimiza la pérdida de entrenamiento, sin aprender los patrones específicos de Low y High. La accuracy de 52.5% es casi igual a la frecuencia base de Medium (52.5%), confirmando que el modelo no aporta valor predictivo real sobre las clases minoritarias.

**Métricas por clase:**

| Clase | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0.500 | 0.250 | 0.333 |
| Medium | 0.539 | 0.876 | 0.667 |
| High | 0.000 | 0.000 | 0.000 |

---

### 9.3 student_performance_larsen0966 — lr2e-05_bs16_ep3_wd0.0

![confu3](imagenes_readme/confu3.png)


**Análisis:**

- **Low (94.9% recall):** Discriminación casi perfecta. Solo 2 errores sobre 39 muestras.
- **Medium (89.2% recall):** Muy buen rendimiento en la clase mayoritaria. 6 muestras Medium mal clasificadas como Low y 2 como High.
- **High (70.6% recall):** Destaca especialmente: con solo 17 muestras en validación, el modelo clasifica correctamente 12 y solo falla en 5. Recall del 70.6% para la clase más pequeña es el resultado más relevante del experimento, ya que los datasets 1 y 2 con más muestras del grupo minority no alcanzan este nivel.

**Diagnóstico:** La matriz más sólida de los tres datasets. Las confusiones son escasas y siguen el patrón ordinal esperado (entre clases adyacentes). Este resultado con solo 130 muestras de validación confirma que la calidad de la señal predictiva supera ampliamente el efecto del tamaño de muestra.

**Métricas por clase:**

| Clase | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0.841 | 0.949 | 0.892 |
| Medium | 0.917 | 0.892 | 0.904 |
| High | 0.857 | 0.706 | 0.774 |

---

### 9.4 Tabla comparativa de matrices de confusión

| Dataset | Recall Low | Recall Medium | Recall High | Patrón principal |
|---|---|---|---|---|
| rabieelkharoua | 93.6% | 68.6% | 79.7% | Confusión Medium→High (ordinal) |
| spscientist | 25.0% | 87.6% | **0.0%** | Colapso total hacia Medium |
| larsen0966 | 94.9% | 89.2% | 70.6% | Generalización excelente en todas |

---

## 10. Análisis del impacto del tamaño, desequilibrio y generalización

### 10.1 Tamaño de muestra vs. rendimiento

```
n_val   F1
 479    0.839   ●  (rabieelkharoua)
 200    0.433   ●  (spscientist)
 130    0.883   ●  (larsen0966)
```

**Conclusión:** No existe correlación positiva entre tamaño de validación y F1 en este experimento. El dataset más pequeño (130 muestras) tiene el F1 más alto (0.883), mientras que el dataset mediano (200 muestras) tiene el F1 más bajo (0.433). Esto demuestra que **el tamaño de muestra no es el factor determinante** del rendimiento dentro de los rangos explorados; la señal predictiva disponible en las features es el factor dominante.

### 10.2 Desequilibrio de clases vs. rendimiento

| Dataset | Ratio desequilibrio | F1 |
|---|---|---|
| rabieelkharoua | 4.47x | 0.839 |
| larsen0966 | 4.35x | 0.883 |
| spscientist | 2.44x | 0.433 |

**Observación paradójica:** Los dos datasets con mayor desequilibrio (≈ 4.4x) obtienen los mejores resultados, mientras que el dataset con menor desequilibrio (2.44x) es el que peor funciona. Esto refuta la hipótesis de que el desequilibrio es la causa principal del bajo rendimiento en `spscientist`.

**Explicación:** El desequilibrio es condición necesaria pero no suficiente para producir colapso hacia la clase mayoritaria. Lo que determina si el modelo puede manejar clases minoritarias es la **separabilidad de las clases en el espacio de representaciones** de DistilBERT. Si las clases son distinguibles semánticamente, el modelo aprende a separarlas incluso con desequilibrio moderado-alto. Si no lo son (como en `spscientist`), ni con desequilibrio bajo el modelo aprende correctamente.

### 10.3 Estabilidad y generalización ante cambios de hiperparámetros

La estabilidad de un pipeline de fine-tuning ante el espacio de hiperparámetros es un indicador de calidad de generalización:

- **rabieelkharoua (f1_std=0.006):** Máxima estabilidad. Cualquier configuración razonable produce resultados competitivos. Señal predictiva robusta que "guía" el aprendizaje independientemente de los detalles de configuración.

- **larsen0966 (f1_std=0.032):** Alta variabilidad relativa, pero el techo es el más alto. La sensibilidad proviene principalmente de configuraciones con batch_size=32 + weight_decay=0.01, que produce sobreregularización con pocos datos. Las configuraciones con bs=16 son consistentemente superiores.

- **spscientist (f1_std=0.026):** Variabilidad intermedia con techo muy bajo. Mayor sensibilidad relativa porque la señal es débil: pequeñas diferencias en el proceso de optimización producen modelos distintos, pero todos igualmente ineficaces para las clases minoritarias.

### 10.4 Relación entre pérdida y generalización

El eval_loss como indicador de calibración probabilística:

- **larsen0966 y rabieelkharoua (loss ≈ 0.37):** Pérdida baja → distribuciones de probabilidad bien calibradas. El modelo asigna alta probabilidad a la clase correcta.
- **spscientist (loss ≈ 1.0):** Pérdida alta → distribuciones mal calibradas. El modelo distribuye la probabilidad de forma casi uniforme entre clases o concentra en la clase mayoritaria, sin discriminar.

**Nota crítica:** La relación loss-F1 no es perfectamente lineal. En `larsen0966`, algunas configuraciones con loss ligeramente más alto que el mejor producen el mismo F1 (el grupo empatado en 0.883). Esto sugiere que hay un plateau de rendimiento: una vez superado cierto umbral de calidad de representaciones, las diferencias en pérdida no se traducen en diferencias de F1.

---

## 11. Conclusiones técnicas y reflexión crítica

### 11.1 Hallazgo principal

Los tres datasets explorados revelan **tres regímenes de dificultad distintos** que no están correlacionados con el tamaño de muestra ni con el desequilibrio de clases:

1. **Régimen de alta calidad** (`larsen0966`, F1=0.883): Features con alta separabilidad semántica. El modelo fine-tuneado generaliza excelentemente incluso con pocos datos.

2. **Régimen de calidad media** (`rabieelkharoua`, F1=0.839): Buena señal con ruido moderado. El modelo es robusto y estable, con margen de mejora en la clase media.

3. **Régimen de señal débil** (`spscientist`, F1=0.433): Features con baja separabilidad. El modelo colapsa hacia la clase mayoritaria y no detecta la clase High en absoluto.

### 11.2 El factor dominante es la calidad de datos, no los hiperparámetros

Dentro del rango de hiperparámetros explorado (estándar para fine-tuning de transformers), **la variabilidad entre datasets supera en un orden de magnitud a la variabilidad entre hiperparámetros** dentro del mismo dataset:

- Rango F1 inter-dataset: **0.883 – 0.433 = 0.450**
- Rango F1 intra-dataset (máximo): **0.132** (larsen0966)

Esto tiene implicaciones prácticas directas: en producción, el tiempo de ingeniería se debería invertir prioritariamente en la calidad y curación de datos, no en búsqueda exhaustiva de hiperparámetros.

### 11.3 DistilBERT como feature extractor en clasificación tabular textualizada

El hecho de que DistilBERT, un modelo preentrenado en texto natural, funcione para clasificar datos tabulares textualizados (concatenación de columnas numéricas/categóricas como texto) demuestra que las representaciones contextuales capturan patrones relevantes incluso en dominios no textuales. Sin embargo, los límites de esta aproximación son evidentes en `spscientist`: cuando la información discriminativa no puede expresarse mediante relaciones semánticas de los tokens, el modelo no puede superar una baseline de mayoría de clase.

### 11.4 Selección final de modelo

El **mejor modelo global** del experimento es `lr2e-05_bs16_ep3_wd0.0` entrenado sobre `student_performance_larsen0966` (F1=0.883), pero su utilidad está ligada a ese dataset específico.

Para **despliegue en producción** con cualquiera de los tres datasets, la recomendación seria:

| Dataset | Modelo recomendado | Acción prioritaria de mejora |
|---|---|---|
| larsen0966 | `lr2e-05_bs16_ep3_wd0.0` (F1=0.883) | Evaluar sobre más datos; considerar ensemble |
| rabieelkharoua | `lr2e-05_bs32_ep3_wd0.0` (F1=0.839) | Mejorar recall de clase Medium con class weights |
| spscientist | — (F1 insuficiente) | **Revisión de datos** antes de reentrenar: feature engineering, recolección de más muestras High/Low |

---
