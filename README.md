# GenreML · Modelado

**Entrega 3 del Proyecto Integrador de Ciencia de Datos · UTN Facultad Regional Mendoza · 2026**

¿Se puede predecir el género musical de una pista a partir de sus características de audio? GenreML entrena y compara clasificadores para **113 géneros**. El [notebook](entrega3.ipynb) documenta la selección del modelo, su evaluación en datos reservados y la exportación del pipeline para la aplicación de la siguiente entrega.

Usa **Python, Jupyter, pandas, NumPy, scikit-learn, SciPy y Matplotlib**. Parte de las **89.741 pistas** de la capa Plata producida en la [Entrega 1](https://github.com/zabruno/genreml-entrega-1) y de las hipótesis sobre los descriptores de audio de la [Entrega 2](https://github.com/zabruno/genreml-entrega-2).

## Diseño de la evaluación

La variable objetivo es `track_genre`. La métrica primaria es **F1 macro**, que pondera por igual el F1 de cada género. También se mide accuracy y top-k accuracy, que indica si el género correcto aparece entre las primeras *k* predicciones.

Se usó `StratifiedGroupKFold` con semilla 42 para reservar **18.040 pistas para test** y fijar cinco folds sobre las **71.701 pistas de entrenamiento**. La huella de los 13 descriptores originales mantiene juntas las filas con valores idénticos. `track_id` y las columnas del EDA derivadas del género se excluyen de los predictores. La imputación, el escalado y la codificación categórica se ajustan dentro del pipeline de cada fold.

## Elección del modelo

| Modelo inicial | F1 macro CV | Desvío entre folds |
| --- | ---: | ---: |
| Dummy (clase más frecuente) | 0,0002 | 0,0000 |
| Regresión logística | 0,1458 | 0,0031 |
| k vecinos | 0,1652 | 0,0021 |
| Árbol de decisión | 0,1411 | 0,0029 |
| Gradient boosting | 0,2128 | 0,0044 |
| **Random Forest** | **0,2200** | **0,0048** |

Random Forest superó a la regresión logística en **0,0742** de F1 macro, una diferencia mayor que el desvío de ambos. La comparación con y sin variables justificó quitar `time_signature` y conservar `loudness`. Agregar 21 contrastes entre descriptores redujo el F1 macro de 0,2182 a 0,2020, por lo que el modelo final usa **12 descriptores**.

Una grilla de ocho combinaciones seleccionó **100 árboles**, profundidad sin límite, un mínimo de dos muestras por hoja y `class_weight="balanced_subsample"`. Con esa configuración, el **F1 macro en CV fue 0,2245** (desvío entre folds de **0,0046**).

## Resultado en el test

| F1 macro | Accuracy | Top-3 | Top-5 |
| ---: | ---: | ---: | ---: |
| **0,2407** | **28,15 %** | **45,40 %** | **54,10 %** |

El notebook muestra el reporte por género, la matriz de confusión y la importancia por permutación. `instrumentalness` y `acousticness` fueron los descriptores con mayor caída de F1 al permutarlos. Entre las confusiones, el modelo predijo `chicago-house` para 42 de 187 pistas de `detroit-techno`. Además, hay 1.020 pistas cuyos descriptores coinciden con los de otra pista etiquetada con un género distinto.

Como análisis adicional, el notebook proyecta los perfiles con PCA y explora familias de géneros con k-means y DBSCAN. Al sumar las probabilidades del modelo de géneros en las diez familias de k-means, la familia correcta quedó entre las dos primeras en **75,53 %** del test. Dentro de CV los mapas de familias se fijaron sobre el entrenamiento completo, por lo que esa comparación interna es exploratoria.

## Cómo abrir y ejecutar el notebook

Con Python 3.12 y un entorno virtual activo, desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
jupyter lab entrega3.ipynb
```

El notebook incluye las salidas de la comparación original. Si ejecutás todas las celdas, busca `genreML_tracks_latest.csv` junto al notebook y descarga la copia del análisis desde Google Drive si falta. La ejecución completa puede tardar bastante según el equipo por la validación cruzada, la grilla y los modelos de familias.

Al finalizar, exporta `genreml_pipeline_entrega3.joblib` con el preprocesamiento y el clasificador entrenados, además de un JSON de metadatos, los mapas de familias y las tablas de evaluación. El CSV de entrada y los artefactos generados quedan fuera de Git.
