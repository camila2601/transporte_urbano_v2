# Revisión del Proyecto: Transporte Urbano

## Resumen del Proyecto
Este proyecto se enfoca en el análisis y predicción de la duración de viajes en taxi en Nueva York (NYC). Utiliza datos de taxis de NYC para limpiar, procesar, entrenar un modelo de machine learning (Random Forest) para predecir la duración de los viajes, y crear visualizaciones y un dashboard interactivo. Incluye integración con una API de clima para mejorar las predicciones.

### Estructura del Proyecto
- **data/**: Contiene el dataset original (`nyc_taxi_sample.csv`) y archivos procesados (ej. `nyc_taxi_clean_reduced.csv`).
- **models/**: Modelo entrenado guardado (`taxi_duration_random_forest.joblib`).
- **notebooks/**: Notebooks de Jupyter para análisis exploratorio y modelado.
- **scripts/**: Scripts de Python para automatización (limpieza, modelado, dashboard).
- **reportes/**: Visualizaciones generadas (mapa de calor, distribuciones).

### Dependencias (requirements.txt)
- **Core Data Science y ML**: pandas, numpy, scikit-learn, joblib.
- **API y Variables de Entorno**: requests, python-dotenv.
- **Dashboard**: streamlit, plotly.

## Archivos Principales y Funcionalidades

### Notebooks
1. **01_limpieza_datos.ipynb**: Carga datos, selecciona columnas necesarias, convierte fechas, calcula duración y distancia (usando fórmula de Haversine), filtra outliers, guarda dataset limpio.
2. **01_preprocesamiento.ipynb**: Similar a limpieza, pero incluye intento de anonimización de datos.
3. **02_modelo_predictivo.ipynb**: Carga datos con clima, compara duración de viajes en días lluviosos vs despejados usando prueba estadística (Mann-Whitney).
4. **03_visualizacion.ipynb**: Crea mapa de calor de pickups y gráfico de distribución por hora, guarda en `reportes/`.

### Scripts
1. **clean_dataset.py**: Limpia y reduce el dataset (filtrado geográfico, eliminación de nulos/duplicados, reducción a 20k registros), guarda `nyc_taxi_clean_reduced.csv`.
2. **modelo_ml.py**: Entrena modelo Random Forest para predecir duración, integra clima via API, guarda modelo en `models/`.
3. **dashboard.py**: Dashboard Streamlit para análisis (métricas, gráficos, predicciones en tiempo real).
4. **api_clima.py**: Obtiene datos de clima de NYC (temperatura, humedad, etc.).
5. **privacy.py**: Funciones para anonimización de datos (IDs, coordenadas).

## Orden Recomendado para Ejecutar Notebooks y Scripts
Para ejecutar el proyecto de manera secuencial y evitar errores de dependencias:

1. **Instalar dependencias**: Ejecutar `pip install -r requirements.txt`.
2. **Limpieza de datos**:
   - Ejecutar `scripts/clean_dataset.py` (o notebook `01_limpieza_datos.ipynb` / `01_preprocesamiento.ipynb`).
   api clima 
   - Genera `data/nyc_taxi_clean_reduced.csv`.
3. **Entrenamiento del modelo**:
   - Ejecutar `scripts/modelo_ml.py`.
   - Requiere datos limpios y API de clima; guarda modelo en `models/taxi_duration_random_forest.joblib`.
4. **Visualizaciones**:
   - Ejecutar notebook `03_visualizacion.ipynb`.
   - Requiere datos limpios; genera reportes en `reportes/`.
5. **Análisis adicional**:
   - Ejecutar notebook `02_modelo_predictivo.ipynb` (requiere datos con clima).
6. **Dashboard**:
   - Ejecutar `streamlit run scripts/dashboard.py`.
   - Requiere modelo entrenado y datos limpios para predicciones.

### Notas Adicionales
- Asegurarse de que `data/nyc_taxi_sample.csv` exista antes de ejecutar limpieza.
- La API de clima requiere configuración (posiblemente clave API en `.env`).
- El dashboard permite predicciones en tiempo real integrando clima actual.
- Algunos notebooks parecen duplicados (01_limpieza vs 01_preprocesamiento); usar el más completo (`01_limpieza_datos.ipynb`).
- El proyecto incluye anonimización para privacidad, pero no es obligatorio.

Si necesitas más detalles o ajustes, avísame.
