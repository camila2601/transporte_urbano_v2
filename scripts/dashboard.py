import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from datetime import datetime, timedelta
import joblib
from pathlib import Path
import gdown
from features import create_features
from api_clima import obtener_clima_por_coord, API_KEY

# 🛑 REEMPLAZA con los IDs de tus archivos en Google Drive
GDRIVE_FILE_ID_DATASET = '1ayaSWqnRtowBuLG2V-Y6KgK_mxite7vT'
GDRIVE_FILE_ID_MODEL = '1LzJj4anpwsdbXYlRyi9Z-HF3UB7EER1f' # <-- REEMPLAZA ESTO CON EL ID REAL DE TU MODELO


@st.cache_data(ttl=3600)  # Cachea por 1 hora
def load_data():
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_FILE = BASE_DIR / "data" / "nyc_taxi_clean_reduced.csv"

    try:
        if not DATA_FILE.exists():
            st.warning(f"Dataset no encontrado. Intentando descargar desde Google Drive...")
            try:
                gdown.download(id=GDRIVE_FILE_ID_DATASET, output=str(DATA_FILE), quiet=False)
            except Exception as e:
                st.error(f"Error al descargar el dataset: {e}. No se puede continuar.")
                return pd.DataFrame()
        
        df = pd.read_csv(DATA_FILE)
        st.info("Cargando datos de muestra limpios.")
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        return pd.DataFrame()

    # Convertir columnas de fecha
    date_cols = [col for col in df.columns if 'datetime' in col.lower()]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col])

    return df


def main():
    st.set_page_config(
        page_title="NYC Taxi Analysis Dashboard",
        page_icon="🚕",
        layout="wide"
    )

    st.title("🚕 NYC Taxi Trip Analysis")
    st.write("Dashboard para análisis de viajes en taxi y predicciones")

    if not API_KEY:
        st.warning("La clave de API para el clima no está configurada. Las predicciones usarán valores por defecto.")


    df = load_data()

    SAMPLE_SIZE = 10000
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=42)

    # Sidebar con filtros
    st.sidebar.header("Filtros")

    # Filtro de fecha si existe
    date_col = 'tpep_pickup_datetime'
    if date_col in df.columns:
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        date_range = st.sidebar.date_input(
            "Rango de fechas",
            value=(min_date, min_date + timedelta(days=7)),
            min_value=min_date,
            max_value=max_date
        )
    else:
        date_range = None

    # Métricas principales
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Total Viajes", value=len(df), delta="desde la última actualización")

    with col2:
        if 'trip_duration' in df.columns:
            avg_duration = df['trip_duration'].mean() / 60  # a minutos
            st.metric(label="Duración Promedio (min)", value=f"{avg_duration:.1f}")

    with col3:
        if 'hour' in df.columns:
            peak_hour = df['hour'].mode().iloc[0]
            st.metric(label="Hora Pico", value=f"{peak_hour:02d}:00")

    # Gráficos
    st.header("📊 Visualizaciones")

    tab1, tab2, tab3 = st.tabs(["Distribución Temporal", "Mapa de Calor", "Predicciones"])

    with tab1:
        if 'hour' in df.columns:
            hourly_trips = df['hour'].value_counts().sort_index()
            fig = px.bar(
                x=hourly_trips.index,
                y=hourly_trips.values,
                title="Distribución de Viajes por Hora",
                labels={'x': 'Hora del día', 'y': 'Número de viajes'}
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if all(col in df.columns for col in ['pickup_latitude', 'pickup_longitude']):
            st.subheader("Mapa de Densidad de Recogidas")

            map_data = df.sample(n=min(1000, len(df)))
            fig = px.density_mapbox(
                map_data,
                lat='pickup_latitude',
                lon='pickup_longitude',
                radius=10,
                center=dict(lat=40.7, lon=-73.9),
                zoom=10,
                mapbox_style="carto-positron"
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Predicción de Duración")

        col1, col2, col3 = st.columns(3)
        with col1:
            hour_input = st.slider("Hora del día", 0, 23, 12)
        with col2:
            distance_input = st.number_input("Distancia (km)", 0.1, 200.0, 5.0)
        with col3:
            weather_input = st.selectbox("Condición climática", ["Rain", "Clear", "Clouds", "Snow", "Mist", "Drizzle"], index=1)

        if st.button("Predecir Duración"):
            BASE_DIR = Path(__file__).resolve().parent.parent
            model_path = BASE_DIR / "models" / "taxi_duration_random_forest.joblib"

            if not model_path.exists():
                st.warning("Modelo no encontrado localmente. Intentando descargar desde Google Drive...")
                try:
                    gdown.download(id=GDRIVE_FILE_ID_MODEL, output=str(model_path), quiet=False)
                except Exception as e:
                    st.error(f"Error al descargar el modelo: {e}. No se puede predecir.")
                    st.stop()
            else:
                try:
                    clima_actual = None
                    if API_KEY:
                        clima_actual = obtener_clima_por_coord(40.714272, -74.005966)
                    
                    if not clima_actual:
                        st.warning("No se pudo obtener el clima en tiempo real. Usando valores por defecto.")
                        clima_actual = {
                            'temperatura': 20,
                            'humedad': 50,
                            'viento': 3,
                            'clima_main': weather_input,
                            'clima_desc': weather_input.lower()
                        }

                    model = joblib.load(model_path)
                    
                    input_data = pd.DataFrame([{'hour': hour_input, 'distance_approx': distance_input}])
                    input_df = create_features(input_data, clima_actual)

                    # Alinear columnas con las del modelo (asegura que todas las columnas esperadas estén presentes y en orden)
                    input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

                    # Predicción
                    prediction = model.predict(input_df)
                    st.success(f"Duración estimada: {float(prediction[0]):.1f} minutos")
                    st.info(f"Condición climática considerada: {clima_actual['clima_main']} ({clima_actual['temperatura']}°C)")
                except Exception as e:
                    st.error(f"Error al predecir con el modelo cargado: {e}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Metadata")
    st.sidebar.write(f"Registros en la muestra: {len(df):,}")
    if date_range:
        st.sidebar.write(f"Período: {df[date_col].min().date()} a {df[date_col].max().date()}")


if __name__ == '__main__':
    main()
