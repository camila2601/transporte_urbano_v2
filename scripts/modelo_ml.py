import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from pathlib import Path
from api_clima import obtener_clima_por_coord
import gdown
from features import create_features

# REEMPLAZA 'TU_FILE_ID_DEL_CSV' con el ID de tu archivo en Google Drive
GDRIVE_FILE_ID_DATASET = '1ayaSWqnRtowBuLG2V-Y6KgK_mxite7vT'

def train_model():
    print("\n🚕 Iniciando entrenamiento del modelo...")

    # Cargar dataset limpio
    BASE_DIR = Path(__file__).resolve().parent.parent
    path_data = BASE_DIR / 'data' / 'nyc_taxi_clean_reduced.csv'
    
    if not path_data.exists():
        print("⚠️ Dataset no encontrado. Intentando descargar desde Google Drive...")
        try:
            gdown.download(id=GDRIVE_FILE_ID_DATASET, output=str(path_data), quiet=False)
        except Exception as e:
            print(f"❌ Error al descargar el dataset: {e}. Asegúrate de que el ID del archivo es correcto y el enlace es público.")
            return

    df = pd.read_csv(path_data)
    print(f"✅ Dataset cargado con {len(df)} registros")

    # Obtener clima real
    clima = obtener_clima_por_coord(40.71, -74.00) # Coordenadas aproximadas de NYC
    if clima:
        print(f"🌤️ Clima obtenido: {clima['clima_main']} - {clima['temperatura']}°C")
    else:
        print("⚠️ No se pudo obtener el clima, se usarán valores por defecto.")

    # Crear features y target
    print("🔧 Generando features...")
    X = create_features(df, clima)
    y = df['duration_min']

    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar modelo
    print("🔄 Entrenando modelo RandomForest...")
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Evaluación
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"✅ Entrenamiento completado")
    print(f"📊 RMSE: {np.sqrt(mse):.2f} | R²: {r2:.3f}")

    # Guardar modelo entrenado
    MODEL_DIR = BASE_DIR / 'models'
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / 'taxi_duration_random_forest.joblib'
    joblib.dump(model, model_path)
    print(f"💾 Modelo guardado en: {model_path}")

if __name__ == "__main__":
    train_model()
