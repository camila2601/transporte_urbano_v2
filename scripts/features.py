import pandas as pd
import numpy as np


def create_features(df: pd.DataFrame, clima: dict) -> pd.DataFrame:
    """
    Crea un DataFrame de características para el modelo a partir de datos de viaje y clima.
    """
    features = pd.DataFrame()

    # Passenger count (si no existe, se asume 1)
    features['passenger_count'] = df.get('passenger_count', pd.Series([1] * len(df), index=df.index))

    # Hora del día
    if 'hour' in df.columns:
        features['hour'] = df['hour']
    elif 'tpep_pickup_datetime' in df.columns:
        # Asegurar que es datetime
        pickup_time = pd.to_datetime(df['tpep_pickup_datetime'])
        features['hour'] = pickup_time.dt.hour
    else:
        features['hour'] = 12  # Valor por defecto

    # Distancia aproximada (si no hay coordenadas, se asume 1.0 km)
    if all(c in df.columns for c in ['pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude']):
        features['distance_approx'] = np.sqrt(
            (df['dropoff_latitude'] - df['pickup_latitude'])**2 +
            (df['dropoff_longitude'] - df['pickup_longitude'])**2
        ) * 111  # Factor de conversión aproximado de grados a km
    else:
        features['distance_approx'] = df.get('distance_approx', 1.0)

    # Variables del clima
    clima_defaults = {'temperatura': 20, 'humedad': 50, 'viento': 3, 'clima_main': 'Clear', 'clima_desc': 'clear sky'}
    clima_data = clima if clima else clima_defaults
    for key, value in clima_data.items():
        if key in ['temperatura', 'humedad', 'viento', 'clima_main', 'clima_desc']:
            features[key] = value

    # Variables dummy para el clima
    clima_dummies = pd.get_dummies(features[['clima_main', 'clima_desc']], prefix='clima', drop_first=True)
    features = pd.concat([features.drop(['clima_main', 'clima_desc'], axis=1), clima_dummies], axis=1)

    return features