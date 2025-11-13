import requests
import datetime
import os
from dotenv import load_dotenv
import pandas as pd

# Cargar variables de entorno desde el archivo .env
load_dotenv()

API_KEY = os.getenv("OPENWEATHER_API_KEY")

def obtener_clima_por_coord(lat, lon):
    """Obtiene el clima actual mediante latitud y longitud desde OpenWeatherMap."""
    try:
        if not API_KEY:
            print("❌ Error: La variable de entorno OPENWEATHER_API_KEY no está configurada.")
            return None

        url = f"http://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric&lang=es"
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric&lang=es"
        respuesta = requests.get(url)
        datos = respuesta.json()

        if respuesta.status_code == 200:
            clima_info = {
                "lat": lat,
                "lon": lon,
                "fecha": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "temperatura": datos["main"]["temp"],
                "humedad": datos["main"]["humidity"],
                "clima_main": datos["weather"][0]["main"],
                "clima_desc": datos["weather"][0]["description"],
                "viento": datos["wind"]["speed"]
            }
            return clima_info
        else:
            print(f"Error al obtener clima: {datos}")
            return None

    except Exception as e:
        print(f"❌ Error conectando con OpenWeather: {e}")
        return None


if __name__ == "__main__":
    # Ejemplo de uso directo desde consola
    clima = obtener_clima_por_coord(40.714272, -74.005966)
    if clima:
        print("🌤️ Clima actual obtenido:")
        for k, v in clima.items():
            print(f"{k}: {v}")
