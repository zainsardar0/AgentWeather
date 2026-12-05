"""AgentWeather - config for Lahore. Phase 0."""
import os
from dotenv import load_dotenv

load_dotenv()

# Lahore, Pakistan - fixed for the whole project
CITY = "Lahore"
COUNTRY = "PK"
LAT = 31.5204
LON = 74.3587
TIMEZONE = "Asia/Karachi"

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_TOKEN = os.getenv("AQICN_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "agent_weather_1")
# From your Hopsworks dashboard (12/5/2026): cluster eu-west
HOPSWORKS_HOST = os.getenv("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
HOPSWORKS_PORT = int(os.getenv("HOPSWORKS_PORT", "443"))

# AQICN feed for Lahore city (not one station, so it stays live if a station goes down)
AQICN_CITY = "lahore"
