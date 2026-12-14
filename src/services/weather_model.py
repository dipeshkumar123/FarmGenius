import os
import logging
import pandas as pd
import json
import random
from datetime import datetime, timedelta
import requests
from typing import Dict, List, Any, Optional, Tuple
import re
from dotenv import load_dotenv

from src.utils.file_utils import get_project_root, ensure_directory_exists, save_processed_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# A synthetic fallback is retried soon so a brief outage does not pin a district
# to made-up values for the full live cache window.
SYNTHETIC_CACHE_TTL = timedelta(minutes=5)


def _series_value(block: Dict[str, Any], key: str, index: int, default: Any = None) -> Any:
    """Read one value from an Open-Meteo block.

    Daily blocks are column-oriented arrays; the current block is a flat
    object, so a scalar is returned as-is.
    """
    values = block.get(key)
    if isinstance(values, list):
        return values[index] if index < len(values) else default
    return values if values is not None else default


class WeatherModel:
    """
    Weather information for agricultural purposes.

    Live data comes from Open-Meteo (no API key); synthetic values are only a
    last-resort fallback when the network is unavailable, and are always
    labelled ``data_source: synthetic``.
    """
    
    def __init__(self):
        """Initialize the weather information model."""
        # Load environment variables
        load_dotenv()
        
        # Configure settings from environment
        self.use_live_data = os.getenv("USE_LIVE_WEATHER_DATA", "False").lower() == "true"

        logger.info(f"Weather model initialized with live data: {self.use_live_data}")
        if self.use_live_data:
            logger.info("Using Open-Meteo for live weather data")

        # Per-location cache: key -> (fetched_at, payload). A single shared
        # timestamp used to refresh every location at once.
        self.weather_cache: Dict[str, Tuple[datetime, Dict[str, Any]]] = {}
        self.cache_expiry = timedelta(hours=1)
        self.geocode_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        # WMO weather interpretation codes returned by Open-Meteo.
        self.wmo_conditions = {
            0: "Clear", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
            45: "Foggy", 48: "Rime Fog",
            51: "Light Drizzle", 53: "Drizzle", 55: "Heavy Drizzle",
            56: "Freezing Drizzle", 57: "Freezing Drizzle",
            61: "Light Rain", 63: "Moderate Rain", 65: "Heavy Rain",
            66: "Freezing Rain", 67: "Freezing Rain",
            71: "Light Snow", 73: "Snow", 75: "Heavy Snow", 77: "Snow Grains",
            80: "Light Showers", 81: "Rain Showers", 82: "Violent Showers",
            85: "Snow Showers", 86: "Heavy Snow Showers",
            95: "Thunderstorm", 96: "Thunderstorm with Hail", 99: "Thunderstorm with Hail",
        }
        
        # Default locations for demo
        self.default_locations = [
            'New Delhi, India',
            'Mumbai, India',
            'Bangalore, India',
            'Chennai, India',
            'Hyderabad, India',
            'Kolkata, India',
            'Pune, India',
            'Jaipur, India',
            'Lucknow, India',
            'Kanpur, India'
        ]
        
        # Weather condition mappings with probabilities
        self.weather_conditions = {
            'Clear': 0.3,
            'Partly Cloudy': 0.2,
            'Cloudy': 0.2,
            'Overcast': 0.1,
            'Light Rain': 0.1,
            'Moderate Rain': 0.05,
            'Heavy Rain': 0.03,
            'Thunderstorm': 0.01,
            'Foggy': 0.01
        }
        
        # Crop-specific weather advice
        self.crop_weather_advice = {
            'wheat': {
                'ideal_temp_range': (15, 24),
                'ideal_rainfall': (450, 650),  # mm per growing season
                'humidity_preference': 'moderate',
                'sensitivity': 'Sensitive to high humidity during flowering and ripening; drought resistant.'
            },
            'rice': {
                'ideal_temp_range': (20, 35),
                'ideal_rainfall': (1250, 2000),  # mm per growing season
                'humidity_preference': 'high',
                'sensitivity': 'Requires high water availability; sensitive to drought.'
            },
            'corn': {
                'ideal_temp_range': (18, 32),
                'ideal_rainfall': (500, 800),  # mm per growing season
                'humidity_preference': 'moderate',
                'sensitivity': 'Sensitive to drought during silking and pollination.'
            },
            'soybeans': {
                'ideal_temp_range': (20, 30),
                'ideal_rainfall': (450, 700),  # mm per growing season
                'humidity_preference': 'moderate',
                'sensitivity': 'Sensitive to excess moisture and drought during flowering and pod fill.'
            },
            'potatoes': {
                'ideal_temp_range': (15, 20),
                'ideal_rainfall': (500, 700),  # mm per growing season
                'humidity_preference': 'moderate',
                'sensitivity': 'Sensitive to frost and drought; excessive heat reduces tuber development.'
            },
            'tomatoes': {
                'ideal_temp_range': (20, 27),
                'ideal_rainfall': (400, 600),  # mm per growing season
                'humidity_preference': 'low to moderate',
                'sensitivity': 'Sensitive to frost; high humidity can increase disease pressure.'
            }
        }
        
        logger.info("Weather model initialized")
    
    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        """Return a cached payload until it expires; otherwise drop it."""
        entry = self.weather_cache.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if datetime.now() >= expires_at:
            self.weather_cache.pop(key, None)
            return None
        return payload

    def _cache_set(
        self,
        key: str,
        payload: Dict[str, Any],
        ttl: Optional[timedelta] = None,
    ) -> None:
        self.weather_cache[key] = (datetime.now() + (ttl or self.cache_expiry), payload)

    def _get_cache_key(self, location: str) -> str:
        return f"weather:{location.strip().lower()}"
    
    def _normalize_location(self, location: str) -> str:
        """
        Normalize location names to match API requirements.
        """
        # Common location name variations
        location_variations = {
            'banglore': 'Bangalore, India',
            'bangalore': 'Bangalore, India',
            'bengaluru': 'Bangalore, India',
            'delhi': 'New Delhi, India',
            'new delhi': 'New Delhi, India',
            'mumbai': 'Mumbai, India',
            'bombay': 'Mumbai, India',
            'chennai': 'Chennai, India',
            'madras': 'Chennai, India',
            'hyderabad': 'Hyderabad, India',
            'kolkata': 'Kolkata, India',
            'calcutta': 'Kolkata, India',
            'pune': 'Pune, India',
            'jaipur': 'Jaipur, India',
            'lucknow': 'Lucknow, India',
            'kanpur': 'Kanpur, India'
        }
        
        # Convert to lowercase for comparison
        location_lower = location.lower().strip()
        
        # Check if location exists in variations
        if location_lower in location_variations:
            return location_variations[location_lower]
        
        # If location contains 'india', add it if missing
        if 'india' not in location_lower and any(city in location_lower for city in location_variations.keys()):
            return f"{location}, India"
        
        return location
    
    def _geocode(self, location: str) -> Optional[Dict[str, Any]]:
        """Resolve "District, State, India" to coordinates via Open-Meteo."""
        if location in self.geocode_cache:
            return self.geocode_cache[location]

        parts = [part.strip() for part in location.split(",") if part.strip()]
        name = parts[0] if parts else location
        region = parts[1] if len(parts) > 1 and parts[1].lower() != "india" else None

        match = None
        try:
            response = requests.get(
                OPEN_METEO_GEOCODE_URL,
                params={
                    "name": name,
                    "count": 5,
                    "language": "en",
                    "format": "json",
                    "countryCode": "IN",
                },
                timeout=10,
            )
            response.raise_for_status()
            results = (response.json() or {}).get("results") or []
            if results:
                match = results[0]
                if region:
                    for row in results:
                        if str(row.get("admin1", "")).lower().startswith(region.lower()):
                            match = row
                            break
        except Exception as e:
            logger.warning(f"Open-Meteo geocoding failed for {location}: {str(e)}")

        # Only successful lookups are cached: caching a transient failure would
        # keep the district on synthetic data until the process restarts.
        if match:
            self.geocode_cache[location] = match
        return match

    def _fetch_open_meteo(self, location: str, days: int = 7) -> Optional[Dict[str, Any]]:
        """Fetch current conditions and a daily forecast from Open-Meteo."""
        geo = self._geocode(location)
        if not geo:
            logger.warning(f"Could not geocode '{location}'; no live weather available")
            return None

        try:
            response = requests.get(
                OPEN_METEO_FORECAST_URL,
                params={
                    "latitude": geo["latitude"],
                    "longitude": geo["longitude"],
                    "current": (
                        "temperature_2m,relative_humidity_2m,precipitation,"
                        "weather_code,wind_speed_10m,wind_direction_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_sum,precipitation_probability_max,"
                        "wind_speed_10m_max,relative_humidity_2m_mean"
                    ),
                    "timezone": "auto",
                    "wind_speed_unit": "kmh",
                    "forecast_days": max(1, min(days, 7)),
                },
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json() or {}
        except Exception as e:
            logger.warning(f"Open-Meteo request failed for {location}: {str(e)}")
            return None

        block = payload.get("current") or {}
        daily = payload.get("daily") or {}
        # A partial payload must not be reported as live data.
        if block.get("temperature_2m") is None or not (daily.get("time") or []):
            logger.warning(f"Open-Meteo returned an incomplete payload for {location}")
            return None
        code = block.get("weather_code")
        temp_c = _series_value(block, "temperature_2m", 0, 0.0)
        degrees = block.get("wind_direction_10m")
        compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        direction = compass[int((float(degrees) % 360) / 45 + 0.5) % 8] if degrees is not None else "N"

        current = {
            "location": f"{geo.get('name', 'Unknown')}, {geo.get('admin1', '')}".rstrip(", "),
            "condition": self.wmo_conditions.get(code, "Unknown"),
            "temperature_c": round(float(temp_c), 1),
            "temperature_f": round(float(temp_c) * 9 / 5 + 32, 1),
            "humidity": int(round(float(block.get("relative_humidity_2m") or 0))),
            "wind_speed_kmh": round(float(block.get("wind_speed_10m") or 0), 1),
            "wind_direction": direction,
            "precipitation_mm": round(float(block.get("precipitation") or 0), 1),
            "data_source": "live_api",
            "observed_at": block.get("time"),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }

        dates = daily.get("time") or []
        forecast_days: List[Dict[str, Any]] = []
        for index, date in enumerate(dates):
            forecast_days.append({
                "date": date,
                "condition": self.wmo_conditions.get(_series_value(daily, "weather_code", index), "Unknown"),
                "temp_c_max": round(float(_series_value(daily, "temperature_2m_max", index, 0.0) or 0), 1),
                "temp_c_min": round(float(_series_value(daily, "temperature_2m_min", index, 0.0) or 0), 1),
                "humidity": int(round(float(_series_value(daily, "relative_humidity_2m_mean", index, 0) or 0))),
                "wind_speed_kmh": round(float(_series_value(daily, "wind_speed_10m_max", index, 0) or 0), 1),
                "precipitation_chance": int(round(float(_series_value(daily, "precipitation_probability_max", index, 0) or 0))),
                "precipitation_mm": round(float(_series_value(daily, "precipitation_sum", index, 0) or 0), 1),
            })

        return {
            "current": current,
            "forecast_days": forecast_days,
            "data_source": "live_api",
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }

    def _payload_for(self, location: str, days: int = 7) -> Dict[str, Any]:
        """Live payload when available, otherwise one cached synthetic payload.

        Caching the fallback as well keeps current conditions and the forecast
        consistent with each other instead of regenerating random values on
        every request.
        """
        key = self._get_cache_key(location)
        cached = self._cache_get(key)
        if cached and len(cached.get("forecast_days") or []) >= days:
            return cached

        if self.use_live_data:
            live = self._fetch_open_meteo(location, max(days, 7))
            if live:
                self._cache_set(key, live)
                return live

        synthetic = {
            "current": self._generate_synthetic_weather(location),
            "forecast_days": self._generate_synthetic_forecast(location, max(days, 7))["forecast_days"],
            "data_source": "synthetic",
        }
        self._cache_set(key, synthetic, ttl=SYNTHETIC_CACHE_TTL)
        return synthetic
    

    def _generate_synthetic_weather(self, location: str) -> Dict[str, Any]:
        """Generate synthetic weather data with realistic patterns."""
        # Generate temperature based on time of day and season
        current_time = datetime.now()
        hour = current_time.hour
        month = current_time.month
        
        # Base temperature varies by season
        if month in [12, 1, 2]:  # Winter
            base_temp = random.uniform(10, 20)
        elif month in [3, 4, 5]:  # Spring
            base_temp = random.uniform(20, 30)
        elif month in [6, 7, 8]:  # Summer
            base_temp = random.uniform(25, 35)
        else:  # Fall
            base_temp = random.uniform(15, 25)
        
        # Temperature varies by time of day
        if 5 <= hour < 12:  # Morning
            temp_c = base_temp + random.uniform(0, 5)
        elif 12 <= hour < 17:  # Afternoon
            temp_c = base_temp + random.uniform(5, 10)
        else:  # Evening/Night
            temp_c = base_temp + random.uniform(-5, 0)
        
        # Select weather condition based on probabilities
        conditions = list(self.weather_conditions.keys())
        probabilities = list(self.weather_conditions.values())
        condition = random.choices(conditions, probabilities)[0]
        
        # Adjust humidity based on condition
        if condition in ['Light Rain', 'Moderate Rain', 'Heavy Rain', 'Thunderstorm']:
            humidity = random.randint(80, 95)
        elif condition == 'Foggy':
            humidity = random.randint(70, 85)
        else:
            humidity = random.randint(40, 70)
        
        return {
            'location': self._normalize_location(location),
            'condition': condition,
            'temperature_c': round(temp_c, 1),
            'temperature_f': round((temp_c * 9/5) + 32, 1),
            'humidity': humidity,
            'wind_speed_kmh': round(random.uniform(0, 30), 1),
            'wind_direction': random.choice(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']),
            'precipitation_mm': round(random.uniform(0, 10), 1) if 'Rain' in condition else 0,
            'data_source': 'synthetic',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def _generate_synthetic_forecast(self, location: str, days: int = 5) -> Dict[str, Any]:
        """Generate synthetic forecast data with realistic patterns."""
        daily_forecast = []
        current_time = datetime.now()
        
        # Generate base temperature trend
        base_temp = random.uniform(20, 30)
        temp_trend = random.uniform(-0.5, 0.5)  # Slight daily variation
        
        for i in range(days):
            date = (current_time + timedelta(days=i)).strftime('%Y-%m-%d')
            
            # Temperature varies by day with a slight trend
            daily_temp = base_temp + (temp_trend * i) + random.uniform(-2, 2)
            
            # Select weather condition based on probabilities
            conditions = list(self.weather_conditions.keys())
            probabilities = list(self.weather_conditions.values())
            condition = random.choices(conditions, probabilities)[0]
            
            # Adjust humidity based on condition
            if condition in ['Light Rain', 'Moderate Rain', 'Heavy Rain', 'Thunderstorm']:
                humidity = random.randint(80, 95)
            elif condition == 'Foggy':
                humidity = random.randint(70, 85)
            else:
                humidity = random.randint(40, 70)
            
            daily_forecast.append({
                'date': date,
                'condition': condition,
                'temp_c_max': round(daily_temp + random.uniform(2, 5), 1),
                'temp_c_min': round(daily_temp - random.uniform(2, 5), 1),
                'humidity': humidity,
                'wind_speed_kmh': round(random.uniform(0, 30), 1),
                'precipitation_chance': random.randint(0, 100) if 'Rain' in condition else random.randint(0, 30),
                'precipitation_mm': round(random.uniform(0, 15), 1) if 'Rain' in condition else 0
            })
        
        return {
            'location': self._normalize_location(location),
            'forecast_days': daily_forecast,
            'data_source': 'synthetic',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def get_current_weather(self, location: str) -> Dict[str, Any]:
        """
        Get current weather for a location.
        
        Args:
            location (str): Location name
            
        Returns:
            dict: Weather data
        """
        try:
            # Current conditions do not need a full week of forecast, and asking
            # for one only made shorter live payloads refetch on every call.
            payload = self._payload_for(location, days=1)
            return dict(payload["current"])
        except Exception as e:
            logger.error(f"Error getting weather data for {location}: {str(e)}")
            raise

    def get_weather_forecast(self, location: str, days: int = 5) -> Dict[str, Any]:
        """
        Get weather forecast for a location.
        
        Args:
            location (str): Location name
            days (int): Number of days to forecast
            
        Returns:
            dict: Forecast data
        """
        try:
            days = min(max(1, days), 7)  # Limit to 1-7 days
            payload = self._payload_for(location, days=days)
            forecast_days = [dict(day) for day in (payload.get("forecast_days") or [])[:days]]
            return {
                "forecast_data": {
                    "location": self._normalize_location(location),
                    "forecast_days": forecast_days,
                    "data_source": payload.get("data_source", "synthetic"),
                    "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                }
            }
        except Exception as e:
            logger.error(f"Error getting forecast data for {location}: {str(e)}")
            raise

    def get_crop_weather_advice(self, location: str, crop: str) -> Dict[str, Any]:
        """
        Get crop-specific weather advice for a location.
        
        Args:
            location (str): Location name
            crop (str): Crop name
            
        Returns:
            dict: Weather advice data
        """
        try:
            # Normalize crop name
            crop = crop.lower().strip()
            
            # Get current weather
            weather = self.get_current_weather(location)
            
            # Get crop preferences
            crop_info = self.crop_weather_advice.get(crop)
            if not crop_info:
                return {
                    'found': False,
                    'message': f"No weather advice available for crop: {crop}",
                    'weather_data': weather
                }
            
            # Analyze conditions
            temp_c = weather['temperature_c']
            ideal_temp_min, ideal_temp_max = crop_info['ideal_temp_range']
            
            advice = []
            
            # Temperature advice
            if temp_c < ideal_temp_min:
                advice.append(f"Current temperature ({temp_c}°C) is below ideal range ({ideal_temp_min}-{ideal_temp_max}°C)")
            elif temp_c > ideal_temp_max:
                advice.append(f"Current temperature ({temp_c}°C) is above ideal range ({ideal_temp_min}-{ideal_temp_max}°C)")
            else:
                advice.append(f"Temperature ({temp_c}°C) is within ideal range")
            
            # Humidity advice
            humidity = weather['humidity']
            if crop_info['humidity_preference'] == 'high' and humidity < 70:
                advice.append("Humidity is lower than preferred. Consider irrigation or humidity management.")
            elif crop_info['humidity_preference'] == 'low to moderate' and humidity > 70:
                advice.append("Humidity is higher than preferred. Ensure good air circulation.")
            
            return {
                'found': True,
                'crop': crop,
                'weather_data': weather,
                'crop_preferences': crop_info,
                'advice': advice,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
        except Exception as e:
            logger.error(f"Error getting crop weather advice for {crop} at {location}: {str(e)}")
            raise
    
    def get_weather_for_crop(self, location, crop_name):
        """
        Get weather information with agricultural advice for a specific crop.
        
        Args:
            location (str): Location name
            crop_name (str): Name of the crop
        
        Returns:
            dict: Weather data with crop-specific advice
        """
        # Get current weather
        current_weather = self.get_current_weather(location)
        
        # Get forecast
        forecast = self.get_weather_forecast(location, days=7)
        
        # Get crop advice
        crop_advice = self.get_crop_weather_advice(
            location, 
            crop_name
        )
        
        return {
            'current_weather': current_weather,
            'forecast': forecast,
            'crop_advice': crop_advice
        }
    
    def format_weather_response(self, weather_data, include_forecast=False):
        """Format weather data into a readable response."""
        try:
            response = []
            
            # Add location and current conditions
            response.append(f"Weather in {weather_data.get('location', 'Unknown')}:")
            response.append(f"Current conditions: {weather_data.get('condition', 'Unknown')}")
            response.append(f"Temperature: {weather_data.get('temperature_c', 0)}°C ({weather_data.get('temperature_f', 32)}°F)")
            response.append(f"Humidity: {weather_data.get('humidity', 0)}%")
            response.append(f"Wind: {weather_data.get('wind_speed_kmh', 0)} km/h from {weather_data.get('wind_direction', 'N')}")
            
            if weather_data.get('precipitation_mm', 0) > 0:
                response.append(f"Precipitation: {weather_data.get('precipitation_mm', 0)} mm")
            
            # Add forecast if requested
            if include_forecast and 'forecast' in weather_data:
                response.append("\nForecast:")
                for day in weather_data['forecast'][:3]:  # Show next 3 days
                    response.append(f"\n{day['date']}:")
                    response.append(f"  {day['condition']}")
                    response.append(f"  Temperature: {day['temp_c_min']}°C to {day['temp_c_max']}°C")
                    if day['precipitation_chance'] > 30:
                        response.append(f"  Rain chance: {day['precipitation_chance']}%")
            
            return "\n".join(response)
            
        except Exception as e:
            logger.error(f"Error formatting weather response: {str(e)}")
            return "Sorry, I couldn't format the weather information properly."

    def format_forecast_response(self, forecast_data, days=3):
        """Format forecast data into a readable response."""
        try:
            response = []
            response.append(f"Weather forecast for {forecast_data['location']}:")
            
            for day in forecast_data['forecast_days'][:days]:
                response.append(f"\n{day['date']}:")
                response.append(f"  {day['condition']}")
                response.append(f"  Temperature: {day['temp_c_min']}°C to {day['temp_c_max']}°C")
                response.append(f"  Humidity: {day['humidity']}%")
                if day['precipitation_chance'] > 30:
                    response.append(f"  Rain chance: {day['precipitation_chance']}%")
                if day['precipitation_mm'] > 0:
                    response.append(f"  Expected rainfall: {day['precipitation_mm']} mm")
            
            return "\n".join(response)
            
        except Exception as e:
            logger.error(f"Error formatting forecast response: {str(e)}")
            return "Sorry, I couldn't format the forecast information properly."
    
    def format_crop_weather_advice(self, crop_weather_data):
        """
        Format crop weather advice into a natural language response.
        
        Args:
            crop_weather_data (dict): Crop weather data
        
        Returns:
            str: Formatted crop weather advice
        """
        current = crop_weather_data['current_weather']
        crop_advice = crop_weather_data['crop_advice']
        
        response = f"Weather advisory for {crop_advice['crop']} in {current['location']}:\n\n"
        response += f"{crop_advice['overall_recommendation']}\n\n"
        
        response += f"• {crop_advice['temperature_advice']}\n"
        response += f"• {crop_advice['humidity_advice']}\n"
        response += f"• {crop_advice['precipitation_advice']}\n"
        
        if crop_advice['extreme_conditions']:
            response += "\nWarnings:\n"
            for warning in crop_advice['extreme_conditions']:
                response += f"• {warning}\n"
        
        response += f"\nCrop sensitivity: {crop_advice['crop_sensitivity']}"
        
        return response.strip()
    
    def get_weather_from_query(self, query):
        """
        Extract information and generate a weather response from a query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Response information
        """
        # Extract location from query
        location = self._extract_location_from_query(query)
        
        # Determine if forecast is requested
        forecast_patterns = [
            r'\bforecast\b', r'\btomorrow\b', r'\bnext week\b', 
            r'\bupcoming\b', r'\bexpect\b', r'\bweek\b'
        ]
        is_forecast = any(re.search(pattern, query, re.IGNORECASE) for pattern in forecast_patterns)
        
        # Determine if crop-specific info is requested
        crop_match = None
        for crop in self.crop_weather_advice.keys():
            if re.search(r'\b' + re.escape(crop) + r'\b', query, re.IGNORECASE):
                crop_match = crop
                break
        
        # Get the appropriate weather data
        if crop_match:
            weather_data = self.get_weather_for_crop(location, crop_match)
            response_text = self.format_crop_weather_advice(weather_data)
            data_type = "crop_weather"
        elif is_forecast:
            weather_data = self.get_weather_forecast(location)
            response_text = self.format_forecast_response(weather_data)
            data_type = "forecast"
        else:
            weather_data = self.get_current_weather(location)
            response_text = self.format_weather_response(weather_data, include_forecast=False)
            data_type = "current"
        
        return {
            "response_text": response_text,
            "confidence": 0.9,
            "source": "weather_model",
            "data_type": data_type,
            "location": location,
            "weather_data": weather_data
        }

    def get_weather(self, location: str) -> Dict[str, Any]:
        """
        Get comprehensive weather information for a location.
        
        Args:
            location (str): Location name
            
        Returns:
            dict: Weather information including current conditions and forecast
        """
        # Get current weather
        current_weather = self.get_current_weather(location)
        
        # Get 5-day forecast
        forecast = self.get_weather_forecast(location, days=5)
        
        # Combine the data
        weather_data = {
            'location': location,
            'current': current_weather,
            'forecast': forecast,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_source': 'weather_model'
        }
        
        return weather_data

    #: Words that describe the time or the weather, never a place. The old
    #: patterns turned "will it rain tomorrow" into the place "tomorrow".
    _LOCATION_STOPWORDS = frozenset({
        "weather", "forecast", "temperature", "temp", "rain", "rains",
        "raining", "rainfall", "humidity", "wind", "climate", "today",
        "tomorrow", "tonight", "yesterday", "now", "week", "weekly",
        "next", "this", "coming", "day", "days", "the", "a", "an",
        "is", "are", "will", "it", "be", "there", "like", "how", "what",
        "whats", "tell", "me", "about", "please", "current", "in", "at",
        "for", "near", "of", "and", "to", "do", "does", "i", "my", "we",
        "our",
    })

    @classmethod
    def _clean_location(cls, candidate: str) -> str:
        """Drop leading/trailing time and weather words from a candidate."""
        words = [word for word in re.split(r"[\s,]+", str(candidate or "")) if word]
        def removable(word: str) -> bool:
            return word.lower() in cls._LOCATION_STOPWORDS or word.isdigit()
        while words and removable(words[0]):
            words.pop(0)
        while words and removable(words[-1]):
            words.pop()
        return " ".join(words).strip(" ,")

    def _extract_location_from_query(self, query: str, default_location: Optional[str] = None) -> str:
        """
        Extract location from query string.
        
        Args:
            query (str): Query string containing location
            
        Returns:
            str: Extracted location or default location
        """
        try:
            # Common patterns for location in weather queries
            patterns = [
                r'\b(?:in|at|for|near)\s+([A-Za-z][A-Za-z\s,]*?)(?:\s+(?:weather|temperature|forecast|rain|humidity)\b|$)',
                r'\b([A-Za-z][A-Za-z\s,]*?)\s+(?:weather|temperature|forecast|rain|humidity)\b',
                r'\bweather\s+(?:in|at|for|near)\s+([A-Za-z][A-Za-z\s,]*)',
                r'\bweather\s+of\s+([A-Za-z][A-Za-z\s,]*)',
                r'\bweather\s+(?:like|is)\s+(?:in|at|for|near)\s+([A-Za-z][A-Za-z\s,]*)',
                r'what\'s\s+(?:the\s+)?weather\s+(?:like\s+)?(?:in|at|for|near)\s+([A-Za-z][A-Za-z\s,]*)',
                r'how\'s\s+(?:the\s+)?weather\s+(?:like\s+)?(?:in|at|for|near)\s+([A-Za-z][A-Za-z\s,]*)'
            ]
            
            for pattern in patterns:
                match = re.search(pattern, query, re.IGNORECASE)
                if match:
                    location = self._clean_location(match.group(1))
                    if not location:
                        break
                    return self._normalize_location(location)
            
            return default_location or "New Delhi, India"  # Default location
            
        except Exception as e:
            logger.error(f"Error extracting location from query: {str(e)}")
            return default_location or "New Delhi, India"  # Default location on error


def main():
    """Test the weather model."""
    model = WeatherModel()
    
    # Test current weather
    location = "Mumbai, India"
    print(f"\nCurrent weather in {location}:")
    current_weather = model.get_current_weather(location)
    print(json.dumps(current_weather, indent=2))
    
    # Test weather forecast
    print(f"\nWeather forecast for {location}:")
    forecast = model.get_weather_forecast(location, days=3)
    print(json.dumps(forecast, indent=2))
    
    # Test crop weather advice
    crop_name = "rice"
    print(f"\nWeather advice for {crop_name} in {location}:")
    crop_weather = model.get_weather_for_crop(location, crop_name)
    print(json.dumps(crop_weather['crop_advice'], indent=2))
    
    # Test query interpretation
    test_queries = [
        "What's the weather in Mumbai?",
        "Will it rain tomorrow in Delhi?",
        "Weather forecast for Bangalore next week",
        "Is the weather good for growing wheat in Pune?",
        "Will there be a thunderstorm in Chennai today?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        result = model.get_weather_from_query(query)
        print(f"Response: {result['response_text']}")
        print(f"Location: {result['location']}")
        print(f"Data type: {result['data_type']}")


if __name__ == "__main__":
    main() 