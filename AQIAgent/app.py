from flask import Flask, render_template, request, jsonify
from dataclasses import dataclass
from typing import Dict, Optional
from pydantic import BaseModel, Field
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from firecrawl import FirecrawlApp
from dotenv import load_dotenv
import os
import time

# -------------------------------------------------------------
# Load environment variables
# -------------------------------------------------------------
load_dotenv()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -------------------------------------------------------------
# Flask app setup
# -------------------------------------------------------------
app = Flask(__name__)

# -------------------------------------------------------------
# Models and Data Classes
# -------------------------------------------------------------
class AQIResponse(BaseModel):
    success: bool
    data: Dict[str, float]
    status: str
    expiresAt: Optional[str] = Field(default=None, alias='expires_at')

class ExtractSchema(BaseModel):
    aqi: float = Field(description="Air Quality Index")
    temperature: float = Field(description="Temperature in degrees Celsius")
    humidity: float = Field(description="Humidity percentage")
    wind_speed: float = Field(description="Wind speed in kilometers per hour")
    pm25: float = Field(description="Particulate Matter 2.5 micrometers")
    pm10: float = Field(description="Particulate Matter 10 micrometers")
    co: float = Field(description="Carbon Monoxide level")

@dataclass
class UserInput:
    city: str
    state: str
    country: str
    medical_conditions: Optional[str]
    planned_activity: str


# -------------------------------------------------------------
# AQI Analyzer Class
# -------------------------------------------------------------
class AQIAnalyzer:
    def __init__(self, firecrawl_key: str) -> None:
        self.firecrawl = FirecrawlApp(api_key=firecrawl_key)

    def _format_url(self, country: str, state: str, city: str) -> str:
        country_clean = country.lower().replace(' ', '-')
        city_clean = city.lower().replace(' ', '-')
        if not state or state.lower() == 'none':
            return f"https://www.aqi.in/dashboard/{country_clean}/{city_clean}"
        state_clean = state.lower().replace(' ', '-')
        return f"https://www.aqi.in/dashboard/{country_clean}/{state_clean}/{city_clean}"

    def fetch_aqi_data(self, city: str, state: str, country: str) -> Dict[str, float]:
        """Fetch AQI data from Firecrawl"""
        try:
            url = self._format_url(country, state, city)
            start_time = time.perf_counter()

            # Restrict crawl to a single page (performance)
            response = self.firecrawl.extract(
                urls=[url],
                prompt='Extract the current AQI, temperature, humidity, wind speed, PM2.5, PM10, and CO levels from the page.',
                schema=ExtractSchema.model_json_schema()
            )

            elapsed = time.perf_counter() - start_time
            print(f"[INFO] Firecrawl took {elapsed:.2f}s for {url}")

            #aqi_response = AQIResponse(**response)
            aqi_response = AQIResponse(**response.model_dump(by_alias=True))
            if not aqi_response.success:
                raise ValueError(f"Failed to fetch AQI data: {aqi_response.status}")
            return aqi_response.data

        except Exception as e:
            print(f"[ERROR] Firecrawl failed: {e}")
            return {
                'aqi': 0, 'temperature': 0, 'humidity': 0, 'wind_speed': 0,
                'pm25': 0, 'pm10': 0, 'co': 0
            }


# -------------------------------------------------------------
# Health Recommendation Agent
# -------------------------------------------------------------
class HealthRecommendationAgent:
    def __init__(self, openai_key: str) -> None:
        self.agent = Agent(
            model=OpenAIChat(id="gpt-4o", api_key=openai_key)
        )

    def get_recommendations(self, aqi_data: Dict[str, float], user_input: UserInput) -> str:
        prompt = f"""
        Based on air quality in {user_input.city}, {user_input.state}, {user_input.country}:
        - AQI: {aqi_data['aqi']}
        - PM2.5: {aqi_data['pm25']} µg/m³
        - PM10: {aqi_data['pm10']} µg/m³
        - CO: {aqi_data['co']} ppb
        - Temperature: {aqi_data['temperature']}°C
        - Humidity: {aqi_data['humidity']}%
        - Wind Speed: {aqi_data['wind_speed']} km/h

        User info:
        - Medical Conditions: {user_input.medical_conditions or 'None'}
        - Planned Activity: {user_input.planned_activity}

        Please provide:
        1. Impact on health
        2. Safety precautions
        3. Advisability of activity
        4. Suggested timing for the activity
        """

        start_time = time.perf_counter()
        response = self.agent.run(prompt)
        print(f"[INFO] OpenAI took {time.perf_counter() - start_time:.2f}s")
        return response.content


# -------------------------------------------------------------
# Route Handlers
# -------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        city = request.form['city']
        state = request.form.get('state', '')
        country = request.form.get('country', 'India')
        medical_conditions = request.form.get('medical_conditions', '')
        planned_activity = request.form['planned_activity']

        user_input = UserInput(city, state, country, medical_conditions, planned_activity)
        aqi_analyzer = AQIAnalyzer(FIRECRAWL_API_KEY)
        health_agent = HealthRecommendationAgent(OPENAI_API_KEY)

        print("[INFO] Fetching AQI data...")
        aqi_data = aqi_analyzer.fetch_aqi_data(city, state, country)

        print("[INFO] Getting recommendations...")
        recommendations = health_agent.get_recommendations(aqi_data, user_input)

        return render_template('index.html',
                               result=recommendations,
                               aqi_data=aqi_data,
                               city=city,
                               state=state,
                               country=country)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# -------------------------------------------------------------
# Run Server
# -------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
