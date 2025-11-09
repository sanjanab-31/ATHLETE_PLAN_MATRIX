from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pandas as pd

from .recommender_logic import recommend_plans_advanced

app = FastAPI(title="Personalized Training Plan Recommender API")

# Allow CORS for local development
origins = ["http://localhost", "http://localhost:8000", "http://localhost:8501", "http://localhost:3000", "*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic model for input
class AthleteInput(BaseModel):
    athlete_id: Optional[str] = "A0001"
    age: int
    gender: str
    fitness_level: str
    sport: str
    injury: str
    goal: str
    target_improvement: Optional[float] = 10.0
    weekly_hours: Optional[float] = 5.0
    available_days: Optional[int] = 5
    competition_date: Optional[str] = None
    preferred_time: Optional[str] = "Morning"
    preferred_start_hour: Optional[int] = 6
    daily_session_hours: Optional[float] = 1.0
    equipment_available: Optional[str] = ""
    recent_weekly_hours: Optional[float] = 0.0
    preferred_styles: Optional[str] = ""
    injury_severity: Optional[str] = "None"
    sleep_hours: Optional[float] = 7.0
    height: Optional[float] = None
    weight: Optional[float] = None
    top_k: Optional[int] = 7

@app.post("/recommend")
async def recommend(payload: AthleteInput):
    """Return recommendations and a weekly schedule."""
    result = recommend_plans_advanced(
        athlete_id=payload.athlete_id,
        sport=payload.sport,
        goal=payload.goal,
        focus=payload.goal,  # simpler mapping; frontend can supply focus separately if desired
        fitness_level=payload.fitness_level,
        age=payload.age,
        gender=payload.gender,
        injury=payload.injury,
        weekly_hours=payload.weekly_hours,
        available_days=payload.available_days,
        target_improvement=payload.target_improvement,
        competition_date=payload.competition_date or "",
        preferred_time=payload.preferred_time,
        preferred_start_hour=payload.preferred_start_hour,
        daily_session_hours=payload.daily_session_hours,
    equipment_available=payload.equipment_available,
    recent_weekly_hours=payload.recent_weekly_hours,
    preferred_styles=payload.preferred_styles,
    injury_severity=payload.injury_severity,
    sleep_hours=payload.sleep_hours,
        height=payload.height,
        weight=payload.weight,
        top_k=payload.top_k,
    )
    # For a clean frontend UX we return only the generated weekly schedule by default.
    # The schedule is a list of dicts (rows). Keep error information if present.
    if isinstance(result, dict) and "error" in result:
        return result
    if isinstance(result, dict) and "schedule" in result:
        return {"schedule": result["schedule"]}
    # fallback: return original result
    return result

@app.get("/report")
async def get_report():
    models_dir = Path(__file__).resolve().parents[2] / "reports"
    file = models_dir / "model_evaluation_report.csv"
    if file.exists():
        df = pd.read_csv(file)
        return {"report": df.to_dict(orient='records')}
    return {"report": []}
