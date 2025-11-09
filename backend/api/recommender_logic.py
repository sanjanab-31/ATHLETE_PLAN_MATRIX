"""
recommender_logic.py
Core model-loading and recommendation functions extracted from Streamlit UI.
The module expects a `models/` folder at the project root (same as original layout).
"""
from pathlib import Path
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel

# Determine models directory relative to repository root
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# Load artifacts
try:
    df_plans = pd.read_csv(MODELS_DIR / "plans_catalog.csv")
except Exception:
    df_plans = pd.DataFrame()

try:
    with open(MODELS_DIR / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
except Exception:
    vectorizer = None

try:
    with open(MODELS_DIR / "athlete_profiles.pkl", "rb") as f:
        athlete_profiles = pickle.load(f)
except Exception:
    athlete_profiles = {}

# --------------------------------------------------------------------------------
# New-dataset support: try to load extended_training_dataset_5000.xlsx if present.
# If found, build athlete profile text vectors using the existing vectorizer (if available)
# and populate `athlete_profiles` mapping Athlete_ID -> vector (sparse row)
# --------------------------------------------------------------------------------
extended_paths = [MODELS_DIR / "extended_training_dataset_5000.xlsx",
                  Path(__file__).resolve().parents[2] / "data" / "raw" / "extended_training_dataset_5000.xlsx"]
df_extended = None
for p in extended_paths:
    try:
        if p.exists():
            df_extended = pd.read_excel(p, engine='openpyxl')
            break
    except Exception:
        df_extended = None

if df_extended is not None and not df_extended.empty:
    # normalize column names (strip/upper)
    df_extended.columns = [c.strip() for c in df_extended.columns]
    # required columns seen in user-provided schema
    required_cols = [
        'Athlete_ID','Age','Gender','Sport','Fitness_Level','Goal','Injury_History',
        'Height_cm','Weight_kg','Avg_Weekly_Training_Hours','Training_Focus',
        'Preferred_Days_Per_Week','Rest_Days','Past_Performance_Score','Improvement_Target_%'
    ]
    # Build textual profile for each athlete using available columns
    if vectorizer is not None:
        profiles = {}
        texts = []
        ids = []
        for _, row in df_extended.iterrows():
            aid = row.get('Athlete_ID') or row.get('Athlete_ID'.lower())
            if pd.isna(aid):
                continue
            aid = str(aid)
            ids.append(aid)
            parts = []
            for col in ['Sport','Goal','Training_Focus','Injury_History','Fitness_Level']:
                v = row.get(col)
                if pd.notna(v):
                    parts.append(str(v))
            # numeric fields as tokens
            if pd.notna(row.get('Past_Performance_Score')):
                parts.append('score:' + str(row.get('Past_Performance_Score')))
            if pd.notna(row.get('Avg_Weekly_Training_Hours')):
                parts.append('hours:' + str(row.get('Avg_Weekly_Training_Hours')))
            text = " ".join(parts)
            texts.append(text)
        try:
            if len(texts) > 0:
                vecs = vectorizer.transform(texts)
                for i, aid in enumerate(ids):
                    athlete_profiles[aid] = vecs[i]
        except Exception:
            # fallback: leave athlete_profiles as-is
            pass


# Safe defaults and derived numeric columns
def _prepare_plans(df):
    df = df.copy()
    if 'duration_min' not in df.columns:
        df['duration_min'] = 45
    if 'intensity' not in df.columns:
        df['intensity'] = 'Moderate'
    if 'focus' not in df.columns:
        df['focus'] = 'Cardio'
    if 'sport' not in df.columns:
        df['sport'] = 'Running'

    intensity_map = {'Low': 0.3, 'Moderate': 0.6, 'High': 1.0}
    df['plan_intensity_score'] = df['intensity'].map(intensity_map).fillna(0.6)
    df['recommended_hours'] = (df['duration_min'] / 60.0).fillna(0.75)
    return df

if not df_plans.empty:
    df_plans = _prepare_plans(df_plans)

# Precompute plan_vectors if vectorizer available
plan_vectors = None
if vectorizer is not None and not df_plans.empty:
    plan_texts = df_plans["sport"].astype(str) + " " + df_plans["focus"].astype(str) + " " + df_plans["intensity"].astype(str)
    try:
        plan_vectors = vectorizer.transform(plan_texts)
    except Exception:
        plan_vectors = None


# Recommendation logic (kept function signature similar to Streamlit version)
def recommend_plans_advanced(athlete_id: str,
                             sport: str,
                             goal: str,
                             focus: str,
                             fitness_level: str,
                             age: int,
                             gender: str,
                             injury: str,
                             weekly_hours: float,
                             available_days: int,
                             target_improvement: float,
                             competition_date: str,
                             preferred_time: str,
                             preferred_start_hour: int = 6,
                             daily_session_hours: float = 1.0,
                             equipment_available: str = "",
                             recent_weekly_hours: float = 0.0,
                             preferred_styles: str = "",
                             injury_severity: str = "None",
                             sleep_hours: float = 7.0,
                             height: float = None,
                             weight: float = None,
                             top_k: int = 7):
    """Return top_k candidate plans as list of dicts (records) and a weekly schedule."""
    if df_plans.empty or vectorizer is None:
        return {
            "error": "Model artifacts not available. Please run modeling notebook to generate artifacts and place them in models/."
        }

    # compute BMI if height & weight provided
    try:
        if height and weight:
            bmi = round(weight / ((height/100)**2), 1)
        else:
            bmi = 24.0
    except Exception:
        bmi = 24.0

    # If recent_weekly_hours provided, prefer it over the form weekly_hours for matching
    if recent_weekly_hours and recent_weekly_hours > 0:
        weekly_hours = float(recent_weekly_hours)

    # candidate filtering
    candidates = df_plans.copy()

    # Injury-safe mapping (soft - remove clearly risky focuses)
    risky = {
        "Knee": ["Agility", "Plyometrics"],
        "Shoulder": ["Overhead Strength", "Heavy Upper"],
        "Back": ["Heavy Deadlift", "High-load Core"]
    }
    if injury != "None" and injury in risky:
        banned = risky[injury]
        candidates = candidates[~candidates['focus'].isin(banned)]

    if fitness_level == "Beginner":
        candidates = candidates[candidates['intensity'].isin(['Low', 'Moderate'])]
    elif fitness_level == "Intermediate":
        candidates = candidates[candidates['intensity'].isin(['Low', 'Moderate', 'High'])]

    if weekly_hours <= 3:
        candidates = candidates[candidates['duration_min'] <= 45]

    if candidates.shape[0] == 0:
        return {"plans": [], "schedule": []}

    # text profile (include equipment and preferred styles to bias content similarity)
    profile_text = f"{sport} {goal} {focus} {fitness_level} gender:{gender} age:{age} injury:{injury} severity:{injury_severity} equipment:{equipment_available} styles:{preferred_styles} hours:{weekly_hours} days:{available_days} target:{target_improvement} time:{preferred_time}"
    try:
        profile_vec = vectorizer.transform([profile_text])
    except Exception:
        profile_vec = None

    plan_texts = candidates['sport'].astype(str) + " " + candidates['focus'].astype(str) + " " + candidates['intensity'].astype(str)
    try:
        plan_vecs = vectorizer.transform(plan_texts)
    except Exception:
        plan_vecs = None

    text_sim = np.zeros(candidates.shape[0])
    if profile_vec is not None and plan_vecs is not None:
        text_sim = cosine_similarity(profile_vec, plan_vecs).flatten()

    # numeric similarity
    athlete_num = np.array([[target_improvement, bmi, weekly_hours]])
    plans_num = candidates[['recommended_hours', 'plan_intensity_score']].fillna(0).copy()
    plans_num['weekly_hours'] = weekly_hours
    plans_num = plans_num[['recommended_hours', 'plan_intensity_score', 'weekly_hours']].values
    try:
        num_sim = rbf_kernel(athlete_num, plans_num, gamma=0.5).flatten()
    except Exception:
        num_sim = np.zeros(candidates.shape[0])

    content_score = 0.7 * text_sim + 0.3 * num_sim

    # business rules
    days_until_comp = None
    try:
        days_until_comp = (pd.to_datetime(competition_date) - pd.Timestamp(pd.Timestamp.now().date())).days
    except Exception:
        days_until_comp = None

    # apply business rules
    adjusted = content_score.copy()
    if days_until_comp is not None and days_until_comp < 14:
        high_idx = candidates['intensity'] == 'High'
        adjusted[high_idx.values] = adjusted[high_idx.values] - 0.6

    # Penalize high intensity more strongly if injury_severity or low sleep
    try:
        high_idx = candidates['intensity'] == 'High'
        if injury_severity == 'Severe':
            adjusted[high_idx.values] = adjusted[high_idx.values] - 1.0
        elif injury_severity == 'Moderate':
            adjusted[high_idx.values] = adjusted[high_idx.values] - 0.8
        elif injury_severity == 'Mild':
            adjusted[high_idx.values] = adjusted[high_idx.values] - 0.4
        # lower tolerance for high intensity when sleep is poor
        if sleep_hours is not None and sleep_hours < 6:
            adjusted[high_idx.values] = adjusted[high_idx.values] - 0.2
    except Exception:
        pass

    if "Endurance" in goal:
        adjusted = adjusted + np.where(candidates['focus'].str.contains("Cardio", case=False), 0.25, 0.0)
    if "Strength" in goal:
        adjusted = adjusted + np.where(candidates['focus'].str.contains("Strength", case=False), 0.25, 0.0)
    if "Speed" in goal:
        adjusted = adjusted + np.where(candidates['focus'].str.contains("Agility", case=False), 0.2, 0.0)
    adjusted = np.maximum(adjusted, 0.0)

    # CF fallback and hybrid
    num_interactions = 0
    try:
        if isinstance(athlete_profiles, dict) and athlete_id in athlete_profiles:
            num_interactions = 10
    except Exception:
        num_interactions = 0

    # adaptive alpha heuristic
    def adaptive_alpha_local(num_interactions=0, weekly_hours=5):
        if num_interactions < 5:
            return 0.25
        if weekly_hours <= 3:
            return 0.35
        if num_interactions < 15:
            return 0.5
        return 0.75

    alpha_use = adaptive_alpha_local(num_interactions, weekly_hours)
    alpha_final = alpha_use

    cf_score = np.ones_like(adjusted) * 3.0
    if adjusted.max() - adjusted.min() > 1e-9:
        content_scaled = (adjusted - adjusted.min()) / (adjusted.max() - adjusted.min()) * 4 + 1
    else:
        content_scaled = np.ones_like(adjusted) * 3.0

    hybrid = alpha_final * cf_score + (1 - alpha_final) * content_scaled

    candidates = candidates.copy()
    candidates['text_score'] = text_sim
    candidates['num_score'] = num_sim
    candidates['content_score'] = content_scaled
    candidates['hybrid_score'] = hybrid

    top = candidates.sort_values('hybrid_score', ascending=False).head(top_k).reset_index(drop=True)

    # create weekly schedule using preferred start hour and session length
    schedule = create_weekly_schedule(
        top,
        available_days=available_days,
        preferred_time=preferred_time,
        preferred_start_hour=preferred_start_hour,
        daily_session_hours=daily_session_hours,
        goal=goal,
    )

    return {"plans": top.to_dict(orient='records'), "schedule": schedule.to_dict(orient='records')}


def create_weekly_schedule(plans_df,
                           available_days=5,
                           preferred_time="Morning",
                           preferred_start_hour: int = 6,
                           daily_session_hours: float = 1.0,
                           goal=""):
    """Generate a weekly schedule.

    Rules:
    - Use preferred_start_hour (0-23) as the fixed start time each selected day.
    - Use daily_session_hours to set Duration (in minutes) for each session (overrides plan durations).
    - If available_days < 7, include a rest day mid-week (Friday) as before.
    """
    if plans_df is None or plans_df.shape[0] == 0:
        return pd.DataFrame([])

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    idxs = np.linspace(0, 6, num=available_days, dtype=int)

    # Build base start_time using preferred_time (AM/PM) and preferred_start_hour (0-23)
    # Interpret preferred_start_hour as 0-23; ignore preferred_time if hour already 0-23.
    try:
        hour = int(preferred_start_hour) if preferred_start_hour is not None else (6 if preferred_time == "Morning" else 18)
        start_time = pd.to_datetime(f"{hour:02d}:00")
    except Exception:
        start_time = pd.to_datetime("06:00")

    session_duration_min = int(max(0, float(daily_session_hours)) * 60)

    schedule = []
    for slot_i, plan_idx in enumerate(idxs):
        if plan_idx >= len(plans_df):
            plan_row = plans_df.iloc[slot_i % len(plans_df)]
        else:
            plan_row = plans_df.iloc[plan_idx]

        # Use user-provided session duration if available, else fall back to plan-based heuristics
        if session_duration_min > 0:
            duration = session_duration_min
        else:
            if plan_row.get('intensity') == 'High':
                duration = int(np.random.choice([45, 60]))
            elif plan_row.get('intensity') == 'Moderate':
                duration = int(np.random.choice([30, 45]))
            else:
                duration = int(np.random.choice([20, 30, 40]))

        # avoid back-to-back high intensity: if previous was high, make this moderate/low by capping duration
        if schedule and schedule[-1]['Intensity'] == 'High' and plan_row.get('intensity') == 'High':
            duration = min(duration, 40)

        exercise = f"{plan_row.get('focus', '')} Training"
        day_name = days[slot_i]
        schedule.append({
            "Day": day_name,
            "Time": start_time.strftime('%I:%M %p'),
            "Workout Focus": plan_row.get('focus', ''),
            "Exercise": exercise,
            "Duration (min)": duration,
            "Intensity": plan_row.get('intensity', ''),
            "Notes": f"Reason: matches goal '{goal}'. Confidence: {round(plan_row.get('hybrid_score', 0)*20,1)}%"
        })

    # Insert a rest day (if available_days < 7, rest days are implied)
    if available_days < 7 and len(schedule) > 0:
        rest_index = min(4, len(schedule)-1)
        schedule[rest_index] = {"Day": "Friday", "Time": "-", "Workout Focus": "Rest", "Exercise": "-", 
                                "Duration (min)": "-", "Intensity": "-", "Notes": "Active recovery day."}

    return pd.DataFrame(schedule)
