# src/ui/app.py — Streamlit UI for Personalized Training Plan Recommender (Advanced)
import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel
from datetime import datetime, timedelta, date
from pathlib import Path

# ======================================
# 1. Load Model Artifacts (Safe Version)
# ======================================
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

try:
    df_plans = pd.read_csv(MODELS_DIR / "plans_catalog.csv")

    with open(MODELS_DIR / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(MODELS_DIR / "athlete_profiles.pkl", "rb") as f:
        athlete_profiles = pickle.load(f)

    # Ensure essential columns exist and fill sensible defaults if missing
    if 'duration_min' not in df_plans.columns:
        df_plans['duration_min'] = 45
    if 'intensity' not in df_plans.columns:
        df_plans['intensity'] = 'Moderate'
    if 'focus' not in df_plans.columns:
        df_plans['focus'] = 'Cardio'
    if 'sport' not in df_plans.columns:
        df_plans['sport'] = 'Running'

    # Map intensity to a numeric score for numeric similarity (0-1)
    intensity_map = {'Low': 0.3, 'Moderate': 0.6, 'High': 1.0}
    df_plans['plan_intensity_score'] = df_plans['intensity'].map(intensity_map).fillna(0.6)
    # recommended_hours (optional) — approximate from duration
    df_plans['recommended_hours'] = (df_plans['duration_min'] / 60.0).fillna(0.75)

    # Create plan_vectors once at load time (text features)
    plan_vectors = vectorizer.transform(
        df_plans["sport"].astype(str) + " " + df_plans["focus"].astype(str) + " " + df_plans["intensity"].astype(str)
    )

except Exception as e:
    st.error(f"⚠️ Model or data files not found. Please check your models folder.\n\nDetails: {e}")
    st.stop()

# # Small confirmation in sidebar
# st.sidebar.success("Models loaded from: " + str(MODELS_DIR))

# ======================================
# 2. Streamlit UI Layout - Advanced Inputs
# ======================================
st.set_page_config(page_title="🏋️ Personalized Training Plan Recommender", layout="wide")
st.title("🏋️ Personalized Training Plan Generator — Advanced")
st.markdown("Fill your details below. The recommender uses rules + content similarity to generate a safe, personalized weekly schedule.")

with st.form("advanced_input_form"):
    st.subheader("🏃 Athlete Profile Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        athlete_id = st.text_input("Athlete ID", "A0001")
        age = st.number_input("Age", min_value=12, max_value=80, value=25)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        height = st.number_input("Height (cm)", min_value=100, max_value=220, value=175)
    with col2:
        weight = st.number_input("Weight (kg)", min_value=35, max_value=150, value=70)
        injury = st.selectbox("Injury History", ["None", "Knee", "Shoulder", "Back", "Ankle"])
        weekly_hours = st.slider("Weekly Training Hours", 1, 20, 5)
        available_days = st.slider("Available Days per Week", 1, 7, 5)
    with col3:
        goal = st.selectbox("Training Goal", [
            "Improve Endurance", "Build Strength", "Improve Speed", "Weight Loss", "Injury Recovery"
        ])
        target_improvement = st.number_input("Target Improvement (%)", min_value=1, max_value=100, value=10)
        competition_date = st.date_input("Next Competition Date", value=(date.today() + timedelta(days=90)))
        preferred_time = st.selectbox("Preferred Workout Time", ["Morning", "Evening"])

    st.divider()
    st.subheader("⚙️ Training Context")

    sport = st.selectbox("Sport", sorted(df_plans['sport'].unique()))
    fitness_level = st.radio("Fitness Level", ["Beginner", "Intermediate", "Advanced"], horizontal=True)
    focus = st.selectbox("Preferred Focus", ["Cardio", "Strength", "Agility", "Flexibility", "Skill Drills"])
    alpha = st.slider("Balance Between Models (α) — lower = content, higher = CF", 0.0, 1.0, 0.6, 0.1)
    submit = st.form_submit_button("Generate Advanced Weekly Plan 🚀")

# ======================================
# 3. Helper functions (filters, rules, scoring)
# ======================================
def filter_plans(df_plans_local, injury, fitness_level, weekly_hours):
    df = df_plans_local.copy()

    # Injury-safe mapping (soft - remove clearly risky focuses)
    risky = {
        "Knee": ["Agility", "Plyometrics"],
        "Shoulder": ["Overhead Strength", "Heavy Upper"],
        "Back": ["Heavy Deadlift", "High-load Core"]
    }
    if injury != "None" and injury in risky:
        banned = risky[injury]
        df = df[~df['focus'].isin(banned)]

    # Fitness-based intensity cap
    if fitness_level == "Beginner":
        df = df[df['intensity'].isin(['Low', 'Moderate'])]
    elif fitness_level == "Intermediate":
        df = df[df['intensity'].isin(['Low', 'Moderate', 'High'])]
    # Advanced: keep all

    # Weekly_hours: prefer shorter workouts if hours low (soft filter)
    if weekly_hours <= 3:
        df = df[df['duration_min'] <= 45]

    return df.reset_index(drop=True)

def adaptive_alpha(num_interactions=0, weekly_hours=5):
    # Heuristic: if few interactions, favor content-based (lower alpha)
    if num_interactions < 5:
        return 0.25
    if weekly_hours <= 3:
        # less time -> rely more on content suggestions
        return 0.35
    if num_interactions < 15:
        return 0.5
    return 0.75

def apply_business_rules(scores, df_candidates, injury, days_until_comp, goal_text):
    # scores: numpy array aligned with df_candidates
    adjusted = scores.copy()

    # penalty for high-intensity close to competition (<14 days)
    if days_until_comp is not None and days_until_comp < 14:
        high_idx = df_candidates['intensity'] == 'High'
        adjusted[high_idx.values] = adjusted[high_idx.values] - 0.6

    # bonus if focus matches goal (simple keyword check)
    if "Endurance" in goal_text:
        adjusted = adjusted + np.where(df_candidates['focus'].str.contains("Cardio", case=False), 0.25, 0.0)
    if "Strength" in goal_text:
        adjusted = adjusted + np.where(df_candidates['focus'].str.contains("Strength", case=False), 0.25, 0.0)
    if "Speed" in goal_text:
        adjusted = adjusted + np.where(df_candidates['focus'].str.contains("Agility", case=False), 0.2, 0.0)

    # ensure no negatives
    adjusted = np.maximum(adjusted, 0.0)
    return adjusted

# ======================================
# 4. Main recommendation function (explicit args)
# ======================================
def recommend_plans_advanced(athlete_id,
                             sport,
                             goal,
                             focus,
                             fitness_level,
                             age,
                             gender,
                             injury,
                             weekly_hours,
                             available_days,
                             target_improvement,
                             competition_date,
                             preferred_time,
                             top_k=7):
    # Compute BMI
    try:
        bmi = round(weight / ((height/100)**2), 1)
    except Exception:
        bmi = 24.0

    # 1) candidate filtering
    candidates = filter_plans(df_plans, injury, fitness_level, weekly_hours)

    if candidates.shape[0] == 0:
        return pd.DataFrame([])  # nothing safe to recommend

    # 2) build rich profile text for TF-IDF
    profile_text = f"{sport} {goal} {focus} {fitness_level} gender:{gender} age:{age} injury:{injury} hours:{weekly_hours} days:{available_days} target:{target_improvement} time:{preferred_time}"
    profile_vec = vectorizer.transform([profile_text])

    # 3) text similarity against candidate plans
    plan_texts = candidates['sport'].astype(str) + " " + candidates['focus'].astype(str) + " " + candidates['intensity'].astype(str)
    plan_vecs = vectorizer.transform(plan_texts)
    text_sim = cosine_similarity(profile_vec, plan_vecs).flatten()

    # 4) numeric similarity (athlete numeric vs plan numeric)
    # 4) numeric similarity (athlete numeric vs plan numeric)
# Ensure both have the same number of features (3)
    athlete_num = np.array([[target_improvement, bmi, weekly_hours]])

    # Add weekly_hours as third column for plans to match shape
    plans_num = candidates[['recommended_hours', 'plan_intensity_score']].fillna(0).copy()
    plans_num['weekly_hours'] = weekly_hours  # same value repeated for all, just to match dimensions

    plans_num = plans_num[['recommended_hours', 'plan_intensity_score', 'weekly_hours']].values

    # Now compute kernel similarity safely
    num_sim = rbf_kernel(athlete_num, plans_num, gamma=0.5).flatten()
 # 0-1 similarity

    # 5) combine content score
    content_score = 0.7 * text_sim + 0.3 * num_sim

    # 6) business rule adjustments (competition proximity)
    days_until_comp = None
    try:
        days_until_comp = (pd.to_datetime(competition_date) - pd.Timestamp(date.today())).days
    except Exception:
        days_until_comp = None

    content_score = apply_business_rules(content_score, candidates, injury, days_until_comp, goal)

    # 7) hybrid: combine with CF score if available (we use simple fallback CF neutral)
    # Determine adaptive alpha
    # num_interactions inferred by presence in athlete_profiles (simple proxy)
    num_interactions = 0
    if athlete_id in athlete_profiles:
        # if stored as dict of vectors, assume some non-zero interactions
        num_interactions = 10

    alpha_use = adaptive_alpha(num_interactions, weekly_hours)
    # If alpha slider from UI is provided, blend with adaptive alpha (user can influence)
    alpha_final = float(alpha) * 0.5 + float(alpha_use) * 0.5

    cf_score = np.ones_like(content_score) * 3.0  # neutral CF fallback

    # scale content to 1-5
    content_scaled = (content_score - content_score.min()) / (content_score.max() - content_score.min() + 1e-9) * 4 + 1

    hybrid = alpha_final * cf_score + (1 - alpha_final) * content_scaled

    candidates = candidates.copy()
    candidates['text_score'] = text_sim
    candidates['num_score'] = num_sim
    candidates['content_score'] = content_scaled
    candidates['hybrid_score'] = hybrid

    top = candidates.sort_values('hybrid_score', ascending=False).head(top_k).reset_index(drop=True)
    return top

# ======================================
# 5. Schedule creation
# ======================================
def create_weekly_schedule(plans_df, available_days=5, preferred_time="Morning"):
    if plans_df is None or plans_df.shape[0] == 0:
        return pd.DataFrame([])

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    # limit to available_days: pick evenly spread indices
    idxs = np.linspace(0, 6, num=available_days, dtype=int)
    start_time = datetime.strptime("06:00", "%H:%M") if preferred_time == "Morning" else datetime.strptime("18:00", "%H:%M")

    schedule = []
    for slot_i, plan_idx in enumerate(idxs):
        if plan_idx >= len(plans_df):
            # if fewer plans than slots, cycle through top plans
            plan_row = plans_df.iloc[slot_i % len(plans_df)]
        else:
            plan_row = plans_df.iloc[plan_idx]

        # select reasonable duration based on intensity and weekly_hours heuristics
        if plan_row['intensity'] == 'High':
            duration = np.random.choice([45, 60])
        elif plan_row['intensity'] == 'Moderate':
            duration = np.random.choice([30, 45])
        else:
            duration = np.random.choice([20, 30, 40])

        # avoid back-to-back high intensity: if previous was high, make this moderate/low
        if schedule and schedule[-1]['Intensity'] == 'High' and plan_row['intensity'] == 'High':
            duration = min(duration, 40)

        exercise = f"{plan_row['focus']} Training"
        day_name = days[slot_i]
        schedule.append({
            "Day": day_name,
            "Time": (start_time + timedelta(minutes=slot_i * 30)).strftime("%I:%M %p"),
            "Workout Focus": plan_row['focus'],
            "Exercise": exercise,
            "Duration (min)": duration,
            "Intensity": plan_row['intensity'],
            "Notes": f"Reason: matches goal '{goal}'. Confidence: {round(plan_row['hybrid_score']*20,1)}%"
        })

    # Insert a rest day (if available_days < 7, rest days are implied)
    if available_days < 7:
        # ensure at least one rest day; place it mid-week
        rest_index = min(4, len(schedule)-1)
        schedule[rest_index] = {"Day": "Friday", "Time": "-", "Workout Focus": "Rest", "Exercise": "-", 
                                "Duration (min)": "-", "Intensity": "-", "Notes": "Active recovery day."}

    return pd.DataFrame(schedule)

# ======================================
# 6. Display Output (hooked to form)
# ======================================
if submit:
    st.subheader(f"📅 Advanced Weekly Training Plan for {athlete_id}")

    recs = recommend_plans_advanced(
        athlete_id=athlete_id,
        sport=sport,
        goal=goal,
        focus=focus,
        fitness_level=fitness_level,
        age=age,
        gender=gender,
        injury=injury,
        weekly_hours=weekly_hours,
        available_days=available_days,
        target_improvement=target_improvement,
        competition_date=competition_date,
        preferred_time=preferred_time,
        top_k=7
    )

    if recs is None or recs.shape[0] == 0:
        st.warning("No safe plans found given the constraints. Try lowering restrictions (e.g., change injury option) or broaden preferences.")
    else:
        weekly_plan = create_weekly_schedule(recs, available_days=available_days, preferred_time=preferred_time)
        st.dataframe(weekly_plan, use_container_width=True)

        # Offer download as Excel
        def convert_df_to_excel(df):
            return df.to_excel(index=False, engine='openpyxl')

        try:
            excel_bytes = convert_df_to_excel(weekly_plan)
            st.download_button(label="📥 Download Weekly Plan (Excel)", data=excel_bytes, file_name=f"Weekly_Plan_{athlete_id}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            # fallback: csv
            st.download_button(label="📥 Download Weekly Plan (CSV)", data=weekly_plan.to_csv(index=False).encode('utf-8'), file_name=f"Weekly_Plan_{athlete_id}.csv", mime="text/csv")

        st.success("✅ Advanced weekly plan generated successfully!")

    # ======================
    # Model Accuracy / Metrics
    # ======================
    try:
        reports_dir = MODELS_DIR.parent / "reports"
        metrics_file = reports_dir / "model_evaluation_report.csv"

        st.subheader("📊 Model Evaluation & Accuracy")

        if metrics_file.exists():
            df_metrics = pd.read_csv(metrics_file)
            st.markdown("**Saved evaluation report** (from notebooks/04_evaluation.ipynb)")
            st.dataframe(df_metrics, use_container_width=True)

            # Show key summary numbers if present
            numeric_cols = [c for c in df_metrics.columns if any(x in c.lower() for x in ["rmse", "precision", "recall"])]
            if numeric_cols:
                cols = st.columns(len(numeric_cols))
                for c, col in zip(numeric_cols, cols):
                    try:
                        val = float(df_metrics[c].iloc[0])
                        col.metric(label=c, value=round(val, 4))
                    except Exception:
                        col.write(c)
        else:
            st.info("No saved evaluation report found in reports/model_evaluation_report.csv. Run the evaluation notebook first to generate a full report.")

            if st.button("Compute quick proxy metrics (fast)"):
                # Lightweight proxy: average top-1 content similarity between athlete profiles and plans
                try:
                    # athlete_profiles may be a dict or array-like
                    profiles = None
                    if isinstance(athlete_profiles, dict):
                        vals = list(athlete_profiles.values())
                    else:
                        vals = athlete_profiles

                    # convert list of vectors to 2D array / sparse matrix
                    from scipy import sparse
                    if hasattr(vals, "__len__") and len(vals) > 0:
                        if sparse.issparse(vals[0]):
                            profiles_mat = sparse.vstack(vals)
                        else:
                            profiles_mat = np.vstack([v.toarray().ravel() if hasattr(v, "toarray") else np.asarray(v).ravel() for v in vals])
                    else:
                        st.warning("No athlete profiles available to compute proxy metrics.")
                        profiles_mat = None

                    if profiles_mat is not None:
                        sims = cosine_similarity(profiles_mat, plan_vectors)
                        top1 = sims.max(axis=1)
                        avg_top1 = float(np.mean(top1))
                        st.metric("Avg top-1 content similarity (proxy)", round(avg_top1, 4))
                        st.caption("This is a fast proxy metric (content-based) and not a full RMSE/Precision evaluation. For full metrics, run notebooks/04_evaluation.ipynb to produce a detailed report.")
                except Exception as e:
                    st.error(f"Could not compute quick metrics: {e}")
    except Exception as e:
        st.warning(f"Metrics panel unavailable: {e}")

st.markdown("---")
