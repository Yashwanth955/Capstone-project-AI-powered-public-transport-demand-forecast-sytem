import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import xgboost as xgb
from datetime import timedelta
import random

# -----------------------------------------------------------------------------
# 1. Configuration & Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart City Transport Command Center",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark Enterprise Theme
st.markdown("""
<style>
    /* Global Background & Font */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* KPI Cards */
    div[data-testid="metric-container"] {
        background-color: #1F2937;
        border: 1px solid #374151;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border-color: #60A5FA;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #E5E7EB !important;
        font-weight: 600;
    }
    
    /* Tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #374151;
        border-radius: 8px;
    }
    
    /* Alerts */
    .alert-box {
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 10px;
        font-weight: 500;
        border-left: 4px solid;
    }
    .alert-critical {
        background-color: #451a1a;
        color: #fecaca;
        border-color: #ef4444;
    }
    .alert-warning {
        background-color: #422006;
        color: #fde68a;
        border-color: #f59e0b;
    }
    .alert-success {
        background-color: #064E3B;
        color: #D1FAE5;
        border-color: #10B981;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Data & Model Loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/daily_dataset.csv')
        df['operating_day'] = pd.to_datetime(df['operating_day'])
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_model():
    try:
        model = joblib.load('model/global_daily_xgb_model.pkl')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

df = load_data()
model = load_model()

df['line_id'] = pd.to_numeric(df['line_id'], errors='coerce')
df = df.dropna(subset=['line_id'])
df['line_id'] = df['line_id'].astype(int)

if model is not None and hasattr(model, 'feature_names_in_'):
    FEATURE_COLS = list(model.feature_names_in_)
else:
    FEATURE_COLS = DEFAULT_FEATURE_COLS

# -----------------------------------------------------------------------------
# 3. Robust Feature Engineering Engine
# -----------------------------------------------------------------------------
# Define the full list of features (fallback if model doesn't expose names)
DEFAULT_FEATURE_COLS = [
    'line_id',
    'lag_1', 'lag_7', 'rolling_7',
    'day_of_week', 'is_weekend', 'month', 'day_index',
    'lag_2', 'lag_3', 'lag_14',
    'rolling_3', 'rolling_14',
    'dow_sin', 'dow_cos',
    'is_holiday', 'weekend_route_interaction'
]

# Base date for day_index calculation (inferred from dataset)
START_DATE = pd.Timestamp("2021-07-10")

def calculate_rolling(history_series, window):
    """Safely calculate rolling mean for a single point"""
    if len(history_series) == 0:
        return 0
    # Take last 'window' days
    return history_series.tail(window).mean()

def get_features_for_date(target_date, history_df, line_id):
    """
    Reconstructs ALL 17 features required by the model for a specific date.
    This ensures the model receives exactly what it was trained on.
    """
    # 1. Filter history for this line
    line_history = history_df[history_df['line_id'] == line_id].sort_values('operating_day')
    
    # 2. Basic Date Features
    day_of_week = target_date.dayofweek
    is_weekend = 1 if day_of_week >= 5 else 0
    month = target_date.month
    day_index = (target_date - START_DATE).days
    
    dow_sin = np.sin(day_of_week * (2 * np.pi / 7))
    dow_cos = np.cos(day_of_week * (2 * np.pi / 7))
    
    is_holiday = 0 # Default assumption for forecast
    weekend_route_interaction = is_weekend * line_id
    
    # 3. Lag Features (Recursive Lookup)
    def get_lag(n):
        target_day = target_date - timedelta(days=n)
        row = line_history[
            line_history['operating_day'].dt.date == target_day.date()
        ]
        if not row.empty:
            return row['passengers'].values[0]
        else:
            # Fallback strategy: Use mean of history if lag is too far back (or missing)
            return line_history['passengers'].mean() if not line_history.empty else 0

    lag_1 = get_lag(1)
    lag_2 = get_lag(2)
    lag_3 = get_lag(3)
    lag_7 = get_lag(7)
    lag_14 = get_lag(14)
    
    # 4. Rolling Features
    # We need the values strictly BEFORE the target date
    # Get all past passengers
    past_passengers = line_history[line_history['operating_day'] < target_date]['passengers']
    
    rolling_3 = calculate_rolling(past_passengers, 3)
    rolling_7 = calculate_rolling(past_passengers, 7)
    rolling_14 = calculate_rolling(past_passengers, 14)
    
    # 5. Assemble DataFrame
    features = pd.DataFrame([{
        'line_id': line_id,
        'lag_1': lag_1,
        'lag_7': lag_7,
        'rolling_7': rolling_7,
        'day_of_week': day_of_week,
        'is_weekend': is_weekend,
        'month': month,
        'day_index': day_index,
        'lag_2': lag_2,
        'lag_3': lag_3,
        'lag_14': lag_14,
        'rolling_3': rolling_3,
        'rolling_14': rolling_14,
        'dow_sin': dow_sin,
        'dow_cos': dow_cos,
        'is_holiday': is_holiday,
        'weekend_route_interaction': weekend_route_interaction
    }])
    
    # Ensure column order matches model expectations
    return features.reindex(columns=FEATURE_COLS, fill_value=0)

# -----------------------------------------------------------------------------
# 4. Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("🎛️ Control Panel")
    
    st.subheader("External Context")
    weather_condition = st.selectbox("Current Weather", ["Clear", "Rain", "Snow", "Storm"])
    
    weather_impact = {"Clear": 1.0, "Rain": 1.15, "Snow": 0.85, "Storm": 0.60}
    weather_multiplier = weather_impact[weather_condition]
    
    st.subheader("Simulation")
    event_spike = st.toggle("Simulate Major Event", value=False)
    event_multiplier = 1.3 if event_spike else 1.0
    
    # Line Selection
    if not df.empty:
        available_lines = sorted(df['line_id'].unique())
        selected_line = st.selectbox("Select Line ID", available_lines, index=0)
    else:
        selected_line = 1
        
    st.markdown("---")
    st.caption("System Status: Online 🟢")

# -----------------------------------------------------------------------------
# 5. Forecasting Logic (Past & Future)
# -----------------------------------------------------------------------------
forecast_df = pd.DataFrame()
past_df = pd.DataFrame()

if not df.empty and model:
    # --- A. Past Validation (Last 30 Days) ---
    line_data = df[df['line_id'] == selected_line].sort_values('operating_day')
    if line_data.empty:
        st.warning("No historical data for selected line.")
        st.stop()
    
    if len(line_data) > 30:
        last_30_days = line_data.iloc[-30:].copy()
        
        # Prepare features for past data (using actual columns from CSV)
        # We fill NaNs with 0 to prevent model crash
        X_past = last_30_days.copy()
        for col in FEATURE_COLS:
            if col not in X_past.columns:
                X_past[col] = 0
        X_past = X_past.reindex(columns=FEATURE_COLS, fill_value=0).fillna(0)
        
        try:
            last_30_days['predicted'] = model.predict(X_past)
            # Ensure non-negative
            last_30_days['predicted'] = last_30_days['predicted'].apply(lambda x: max(0, int(x)))
        except Exception as e:
            st.error(f"Prediction Error: {e}")
            last_30_days['predicted'] = 0

        past_df = last_30_days[['operating_day', 'passengers', 'predicted']].rename(
            columns={'passengers': 'Actual', 'predicted': 'Predicted'}
        )
    
    # --- B. Future Forecast (Next 7 Days) ---
    last_date = line_data['operating_day'].max()
    history_sim = line_data.copy()
    mean_recent = line_data['passengers'].tail(30).mean()
    upper_limit = mean_recent * 2
    lower_limit = mean_recent * 0.3
    
    future_preds = []
    current_date = last_date + timedelta(days=1)
    
    for i in range(7):
        # Generate features recursively
        X_future = get_features_for_date(current_date, history_sim, selected_line)
        
        try:
            base_pred = model.predict(X_future)[0]
        except:
            base_pred = X_future['lag_1'].values[0] # Fallback
            
        # Apply multipliers
        final_pred = base_pred * weather_multiplier * event_multiplier
        final_pred = min(final_pred, upper_limit)
        final_pred = max(final_pred, lower_limit)
        final_pred = max(0, int(final_pred))
        
        future_preds.append({
            'operating_day': current_date,
            'Forecast': final_pred
        })
        
        # Update history for next iteration's lags
        new_row = {'operating_day': current_date, 'line_id': selected_line, 'passengers': final_pred}
        history_sim = pd.concat([history_sim, pd.DataFrame([new_row])], ignore_index=True)
        
        current_date += timedelta(days=1)
        
    forecast_df = pd.DataFrame(future_preds)

# -----------------------------------------------------------------------------
# 6. Dashboard Layout
# -----------------------------------------------------------------------------
st.title("🏙️ Smart City Operations Command Center")
st.markdown(f"**Operational Overview for Line {selected_line}**")

# --- Metric Cards ---
k1, k2, k3, k4 = st.columns(4)

tom_val = 0
load = 0

if not forecast_df.empty:
    tom_val = forecast_df.iloc[0]['Forecast']
    today_val = past_df.iloc[-1]['Actual'] if not past_df.empty else 0
    delta = ((tom_val - today_val) / today_val * 100) if today_val > 0 else 0
    
    k1.metric("Tomorrow's Demand", f"{tom_val:,}", f"{delta:.1f}% vs Today")
    
    # Calculate Accuracy (MAPE) on validation set
    if not past_df.empty:
        # Avoid division by zero
        valid_data = past_df[past_df['Actual'] > 0]
        if not valid_data.empty:
            mape = np.mean(
                np.abs(valid_data['Actual'] - valid_data['Predicted']) /
                valid_data['Actual']
            ) * 100
            acc = max(0, 100 - mape)
        else:
            mape = np.nan
            acc = np.nan
        k2.metric("Model Accuracy (30d)", f"{acc:.1f}%" if np.isfinite(acc) else "N/A", f"MAPE: {mape:.1f}%" if np.isfinite(mape) else "MAPE: N/A")
    else:
        k2.metric("Model Accuracy", "N/A", "No History")

    # Load Logic
    k3.metric("Predicted Load", f"{load:.1f}%", "High" if load > 80 else "Normal", delta_color="inverse")
    
    k4.metric("Weather Impact", weather_condition, f"x{weather_multiplier}")

# Compute load once globally after tom_val is set
cap = 1500  # Assumed capacity
load = (tom_val / cap) * 100 if cap > 0 else 0

# --- Charts ---
c1, c2 = st.columns([2, 1])

with c1:
    st.subheader("📈 Demand Trend: Actual vs Predicted vs Forecast")
    
    fig = go.Figure()
    
    if not past_df.empty:
        # Actuals
        fig.add_trace(go.Scatter(
            x=past_df['operating_day'], y=past_df['Actual'],
            mode='lines', name='Actual Demand',
            line=dict(color='#3B82F6', width=3)
        ))
        # Validation Predictions
        fig.add_trace(go.Scatter(
            x=past_df['operating_day'], y=past_df['Predicted'],
            mode='lines', name='Model Validation',
            line=dict(color='#9CA3AF', width=2, dash='dot')
        ))
        
    # Future Forecast
    if not forecast_df.empty:
        # Connector line
        if not past_df.empty:
            conn_x = [past_df['operating_day'].iloc[-1], forecast_df['operating_day'].iloc[0]]
            conn_y = [past_df['Actual'].iloc[-1], forecast_df['Forecast'].iloc[0]]
            fig.add_trace(go.Scatter(
                x=conn_x, y=conn_y, showlegend=False,
                mode='lines', line=dict(color='#10B981', width=3, dash='dot')
            ))
            
        fig.add_trace(go.Scatter(
            x=forecast_df['operating_day'], y=forecast_df['Forecast'],
            mode='lines+markers', name='AI Forecast (7 Days)',
            line=dict(color='#10B981', width=3, dash='dot'),
            marker=dict(size=8, color='#10B981')
        ))
    
    fig.update_layout(
        template="plotly_dark", height=400,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.1),
        xaxis_title="Date", yaxis_title="Passengers",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Next 7 Days Bar Chart
    st.subheader("📅 Forecast Breakdown (Next 7 Days)")
    if not forecast_df.empty:
        disp_df = forecast_df.copy()
        disp_df['Day Label'] = disp_df['operating_day'].dt.strftime('%a, %b %d')
        
        fig_bar = px.bar(
            disp_df, x='Day Label', y='Forecast',
            text='Forecast', color='Forecast',
            color_continuous_scale='Greens'
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(
            template="plotly_dark", height=250,
            xaxis_title=None, coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    st.subheader("🗺️ Live Fleet Map")
    
    # Simulated Map Data
    center_lat, center_lon = 51.5074, -0.1278 # London center
    
    # Generate random bus locations
    buses = []
    for i in range(8):
        buses.append({
            'id': f'BUS-{101+i}',
            'lat': center_lat + random.uniform(-0.05, 0.05),
            'lon': center_lon + random.uniform(-0.08, 0.08),
            'occupancy': random.randint(10, 100)
        })
    bus_df = pd.DataFrame(buses)
    
    # Map
    fig_map = px.scatter_mapbox(
        bus_df, lat="lat", lon="lon", hover_name="id",
        size="occupancy", color="occupancy",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        zoom=10, height=350
    )
    fig_map.update_layout(mapbox_style="carto-darkmatter", margin={"r":0,"t":0,"l":0,"b":0})
    st.plotly_chart(fig_map, use_container_width=True)
    
    st.subheader("⚠️ Alerts")
    if load > 85:
        st.markdown('<div class="alert-box alert-critical">🔴 HIGH DEMAND ALERT<br>System load critical.</div>', unsafe_allow_html=True)
    elif weather_condition in ["Snow", "Storm"]:
        st.markdown(f'<div class="alert-box alert-warning">🟠 WEATHER ALERT<br>{weather_condition} may cause delays.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-box alert-success">🟢 SYSTEM NORMAL<br>Operations running smoothly.</div>', unsafe_allow_html=True)

# --- Recommendations ---
st.subheader("🤖 AI Action Recommendations")
c_rec1, c_rec2, c_rec3 = st.columns(3)

# Logic for recommendations
buses_needed = int(tom_val / 400) # capacity divisor
buses_avail = max(buses_needed - random.randint(-1, 2), 1)

with c_rec1:
    st.info("🚌 **Fleet Allocation**")
    if buses_needed > buses_avail:
        st.write(f"**Insight:** Shortage of {buses_needed - buses_avail} buses predicted.")
        st.error(f"**Action:** Dispatch {buses_needed - buses_avail} extra units.")
    else:
        st.write("**Insight:** Fleet capacity sufficient.")
        st.success("**Action:** No changes needed.")

with c_rec2:
    st.info("⏱️ **Scheduling**")
    st.write(f"**Insight:** Demand peaking tomorrow.")
    st.warning("**Action:** Reduce headways during AM peak (07:00-09:00).")

with c_rec3:
    st.info("📢 **Passenger Info**")
    if weather_condition != "Clear":
        st.write(f"**Insight:** {weather_condition} forecast.")
        st.warning(f"**Action:** Notify passengers of potential delays.")
    else:
        st.write("**Insight:** Good conditions.")
        st.success("**Action:** Standard messaging.")

st.markdown("---")
st.caption("AI Smart City Dashboard v3.0 | Powered by XGBoost & Streamlit")