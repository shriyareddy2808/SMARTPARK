import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="SmartPark Pro", layout="wide")

# ---------------- STYLE ---------------- #
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.login-box {
    max-width: 420px;
    margin: auto;
    padding: 2rem;
    border-radius: 15px;
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(15px);
    text-align: center;
}
.stButton>button {
    border-radius: 10px;
    height: 45px;
    background: linear-gradient(90deg,#ff512f,#dd2476);
    color: white;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ---------------- #
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ---------------- LOGIN ---------------- #
def login():
    st.markdown('<div class="login-box">', unsafe_allow_html=True)
    st.markdown("## 🔐 SmartPark Login")

    user = st.text_input("Email")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user.endswith("@gmail.com") and len(pwd) >= 4:
            st.session_state.logged_in = True
            st.success("Login Successful ✅")
            st.experimental_rerun()
        else:
            st.error("Invalid credentials ❌")

    st.markdown('</div>', unsafe_allow_html=True)

if not st.session_state.logged_in:
    login()
    st.stop()

# ---------------- LOAD DATA SAFELY ---------------- #
try:
    df = pd.read_csv("parking_data.csv")
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# DEBUG (remove later)
st.write("Dataset Columns:", df.columns)

# ---------------- VALIDATE COLUMNS ---------------- #
required_cols = ['hour','day','location','traffic','weather','zone','is_weekend','event','available_slots']

for col in required_cols:
    if col not in df.columns:
        st.error(f"❌ Missing column in dataset: {col}")
        st.stop()

# ---------------- ENCODING ---------------- #
le_day = LabelEncoder()
le_location = LabelEncoder()
le_traffic = LabelEncoder()
le_weather = LabelEncoder()
le_zone = LabelEncoder()

df['day'] = le_day.fit_transform(df['day'])
df['location'] = le_location.fit_transform(df['location'])
df['traffic'] = le_traffic.fit_transform(df['traffic'])
df['weather'] = le_weather.fit_transform(df['weather'])
df['zone'] = le_zone.fit_transform(df['zone'])

# ---------------- MODEL ---------------- #
X = df[['hour','day','location','traffic','weather','zone','is_weekend','event']]
y = df['available_slots']

model = GradientBoostingRegressor()
model.fit(X, y)

pred = model.predict(X)
mae = mean_absolute_error(y, pred)
r2 = r2_score(y, pred)

# ---------------- LOGOUT ---------------- #
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.experimental_rerun()

# ---------------- NAVIGATION ---------------- #
page = st.sidebar.radio("Navigation", ["Dashboard", "Analytics", "Map", "Data"])

# ======================================================
# DASHBOARD
# ======================================================
if page == "Dashboard":

    st.title("🚗 SmartPark AI Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", round(mae,2))
    col2.metric("R² Score", round(r2,2))
    col3.metric("Records", len(df))

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        hour = st.slider("Hour", 0, 23, 10)
        day = st.selectbox("Day", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])

    with col2:
        location = st.selectbox("Location", ["A","B","C"])
        zone = st.selectbox("Zone", ["Office","Mall","Residential"])

    with col3:
        traffic = st.selectbox("Traffic", ["Low","Medium","High"])
        weather = st.selectbox("Weather", ["Sunny","Rainy","Cloudy"])
        event = st.selectbox("Event", [0,1])

    is_weekend = 1 if day in ["Sat","Sun"] else 0

    # SAFE TRANSFORM
    try:
        day_val = le_day.transform([day])[0]
        loc_val = le_location.transform([location])[0]
        traffic_val = le_traffic.transform([traffic])[0]
        weather_val = le_weather.transform([weather])[0]
        zone_val = le_zone.transform([zone])[0]
    except:
        st.error("Encoding mismatch between dataset and inputs")
        st.stop()

    if st.button("🚀 Predict Parking"):
        input_data = [[hour, day_val, loc_val, traffic_val, weather_val, zone_val, is_weekend, event]]
        result = int(model.predict(input_data)[0])

        st.subheader(f"Available Slots: {result}")

        if result <= 2:
            st.error("High Demand ⚠️")
        elif result <= 5:
            st.warning("Moderate Parking")
        else:
            st.success("Easy Parking Available")

# ======================================================
# ANALYTICS
# ======================================================
elif page == "Analytics":

    st.title("📊 Analytics")
    hourly = df.groupby("hour")["available_slots"].mean()
    st.line_chart(hourly)
    st.bar_chart(df["available_slots"])

# ======================================================
# MAP
# ======================================================
elif page == "Map":

    st.title("📍 Smart Parking Map")

    map_data = pd.DataFrame({
        "lat": np.random.uniform(17.35, 17.45, 200),
        "lon": np.random.uniform(78.45, 78.55, 200),
    })

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data,
        get_position='[lon, lat]',
        get_color='[255, 0, 0, 150]',
        get_radius=200,
    )

    view = pdk.ViewState(
        latitude=17.385,
        longitude=78.4867,
        zoom=11,
        pitch=40,
    )

    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view))

# ======================================================
# DATA
# ======================================================
elif page == "Data":

    st.title("📂 Dataset")
    st.dataframe(df.head(50))