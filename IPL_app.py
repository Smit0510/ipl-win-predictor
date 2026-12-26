import streamlit as st
import pandas as pd
import pickle
import numpy as np

pipe = pickle.load(open('ipl_xgb_pipeline_optimized.pkl', 'rb'))

teams = [
    'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans', 
    'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians', 
    'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bengaluru', 
    'Sunrisers Hyderabad'
]

# 3. Major IPL Cities
cities = ['Ahmedabad', 'Lucknow', 'Hyderabad', 'Pune', 'Rajkot', 'Indore', 'Bengaluru', 'Mumbai',
          'Kolkata', 'Delhi', 'Chandigarh', 'Kanpur', 'Jaipur', 'Chennai',
          'Visakhapatnam', 'Abu Dhabi', 'Sharjah', 'Mohali', 'Dharamsala', 'Guwahati']

# 4. Build the User Interface
st.title('🏏 IPL Live Win Probability Predictor (2008-2025)')

col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox('Select Batting Team (Chasing)', sorted(teams))
with col2:
    bowling_team = st.selectbox('Select Bowling Team (Defending)', sorted(teams), index=1)

# Important: If your model trained on 'venue' instead of 'city', change the variable name here
city = st.selectbox('Select Host City', sorted(cities))
target = st.number_input('Target Score', min_value=0, max_value=300, value=180)

st.markdown("---")
st.subheader("Live Match Situation")

col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input('Current Score', min_value=0, max_value=300, value=0)
with col4:
    overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0, value=0.0, step=0.1)
with col5:
    wickets = st.number_input('Wickets Out', min_value=0, max_value=10, value=0)

# 5. Run the Prediction Logic
if st.button('Predict Probability'):
    if batting_team == bowling_team:
        st.warning('Choose two different teams.')
        st.stop()
    if int(round((overs - int(overs)) * 10)) > 5:
        st.warning('Overs use cricket notation: after 3.5 comes 4.0.')
        st.stop()
    
    # Calculate live features
    runs_left = target - score
    runs_left = 0 if runs_left < 0 else runs_left # Prevent negative runs left
    
    # Convert overs (e.g., 3.2) to balls bowled (20 balls)
    overs_completed = int(overs)
    balls_in_current_over = int(round((overs - overs_completed) * 10))
    balls_bowled = (overs_completed * 6) + balls_in_current_over
    
    balls_left = 120 - balls_bowled
    balls_left = 0 if balls_left < 0 else balls_left
    
    wickets_left = 10 - wickets
    
    # Calculate Run Rates
    crr = (score * 6) / balls_bowled if balls_bowled > 0 else 0
    rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

    # Create the DataFrame EXACTLY as the model expects it
    # Note: Ensure the column is named 'city' or 'venue' based on what your CSV used
    input_df = pd.DataFrame({
        'batting_team': [batting_team], 
        'bowling_team': [bowling_team],
        'city': [city], # Change 'city' to 'venue' if your model threw a column name error earlier
        'runs_left': [runs_left], 
        'balls_left': [balls_left],
        'wickets_left': [wickets_left], 
        'target': [target], 
        'crr': [crr], 
        'rrr': [rrr]
    })

    # Predict
    try:
        result = pipe.predict_proba(input_df)
        loss_prob = result[0][0]
        win_prob = result[0][1]

        # Display beautifully
        st.markdown("---")
        st.header("Match Prediction")
        st.subheader(f"🟢 {batting_team} Win Chance: **{round(win_prob * 100)}%**")
        st.subheader(f"🔴 {bowling_team} Win Chance: **{round(loss_prob * 100)}%**")
        
    except Exception as e:
        st.error(f"Prediction Error: {e}")
