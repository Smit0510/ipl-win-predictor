import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. Load Model
pipe = pickle.load(open('ipl_pre_match_pro_model.pkl', 'rb'))

# 2. Setup Options
teams = ['Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans', 'Kolkata Knight Riders', 
         'Lucknow Super Giants', 'Mumbai Indians', 'Punjab Kings', 'Rajasthan Royals', 
         'Royal Challengers Bengaluru', 'Sunrisers Hyderabad']

cities = ['Ahmedabad', 'Lucknow', 'Hyderabad', 'Pune', 'Rajkot', 'Indore', 'Bengaluru', 'Mumbai',
          'Kolkata', 'Delhi', 'Chandigarh', 'Kanpur', 'Jaipur', 'Chennai',
          'Visakhapatnam', 'Abu Dhabi', 'Sharjah', 'Mohali', 'Dharamsala', 'Guwahati']

st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏")
st.title('🏏 IPL Match Winner Predictor')
st.markdown("Select the match details below to predict the winner based on historical team data and venue conditions.")

# 3. User Inputs (Simplified)
col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox('Select Batting Team', sorted(teams))
with col2:
    bowling_team = st.selectbox('Select Bowling Team', sorted(teams))

city = st.selectbox('Select Host City', sorted(cities))

col3, col4 = st.columns(2)
with col3:
    toss_winner = st.selectbox('Who won the Toss?', sorted(teams))
with col4:
    toss_decision = st.selectbox('Toss Decision', ['bat', 'field'])

# 4. Prediction Logic
if st.button('Predict Winner'):
    # Internal Logic: Handling Home Advantage
    home_cities = {
        'Chennai Super Kings': ['Chennai'], 'Delhi Capitals': ['Delhi'], 'Gujarat Titans': ['Ahmedabad'],
        'Kolkata Knight Riders': ['Kolkata'], 'Lucknow Super Giants': ['Lucknow'], 'Mumbai Indians': ['Mumbai'],
        'Punjab Kings': ['Chandigarh'], 'Rajasthan Royals': ['Jaipur'],
        'Royal Challengers Bengaluru': ['Bengaluru'], 'Sunrisers Hyderabad': ['Hyderabad']
    }
    
    is_home = 1 if batting_team in home_cities and city in home_cities[batting_team] else 0
    
    # We set 'Form' and 'Star Power' to neutral/average values automatically
    # This keeps the model happy without asking the user for input
    bat_form = 0.5 
    bowl_form = 0.5
    star_power = 50
    home_momentum = is_home * bat_form

    # Construct DataFrame for the model
    input_df = pd.DataFrame({
        'batting_team': [batting_team], 
        'bowling_team': [bowling_team], 
        'city': [city],
        'toss_winner': [toss_winner], 
        'toss_decision': [toss_decision],
        'is_batting_team_home': [is_home], 
        'batting_team_form': [bat_form],
        'bowling_team_form': [bowl_form], 
        'star_score': [star_power],
        'home_momentum': [home_momentum]
    })

    # Predict
    result = pipe.predict_proba(input_df)
    win_prob = float(result[0][1])
    loss_prob = float(result[0][0])

    # Display results
    st.markdown("---")
    st.header("Match Outcome Prediction")
    
    # Custom color display
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric(label=f"{batting_team} Win Chance", value=f"{round(win_prob*100)}%")
    with col_res2:
        st.metric(label=f"{bowling_team} Win Chance", value=f"{round(loss_prob*100)}%")
        
    st.progress(min(max(win_prob, 0.0), 1.0))