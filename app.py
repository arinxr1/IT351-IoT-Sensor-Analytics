# IT351 — Interactive IoT Sensor Dashboard
# Inputs: Section 1/2 hourly sensor data, Section 3 corrected model, Section 4 evaluation.
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).resolve().parent
NAVY = '#293754'
MINT = '#9bd9bd'
COLORS = ['#1d7790', '#d88d49', '#7056a6']

st.set_page_config(page_title='IT351 | IoT Sensor Analytics', page_icon='🌡️', layout='wide')
st.markdown('''
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {background: #293754; color: white; padding: 1.6rem 2rem; border-radius: 14px; margin-bottom: 1.2rem;}
.hero h1 {color: white; font-size: 2.2rem; margin: 0 0 0.4rem 0;}
.hero p {color: #c4e5d5; margin-bottom: 0;}
.small-note {color:#687487; font-size:.87rem; margin-top:.4rem;}
</style>
''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><h1>IoT Sensor Analytics & Temperature Forecasting</h1>
<p>IT351 • Historical sensor trends, machine-learning predictions & model evaluation</p></div>''',unsafe_allow_html=True)

@st.cache_data
def get_data():
    h = pd.read_csv(HERE/'data/hourly_sensor_data.csv')
    p = pd.read_csv(HERE/'data/predictions.csv')
    m = pd.read_csv(HERE/'data/metrics.csv')
    for x,col in [(h,'timestamp'),(p,'target_timestamp'),(p,'input_timestamp')]:
        x[col] = pd.to_datetime(x[col], utc=True)
    h['device'] = h['device'].astype(str)
    p['device'] = p['device'].astype(str)
    m['device'] = m['device'].astype(str)
    h = h.sort_values(['device','timestamp'])
    p = p.sort_values(['device','target_timestamp'])
    return h,p,m

hourly, predictions, metrics = get_data()
devices = sorted(hourly['device'].unique())
min_date=hourly['timestamp'].min().date()
max_date=hourly['timestamp'].max().date()

with st.sidebar:
    st.header('Filters')
    device_choice=st.selectbox('Select IoT device', ['All devices']+devices)
    date_range=st.date_input('Reading date range (UTC)', value=(min_date,max_date),
                             min_value=min_date,max_value=max_date)
    st.caption('Dataset: July 12–20, 2020 • All timestamps in UTC')
    st.divider()
    st.markdown('**Data provenance**')
    st.caption('Hourly means from the cleaned dataset; 111 complete-hour test targets used in the evaluation.')

if isinstance(date_range,(tuple,list)) and len(date_range)==2:
    start_day,end_day=date_range
else:
    start_day,end_day=min_date,max_date
if start_day>end_day:
    st.error('Start date must be before end date.')
    st.stop()
mask=hourly['timestamp'].dt.date.between(start_day,end_day)
filtered=hourly.loc[mask].copy()
if device_choice!='All devices':
    filtered=filtered.loc[filtered['device']==device_choice]

if filtered.empty:
    st.warning('No sensor readings match these filters. Choose another date or device.')
    st.stop()

summ,evaltab,forecast = st.tabs(['📈 Sensor readings','🎯 Prediction evaluation','🔮 Next-hour forecast'])
with summ:
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Hourly observations',f'{len(filtered):,}')
    c2.metric('Devices shown',filtered['device'].nunique())
    c3.metric('Mean temperature',f"{filtered['temp'].mean():.2f} °C")
    c4.metric('Mean humidity',f"{filtered['humidity'].mean():.2f} %")
    st.caption('Charts show hourly averages from 405,171 cleaned readings. The final bin on 20 July is partial (about 3.6 minutes).')
    for key,label,unit in [('temp','Temperature','°C'),('humidity','Humidity','%')]:
        st.subheader(f'{label} trend')
        fig=px.line(filtered, x='timestamp', y=key,
                    color='device' if device_choice=='All devices' else None,
                    labels={'timestamp':'Reading hour (UTC)',key:f'{label} ({unit})','device':'Device'},
                    color_discrete_sequence=COLORS,
                    title=f'Hourly average {label.lower()}')
        fig.update_traces(line_width=2.5)
        fig.update_layout(legend_title_text='Sensor',margin=dict(l=10,r=10,t=45,b=5),height=350)
        st.plotly_chart(fig,use_container_width=True)
    with st.expander('Show filtered sensor data and export CSV'):
        st.dataframe(filtered,use_container_width=True,hide_index=True)
        st.download_button('Download filtered readings',filtered.to_csv(index=False).encode('utf-8'),
                           file_name='filtered_hourly_sensor_data.csv',mime='text/csv')

with evaltab:
    st.subheader('Model evaluation — actual vs predicted')
    st.caption('This tab uses the full held-out evaluation period; sidebar dates apply to Sensor readings. '
               '111 complete-hour targets were retained and were not used in training.')
    total=metrics.loc[metrics['device']=='ALL'].iloc[0]
    a,b,c=st.columns(3)
    a.metric('Valid test samples',int(total['n_predictions']))
    b.metric('Overall MAE',f"{total['mae']:.3f} °C")
    c.metric('Overall RMSE',f"{total['rmse']:.3f} °C")
    st.markdown('**Per-device performance**')
    showmetrics=metrics.loc[metrics['device']!='ALL',
        ['device','n_predictions','mae','rmse','persistence_mae','persistence_rmse']].copy()
    st.dataframe(showmetrics,use_container_width=True,hide_index=True,
        column_config={'n_predictions':'Samples','mae':st.column_config.NumberColumn('MAE (°C)',format='%.3f'),
        'rmse':st.column_config.NumberColumn('RMSE (°C)',format='%.3f'),
        'persistence_mae':st.column_config.NumberColumn('Baseline MAE',format='%.3f'),
        'persistence_rmse':st.column_config.NumberColumn('Baseline RMSE',format='%.3f')})
    selected_device = st.selectbox('Compare predictions for device',devices,key='eval_device',
                                  index=devices.index(device_choice) if device_choice in devices else 0)
    chart_df=predictions.loc[predictions['device']==selected_device,
            ['target_timestamp','actual_temp','predicted_temp']].copy()
    chart_long=chart_df.melt('target_timestamp',var_name='Series',value_name='Temperature (°C)')
    chart_long['Series']=chart_long['Series'].map({'actual_temp':'Actual','predicted_temp':'Predicted'})
    fig=px.line(chart_long,x='target_timestamp',y='Temperature (°C)',color='Series',
                color_discrete_map={'Actual':'#1d7790','Predicted':'#d88d49'},
                labels={'target_timestamp':'Target hour (UTC)'})
    fig.update_traces(line_width=2.5)
    fig.update_layout(height=420,margin=dict(l=10,r=10,t=20,b=5))
    st.plotly_chart(fig,use_container_width=True)
    st.info('MAE is average absolute prediction error; RMSE gives larger errors more weight. '
            'Lower values indicate better predictions.')
    with st.expander('See predictions and download evaluation data'):
        st.dataframe(predictions.loc[predictions['device']==selected_device],use_container_width=True,hide_index=True)
        st.download_button('Download all 111 predictions',predictions.to_csv(index=False).encode('utf-8'),
                           file_name='model_predictions_111.csv',mime='text/csv')

with forecast:
    st.subheader('Forecast the next hour after the last complete input hour')
    st.caption('This is a **historical demonstration based on July 2020 sensor data**, not real-time weather. '
               'The saved Random Forest model was trained in Section 3.')
    latest = pd.read_csv(HERE/'data/IT351_latest_hour_inputs.csv')
    latest['timestamp']=pd.to_datetime(latest['timestamp'],utc=True)
    forecast_device=st.selectbox('Select device for forecast',devices,key='forecast_device')
    selected=latest.loc[latest['device']==forecast_device].copy()
    st.markdown(f"**Last complete input hour:** {selected.iloc[0]['timestamp']:%Y-%m-%d %H:%M} UTC")
    st.markdown(f"**Next-hour target:** {selected.iloc[0]['timestamp']+pd.Timedelta(hours=1):%Y-%m-%d %H:%M} UTC")
    if st.button('Predict next-hour temperature',type='primary'):
        try:
            import joblib
            import sklearn
            from sklearn.pipeline import Pipeline
            model=joblib.load(HERE/'models/IT351_temp_forecast_model.joblib')
            feats=['device','temp','humidity','temp_lag_1h','temp_lag_2h','hour_utc']
            value=float(model.predict(selected[feats])[0])
            st.success(f'Predicted next-hour average temperature: **{value:.2f} °C**')
            st.caption(f"Current input temperature: {float(selected.iloc[0]['temp']):.2f} °C. "
                      'The target hour has incomplete observed data and is NOT included in evaluation metrics.')
        except Exception as exc:
            st.error('The saved model could not be loaded in this Python environment. '
                     'Install the pinned scikit-learn version from requirements.txt and restart the app.')
            st.caption(f'Technical detail: {exc}')
    with st.expander('View last available inputs'):
        st.dataframe(selected,use_container_width=True,hide_index=True)

st.divider()
st.caption('IT351 — Data Science for IoT | Section 5: Streamlit Dashboard | '
           'Sections 1–4 supply cleaned data, trained model, predictions and evaluation metrics.')
