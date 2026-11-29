"""IT351 Section 5: IoT Sensor Prediction Dashboard."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dashboard_data import DATA, load_hourly, load_predictions, select_rows, scores

st.set_page_config(page_title='IoT Sensor Dashboard | IT351', page_icon='📊', layout='wide')
COLORS = ['#1677A6', '#D97706', '#0F9D83']

@st.cache_data
def read_predictions():
    return load_predictions()

@st.cache_data
def read_hourly(upload_bytes=None):
    from io import BytesIO
    return load_hourly(BytesIO(upload_bytes) if upload_bytes is not None else None)

st.title('IoT Sensor Analytics Dashboard')
st.caption('IT351 · Historical IoT sensor analytics and next-hour temperature prediction · UTC')
st.sidebar.header('Dashboard filters')
file = st.sidebar.file_uploader('Full cleaned dataset (optional)', type=['csv'], help='Optional: regenerate hourly trends from the original cleaned CSV. Full history is already bundled.')
try:
    hourly, full = read_hourly(file.getvalue() if file else None)
except (ValueError, KeyError, TypeError) as exc:
    st.error(f'Unable to read dataset: {exc}. Use the cleaned CSV with device, timestamp, temp and humidity columns.')
    st.stop()
pred = read_predictions()
devices = sorted(set(hourly.device) | set(pred.device))
labels = {d: f'Device {i+1} · {d}' for i,d in enumerate(devices)}
color_map = {d: COLORS[i % len(COLORS)] for i,d in enumerate(devices)}
device = st.sidebar.selectbox('Device', ['ALL'] + devices, format_func=lambda d: 'All devices' if d == 'ALL' else labels[d])
lo = min(hourly.timestamp.min(), pred.target_timestamp.min()).date()
hi = max(hourly.timestamp.max(), pred.target_timestamp.max()).date()
period = st.sidebar.date_input('Date range (UTC)', (lo,hi), min_value=lo, max_value=hi)
if len(period) != 2:
    st.info('Select both start and end dates.'); st.stop()
start,end = period
h = select_rows(hourly,'timestamp',device,start,end)
p = select_rows(pred,'target_timestamp',device,start,end)
s = scores(p)
st.sidebar.caption('The prediction date filter uses the target hour. Sensor readings use their own timestamps.')
st.caption('Historical sensor data: 12–20 July 2020 (UTC). The final 20 July 00:00 bin is a partial-hour mean and is excluded from evaluation. Evaluated target hours: 18–19 July 2020.')

def metric_value(x, unit=''):
    return 'N/A' if x is None or pd.isna(x) else f'{x:.3f}{unit}'

a,b,c,d = st.columns(4)
a.metric('Mean hourly temperature', metric_value(h.temp.mean(), ' °C'))
b.metric('Mean hourly humidity', metric_value(h.humidity.mean(), ' %'))
c.metric('MAE (selected predictions)', metric_value(s['mae'], ' °C'))
d.metric('RMSE (selected predictions)', metric_value(s['rmse'], ' °C'))
st.caption(f"{len(h)} hourly sensor rows · {s['n']} evaluated predictions in the selected range. Sensor averages weight hourly rows equally.")

st.header('1. Sensor data trends')
if h.empty:
    st.warning('No sensor readings in the selected range.')
else:
    for col, title, unit in [('temp','Hourly average temperature','Temperature (°C)'),('humidity','Hourly average humidity','Humidity (%)')]:
        fig = px.line(h.sort_values('timestamp'), x='timestamp', y=col, color='device',
                      color_discrete_map=color_map, labels={'timestamp':'Time (UTC)',col:unit,'device':'Device'}, title=title)
        fig.update_traces(connectgaps=False, line_width=2, mode='lines+markers')
        fig.update_layout(hovermode='x unified', legend_title_text='Device', margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig, use_container_width=True, key=col)

st.header('2. Actual vs. predicted next-hour temperature')
st.caption('Random Forest Regressor · Held-out test predictions from Section 4. These are historical predictions, not live forecasts.')
if p.empty:
    st.warning('No evaluated predictions in this date range. Choose dates between 18 and 19 July 2020.')
else:
    for dev, rows in p.groupby('device'):
        rows = rows.sort_values('target_timestamp')
        fig = go.Figure()
        for col,name,color,dash in [('actual_temp','Actual','#1677A6','solid'),('predicted_temp','Predicted','#D97706','dash')]:
            fig.add_trace(go.Scatter(x=rows.target_timestamp,y=rows[col],name=name,mode='lines+markers',line=dict(color=color,dash=dash,width=2)))
        fig.update_layout(title=labels[dev],xaxis_title='Target hour (UTC)',yaxis_title='Temperature (°C)',hovermode='x unified',margin=dict(l=10,r=10,t=45,b=10))
        st.plotly_chart(fig, use_container_width=True, key='prediction_'+dev)
    with st.expander('View and export filtered predictions'):
        st.dataframe(p[['device','target_timestamp','actual_temp','predicted_temp','absolute_error']], hide_index=True, use_container_width=True)
        st.download_button('Download selected predictions',p.to_csv(index=False),'filtered_predictions.csv','text/csv')

st.header('3. Model performance')
if not p.empty:
    table = pd.DataFrame([{'device':dev, **scores(rows)} for dev,rows in p.groupby('device')])
    table = table.rename(columns={'device':'Device','n':'Predictions','mae':'MAE (°C)','rmse':'RMSE (°C)','persistence_mae':'Baseline MAE (°C)','persistence_rmse':'Baseline RMSE (°C)'})
    st.dataframe(table.round(3), hide_index=True, use_container_width=True)
    comp = pd.DataFrame({'Metric':['MAE','RMSE']*2,'Model':['Random Forest']*2+['Persistence baseline']*2,'Error (°C)':[s['mae'],s['rmse'],s['persistence_mae'],s['persistence_rmse']]})
    st.plotly_chart(px.bar(comp,x='Metric',y='Error (°C)',color='Model',barmode='group',color_discrete_sequence=['#1677A6','#A1A1AA'],title='Selected predictions: model vs. baseline'),use_container_width=True)
    st.caption('Lower MAE and RMSE indicate smaller prediction errors. The persistence baseline predicts the current temperature as the next-hour value.')
with st.expander('Corrected Section 4 evaluation (111 predictions, unfiltered)'):
    st.dataframe(pd.read_csv(DATA/'metrics.csv').round(3), hide_index=True, use_container_width=True)
with st.expander('Full-period exploratory analysis (original EDA exports, unfiltered)'):
    st.image(str(DATA/'temp_trend.png'), caption='Original hourly temperature trend')
    st.image(str(DATA/'humidity_trend.png'), caption='Original hourly humidity trend')
    st.dataframe(pd.read_csv(DATA/'sensor_summary.csv'), hide_index=True, use_container_width=True)
st.divider()
st.caption('Data: Sections 2–4 | Dashboard: Section 5 | No model retraining or synthetic sensor readings.')
