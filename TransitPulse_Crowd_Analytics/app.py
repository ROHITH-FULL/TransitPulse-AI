import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time

st.set_page_config(page_title="TransitPulse | Crowd Intelligence", page_icon="🚉", layout="wide", initial_sidebar_state="expanded")

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #08111f; color: #e8eef8; }
[data-testid="stSidebar"] { background: #0d1929; border-right: 1px solid #203149; }
[data-testid="stSidebar"] * { color: #dce7f5 !important; }
.block-container { padding-top: 1.5rem; max-width: 1500px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f4f7fc !important; }
.metric-card { background: linear-gradient(135deg,#13243a,#102033); border:1px solid #263c56; border-radius:16px; padding:17px 19px; min-height:116px; }
.metric-label { color:#9db0c8; font-size:12px; text-transform:uppercase; letter-spacing:1.2px; font-weight:700; }
.metric-value { color:#f5f8ff; font-family:'Space Grotesk'; font-size:30px; font-weight:700; margin-top:5px; }
.metric-note { color:#8da5c0; font-size:12px; margin-top:4px; }
.section { background:#0e1b2c; border:1px solid #22364e; border-radius:16px; padding:18px 20px; }
.small-muted { color:#91a6bf; font-size:12px; }
.pill { display:inline-block; border-radius:30px; padding:4px 10px; font-size:11px; font-weight:700; letter-spacing:.4px; }
.good { background:#123d35; color:#5ce0b0; } .warn { background:#493719; color:#ffd27b; } .bad { background:#4a202b; color:#ff8da1; }
div[data-testid="stDataFrame"] { border:1px solid #263c56; border-radius:12px; overflow:hidden; }
.stButton>button { border-radius:10px; border:1px solid #2c4968; background:#142b44; color:#e9f3ff; font-weight:600; }
.stButton>button:hover { border-color:#43c6d9; color:#5de0e8; }
hr { border-color:#20344b; }
</style>
""", unsafe_allow_html=True)

# ---------- Data model / simulation ----------
STATIONS = {
    "Central Interchange": {"capacity": 1800, "base": 1180, "zone": "CBD", "platforms": 6},
    "Tech Park": {"capacity": 1200, "base": 790, "zone": "East", "platforms": 4},
    "City Market": {"capacity": 950, "base": 720, "zone": "South", "platforms": 3},
    "University Road": {"capacity": 850, "base": 410, "zone": "North", "platforms": 3},
    "Airport Terminal": {"capacity": 1500, "base": 620, "zone": "Airport", "platforms": 5},
    "Riverfront": {"capacity": 700, "base": 260, "zone": "West", "platforms": 2},
}
if "tick" not in st.session_state: st.session_state.tick = 0
if "history" not in st.session_state: st.session_state.history = []
if "last_update" not in st.session_state: st.session_state.last_update = datetime.now()

def current_snapshot():
    rng = np.random.default_rng(100 + st.session_state.tick)
    rows = []
    hour = datetime.now().hour
    rush = 1.22 if hour in range(7,10) or hour in range(17,20) else 0.88
    for name, meta in STATIONS.items():
        variation = rng.normal(0, 0.045)
        count = int(np.clip(meta["base"] * rush * (1 + variation), 30, meta["capacity"] * 1.12))
        occupancy = count / meta["capacity"] * 100
        entries = int(max(0, rng.normal(count * .075, 18)))
        exits = int(max(0, rng.normal(count * .069, 15)))
        rows.append({"Station":name, "Zone":meta["zone"], "Passengers":count, "Capacity":meta["capacity"],
                     "Occupancy":round(occupancy,1), "Entries/min":entries, "Exits/min":exits,
                     "Platforms":meta["platforms"], "Flow":entries-exits})
    return pd.DataFrame(rows)

if not st.session_state.history:
    for i in range(18):
        st.session_state.tick = i
        snap = current_snapshot()
        snap["Time"] = datetime.now() - timedelta(minutes=(17-i)*5)
        st.session_state.history.append(snap)
st.session_state.tick += 1
df = current_snapshot()
now = datetime.now()
hist = pd.concat(st.session_state.history + [df.assign(Time=now)], ignore_index=True)
st.session_state.history.append(df.assign(Time=now))
st.session_state.history = st.session_state.history[-36:]

# Sidebar
with st.sidebar:
    st.markdown("## 🚉 TransitPulse")
    st.caption("URBAN MOBILITY INTELLIGENCE")
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Command Center", "Station Explorer", "Forecast Lab", "Incident Log"], label_visibility="visible")
    st.markdown("---")
    st.markdown("**CONTROL PANEL**")
    selected_station = st.selectbox("Station focus", ["All stations"] + list(STATIONS.keys()))
    threshold = st.slider("Crowd alert threshold (%)", 50, 100, 85, 5)
    auto_refresh = st.toggle("Live simulation", value=True)
    st.caption("Demo data engine · No physical CCTV connected")
    st.markdown("---")
    st.markdown("<div class='small-muted'>TRANSITPULSE v1.0<br>Academic prototype · Bengaluru-inspired network</div>", unsafe_allow_html=True)

total = int(df.Passengers.sum())
capacity = int(df.Capacity.sum())
occ = total/capacity*100
critical = int((df.Occupancy >= threshold).sum())
high = int(((df.Occupancy >= 70) & (df.Occupancy < threshold)).sum())
avg_flow = int(df.Flow.sum())

def metric(label, value, note, accent="#56d8e5"):
    st.markdown(f"""<div class="metric-card"><div class="metric-label">{label}</div>
    <div class="metric-value" style="color:{accent}">{value}</div><div class="metric-note">{note}</div></div>""", unsafe_allow_html=True)

def crowd_color(v):
    return "#ef647b" if v >= threshold else ("#f5bd62" if v >= 70 else "#4ed6a5")

st.markdown(f"<div class='small-muted'>METRO & BUS NETWORK / LIVE OPERATIONS / {now.strftime('%A, %d %B %Y')}</div>", unsafe_allow_html=True)
st.title("Crowd Intelligence Command Center")
st.markdown("<div class='small-muted'>A unified operational view of passenger density, station pressure, movement trends and early-warning signals.</div>", unsafe_allow_html=True)
st.write("")

if page == "Command Center":
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric("Passengers in network", f"{total:,}", "Estimated people currently inside monitored stations", "#62d9e8")
    with c2: metric("Network occupancy", f"{occ:.1f}%", f"Of {capacity:,} passenger design capacity", "#8baeff")
    with c3: metric("Stations needing attention", f"{critical}", f"{high} additional stations at elevated density", "#ff8d9d" if critical else "#5ce0b0")
    with c4: metric("Net passenger flow", f"{avg_flow:+,}/min", "Entries minus exits across stations", "#f5c36a")
    st.write("")
    left,right = st.columns([1.55,1])
    with left:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Station crowd pressure")
        plotdf = df.sort_values("Occupancy", ascending=True)
        fig = go.Figure(go.Bar(x=plotdf.Occupancy, y=plotdf.Station, orientation="h",
            marker_color=[crowd_color(v) for v in plotdf.Occupancy],
            text=[f"{v:.1f}%" for v in plotdf.Occupancy], textposition="outside",
            hovertemplate="<b>%{y}</b><br>Occupancy: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=threshold, line_dash="dash", line_color="#ff8195", annotation_text="Alert threshold")
        fig.update_layout(height=340, margin=dict(l=5,r=45,t=15,b=10), paper_bgcolor="#0e1b2c", plot_bgcolor="#0e1b2c",
            font_color="#dbe8f7", xaxis=dict(title="Capacity utilization (%)",gridcolor="#24384f",range=[0,125]),
            yaxis=dict(title="",gridcolor="#0e1b2c"))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Network health")
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=occ, number={"suffix":"%","font":{"color":"#f5f8ff","size":34}},
            gauge={"axis":{"range":[0,100],"tickcolor":"#9db0c8"}, "bar":{"color":"#56d8e5"},
                   "bgcolor":"#1b2c40","bordercolor":"#304761",
                   "steps":[{"range":[0,60],"color":"#153b38"},{"range":[60,80],"color":"#4a3b20"},{"range":[80,100],"color":"#482633"}],
                   "threshold":{"line":{"color":"#ff8195","width":4},"thickness":.8,"value":threshold}}))
        gauge.update_layout(height=230, margin=dict(l=20,r=20,t=30,b=0), paper_bgcolor="#0e1b2c", font_color="#dbe8f7")
        st.plotly_chart(gauge, use_container_width=True)
        status = "CRITICAL" if critical else ("ELEVATED" if high else "NORMAL")
        klass = "bad" if critical else ("warn" if high else "good")
        st.markdown(f"<span class='pill {klass}'>{status} OPERATING STATUS</span>", unsafe_allow_html=True)
        st.markdown("<p class='small-muted'>Health score reflects current crowd utilization against station capacity and configured alert threshold.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    l,r = st.columns([1.4,1])
    with l:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Passenger movement · recent trend")
        trend = hist.groupby("Time", as_index=False).Passengers.sum()
        fig2 = px.area(trend, x="Time", y="Passengers")
        fig2.update_traces(line_color="#56d8e5", fillcolor="rgba(86,216,229,.13)")
        fig2.update_layout(height=260, margin=dict(l=5,r=5,t=10,b=5), paper_bgcolor="#0e1b2c",plot_bgcolor="#0e1b2c",
                           font_color="#dbe8f7", xaxis=dict(title="",gridcolor="#22364e"),yaxis=dict(title="Passengers",gridcolor="#22364e"))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with r:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Live operational alerts")
        alerts = df[df.Occupancy >= threshold].sort_values("Occupancy",ascending=False)
        if alerts.empty: st.success("No station has crossed the configured crowd threshold.")
        for _, row in alerts.iterrows():
            st.markdown(f"**🔴 {row.Station}**  ·  {row.Occupancy:.1f}% occupancy")
            st.caption(f"{row.Passengers:,} passengers · {row['Entries/min']} entries/min · Dispatch crowd marshals and regulate platform access.")
        for _, row in df[(df.Occupancy >= 70)&(df.Occupancy < threshold)].iterrows():
            st.markdown(f"**🟠 {row.Station}**  ·  {row.Occupancy:.1f}% occupancy")
            st.caption("Elevated density — monitor queue build-up.")
        if alerts.empty and high == 0: st.caption("All monitored locations are currently within normal operating range.")
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Station Explorer":
    st.subheader("Station-level operational view")
    focus = selected_station if selected_station != "All stations" else st.selectbox("Choose a station", list(STATIONS.keys()), key="explorer_station")
    row = df[df.Station == focus].iloc[0]
    a,b,c,d = st.columns(4)
    with a: metric("Passengers", f"{row.Passengers:,}", "Estimated live count")
    with b: metric("Occupancy", f"{row.Occupancy:.1f}%", f"Capacity {row.Capacity:,}", crowd_color(row.Occupancy))
    with c: metric("Entries / min", f"{row['Entries/min']}", "Inbound passenger movement")
    with d: metric("Exits / min", f"{row['Exits/min']}", "Outbound passenger movement")
    st.write("")
    x,y = st.columns([1.2,1])
    with x:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Platform occupancy profile")
        rng = np.random.default_rng(sum(map(ord,focus)))
        platforms = [f"Platform {i+1}" for i in range(int(row.Platforms))]
        vals = np.clip(rng.normal(row.Occupancy, 9, len(platforms)), 8, 112).round(1)
        p = pd.DataFrame({"Platform":platforms,"Occupancy":vals})
        f = px.bar(p,x="Platform",y="Occupancy",color="Occupancy",range_color=[0,100],color_continuous_scale=["#38c99a","#f1bd62","#ef647b"],text="Occupancy")
        f.add_hline(y=threshold,line_dash="dash",line_color="#ff8195")
        f.update_traces(texttemplate="%{text:.0f}%",textposition="outside")
        f.update_layout(height=300,margin=dict(l=5,r=5,t=10,b=5),paper_bgcolor="#0e1b2c",plot_bgcolor="#0e1b2c",font_color="#dbe8f7",coloraxis_showscale=False,xaxis_title="",yaxis_title="Density (%)")
        st.plotly_chart(f,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with y:
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("Station profile")
        st.markdown(f"**Zone:** {row.Zone}  ")
        st.markdown(f"**Monitored platforms:** {row.Platforms}  ")
        st.markdown(f"**Design capacity:** {row.Capacity:,} passengers  ")
        st.markdown(f"**Net flow:** {row.Flow:+,} passengers/min  ")
        st.markdown("---")
        st.markdown("**Recommended operator action**")
        if row.Occupancy >= threshold: st.error("Activate crowd-control protocol, deploy staff and meter platform entry.")
        elif row.Occupancy >= 70: st.warning("Increase monitoring frequency and prepare standby staff.")
        else: st.success("Normal operation. Maintain routine monitoring.")
        st.markdown("</div>",unsafe_allow_html=True)
    st.subheader("Station directory")
    st.dataframe(df[["Station","Zone","Passengers","Capacity","Occupancy","Entries/min","Exits/min","Platforms"]].sort_values("Occupancy",ascending=False),use_container_width=True,hide_index=True)

elif page == "Forecast Lab":
    st.subheader("Short-horizon crowd forecast")
    st.caption("A transparent demonstration forecast using recent simulated passenger counts and time-of-day patterns — not a trained production model.")
    horizon = st.slider("Forecast horizon (minutes)", 15, 90, 30, 15)
    focus = selected_station if selected_station != "All stations" else st.selectbox("Forecast station",list(STATIONS.keys()))
    base = int(df[df.Station==focus].Passengers.iloc[0])
    t = np.arange(1, horizon//5+1)
    hour = datetime.now().hour
    trend_factor = 1.025 if hour in range(7,10) or hour in range(17,20) else 0.99
    forecast = [int(base*(trend_factor**i)*(1+0.012*np.sin(i*1.3))) for i in t]
    cap = STATIONS[focus]["capacity"]
    future = pd.DataFrame({"Minutes ahead":t*5,"Predicted passengers":forecast})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0]+list(future["Minutes ahead"]),y=[base]+forecast,mode="lines+markers",name="Forecast",line=dict(color="#56d8e5",width=3)))
    fig.add_hline(y=cap,line_dash="dash",line_color="#ff8195",annotation_text="Design capacity")
    fig.update_layout(height=360,paper_bgcolor="#0e1b2c",plot_bgcolor="#0e1b2c",font_color="#dbe8f7",xaxis_title="Minutes from now",yaxis_title="Passenger estimate",margin=dict(l=10,r=10,t=20,b=10),xaxis=dict(gridcolor="#22364e"),yaxis=dict(gridcolor="#22364e"))
    st.plotly_chart(fig,use_container_width=True)
    predicted_occ = forecast[-1]/cap*100
    p1,p2,p3 = st.columns(3)
    with p1: metric("Current count",f"{base:,}",focus)
    with p2: metric(f"Predicted in {horizon} min",f"{forecast[-1]:,}",f"{forecast[-1]-base:+,} passenger change")
    with p3: metric("Projected occupancy",f"{predicted_occ:.1f}%","Forecast against design capacity",crowd_color(predicted_occ))
    if predicted_occ >= threshold: st.error("Early warning: projected density crosses your configured threshold. Consider pre-emptive crowd management.")
    else: st.success("No threshold breach predicted within the selected horizon.")

elif page == "Incident Log":
    st.subheader("Incident & alert register")
    st.caption("Generated from the current simulation snapshot. Use this page to demonstrate operational incident handling.")
    records=[]
    for _,r in df.iterrows():
        if r.Occupancy >= threshold:
            records.append({"Time":now.strftime("%H:%M:%S"),"Severity":"HIGH","Station":r.Station,"Signal":f"Occupancy reached {r.Occupancy:.1f}%","Suggested response":"Deploy crowd marshals; meter entry"})
        elif r.Occupancy >= 70:
            records.append({"Time":now.strftime("%H:%M:%S"),"Severity":"MEDIUM","Station":r.Station,"Signal":f"Elevated density at {r.Occupancy:.1f}%","Suggested response":"Increase monitoring frequency"})
    if not records: records=[{"Time":now.strftime("%H:%M:%S"),"Severity":"INFO","Station":"Network","Signal":"No active crowd incidents","Suggested response":"Continue routine monitoring"}]
    log=pd.DataFrame(records)
    st.dataframe(log,use_container_width=True,hide_index=True)
    st.markdown("#### Response playbook")
    st.markdown("- **HIGH:** Notify control room, deploy marshals, manage entry gates and announce alternate routes.\n- **MEDIUM:** Increase camera review frequency, prepare standby staff and monitor queue growth.\n- **INFO:** Maintain normal operations and verify sensor heartbeat.")
    csv=log.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download incident log (CSV)",csv,"transitpulse_incidents.csv","text/csv")

st.markdown("---")
foot1,foot2=st.columns([2,1])
with foot1: st.caption("TRANSITPULSE · Crowd analytics prototype | Simulated counts for academic demonstration. Not connected to live transport infrastructure.")
with foot2: st.caption(f"Last refresh: {now.strftime('%H:%M:%S')} · Engine: {'LIVE SIMULATION' if auto_refresh else 'PAUSED'}")

if auto_refresh:
    time.sleep(1.2)
    st.rerun()
