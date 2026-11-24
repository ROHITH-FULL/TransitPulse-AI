# TransitPulse — Public Transport Crowd Analytics

A polished academic prototype dashboard for monitoring crowd density across a simulated metro/bus network.

## Features
- Command Center with passenger count, network occupancy, station pressure and live operational alerts
- Station Explorer with platform-level occupancy profile and operator recommendations
- Forecast Lab with a transparent short-horizon crowd projection
- Incident Log with severity levels and CSV export
- Adjustable crowd alert threshold and live/pause simulation control
- Responsive dark operations-centre GUI with interactive Plotly charts

## Requirements
- Windows 10/11, macOS or Linux
- Python 3.10 or newer
- Internet connection for the first dependency installation

## Run on Windows
1. Extract the ZIP file.
2. Open the extracted `TransitPulse_Crowd_Analytics` folder in VS Code.
3. Open Terminal > New Terminal.
4. Run:
   ```powershell
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```
5. Your browser opens at `http://localhost:8501`.

You can also double-click `run_windows.bat`.

## Demo flow for presentation
1. Start in **Command Center** and explain network occupancy and station pressure.
2. Change the alert threshold in the sidebar (e.g. 70%) to trigger more warning signals.
3. Open **Station Explorer** to show platform-level crowd distribution.
4. Open **Forecast Lab** and change the forecast horizon.
5. Open **Incident Log** and download the CSV incident report.

## Important project note
This build uses realistic simulated passenger/sensor values so it runs immediately without CCTV hardware, camera permissions, APIs or a paid cloud service. It is a working analytics prototype, not a live passenger-counting deployment. A production version could connect CCTV video analytics (YOLO/OpenCV), edge devices, station APIs and a database.
