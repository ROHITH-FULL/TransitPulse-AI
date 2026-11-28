"""
TransitPulse - Digital Twin 2.0 HTML5 Canvas Simulation Component
Provides a smooth 60 FPS client-side architectural simulation with:
- 6 distinct station floor plans (STN_001 .. STN_006)
- Train arrival / dwelling / boarding / departure animations (including express bypass & stub-end terminus reversal)
- Passenger agent kinematics, turnstile/escalator queue deceleration, and strict conservation HUD
- Real-time Fruin Level of Service (LoS) spatial grid density heatmap & legend
- Interactive playback controls (Play, Pause, Step, Reset, Speed, Population, Headway)
- NFPA 130 Emergency Evacuation drill with clearance timer
"""

import json


STATION_CANVAS_CONFIGS = {
    "STN_001": {
        "layout": "grand_interchange",
        "track_count": 4,
        "platform_style": "Dual Island Interchange (4 Tracks)",
        "has_express": False,
        "is_terminus": False,
        "has_luggage": False,
    },
    "STN_002": {
        "layout": "elevated_express",
        "track_count": 3,
        "platform_style": "Elevated Dual Side Platforms + Center Express Track",
        "has_express": True,
        "is_terminus": False,
        "has_luggage": False,
    },
    "STN_003": {
        "layout": "surface_terminus",
        "track_count": 2,
        "platform_style": "Surface Terminus Plaza with Stub-End Bumper Bays",
        "has_express": False,
        "is_terminus": True,
        "has_luggage": False,
    },
    "STN_004": {
        "layout": "deep_island",
        "track_count": 2,
        "platform_style": "Deep Subterranean Single Wide Island Platform",
        "has_express": False,
        "is_terminus": False,
        "has_luggage": False,
    },
    "STN_005": {
        "layout": "airport_express",
        "track_count": 2,
        "platform_style": "Airport Express Concourse + Travelator & Check-in Bays",
        "has_express": False,
        "is_terminus": False,
        "has_luggage": True,
    },
    "STN_006": {
        "layout": "riverfront_linear",
        "track_count": 2,
        "platform_style": "Linear Glass Atrium & Twin Staggered Platforms",
        "has_express": False,
        "is_terminus": False,
        "has_luggage": False,
    },
}


def get_canvas_digital_twin_html(
    station_id: str = "STN_001",
    station_name: str = "Central Interchange",
    station_type: str = "Dual-Level Grand Interchange",
    initial_pop: int = 140,
    headway_sec: int = 40,
    initial_speed: float = 1.0,
    auto_evacuate: bool = False,
) -> str:
    """Returns standalone HTML/JS/Canvas application string for Streamlit injection."""
    cfg = STATION_CANVAS_CONFIGS.get(station_id, STATION_CANVAS_CONFIGS["STN_001"])
    cfg_json = json.dumps(cfg)
    evac_js = "true" if auto_evacuate else "false"
    safe_name = json.dumps(station_name)
    safe_type = json.dumps(station_type)

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
  body {{ background: #08101A; color: #F8FAFC; overflow: hidden; }}
  #container {{ position: relative; width: 100%; max-width: 980px; margin: 0 auto; background: #0D1622; border: 1px solid #1E2C3D; border-radius: 8px; }}
  #topBar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; padding: 10px 14px; background: #0A121D; border-bottom: 1px solid #1E2C3D; gap: 8px; }}
  .station-badge {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .pill {{ background: rgba(0, 163, 255, 0.12); color: #00A3FF; border: 1px solid rgba(0, 163, 255, 0.35); padding: 2px 8px; border-radius: 4px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.5px; }}
  .hud-stat {{ font-size: 11px; color: #8DA5C0; }}
  .hud-stat strong {{ color: #FFFFFF; font-family: monospace; font-size: 12.5px; }}
  #controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 14px; background: #0A121D; border-top: 1px solid #1E2C3D; font-size: 11.5px; }}
  button {{ background: #132030; color: #F8FAFC; border: 1px solid #243548; padding: 5px 11px; border-radius: 4px; cursor: pointer; font-size: 11.5px; font-weight: 600; transition: all 0.15s ease; }}
  button:hover {{ border-color: #00A3FF; background: #17283C; }}
  button.active {{ background: #00A3FF; color: #08101A; border-color: #00A3FF; }}
  button.alert-btn {{ background: rgba(239, 68, 68, 0.15); color: #EF4444; border-color: rgba(239, 68, 68, 0.4); }}
  button.alert-btn:hover {{ background: #EF4444; color: #FFFFFF; }}
  .slider-grp {{ display: flex; align-items: center; gap: 6px; color: #8DA5C0; font-size: 11px; }}
  input[type="range"] {{ accent-color: #00A3FF; width: 78px; }}
  #canvasWrap {{ position: relative; width: 100%; height: 470px; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #tooltip {{ position: absolute; display: none; background: #0A1420; border: 1px solid #00A3FF; border-radius: 6px; padding: 8px 10px; font-size: 11px; color: #F8FAFC; pointer-events: none; z-index: 10; box-shadow: 0 4px 14px rgba(0,0,0,0.45); }}
  #legendBar {{ display: flex; justify-content: space-between; align-items: center; padding: 5px 14px; background: #070E17; border-top: 1px solid #162333; font-size: 10.5px; color: #7B93AE; }}
  .los-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }}
</style>
</head>
<body>
<div id="container">
  <div id="topBar">
    <div class="station-badge">
      <span class="pill">{station_id}</span>
      <strong id="lblName" style="color: #FFFFFF; font-size: 13.5px;"></strong>
      <span id="lblType" style="color: #647B96; font-size: 11px;"></span>
    </div>
    <div style="display: flex; gap: 12px; align-items: center; flex-wrap: wrap;">
      <div class="hud-stat">Active: <strong id="hudActive">{initial_pop}</strong></div>
      <div class="hud-stat">Queues: <strong id="hudQueue" style="color:#F59E0B;">0</strong></div>
      <div class="hud-stat">P1: <strong id="hudP1">0</strong></div>
      <div class="hud-stat">P2: <strong id="hudP2">0</strong></div>
      <div class="hud-stat">Conserved Δ: <strong id="hudDelta" style="color:#10B981;">0</strong></div>
      <div class="hud-stat">Trains: <strong id="hudTrain" style="color: #10B981;">EN ROUTE</strong></div>
    </div>
  </div>

  <div id="canvasWrap">
    <canvas id="twinCanvas" width="940" height="470"></canvas>
    <div id="tooltip"></div>
  </div>

  <div id="legendBar">
    <div>
      <span class="los-dot" style="background:#10B981;"></span>LoS A/B Free Flow (&lt;0.43 pax/m²) &nbsp;
      <span class="los-dot" style="background:#F59E0B;"></span>LoS C/D Queueing (0.43–1.08) &nbsp;
      <span class="los-dot" style="background:#EF4444;"></span>LoS E/F Severe (&gt;1.08) &nbsp;
      <span class="los-dot" style="background:#00A3FF; border-radius:50%;"></span>Inbound &nbsp;
      <span class="los-dot" style="background:#F59E0B; border-radius:50%;"></span>Alighting
    </div>
    <div id="archSubtitle" style="font-family: monospace; color:#647B96;"></div>
  </div>

  <div id="controls">
    <button id="btnPlay" class="active">⏸ Pause</button>
    <button id="btnStep">Step ▶</button>
    <button id="btnReset">Reset 🔄</button>
    <div class="slider-grp">
      <span>Speed:</span>
      <button id="btnSpeed" style="padding: 3px 8px;">{initial_speed:.1f}x</button>
    </div>
    <div class="slider-grp">
      <span>Agents:</span>
      <input type="range" id="rngPop" min="40" max="320" value="{initial_pop}">
    </div>
    <div class="slider-grp">
      <span>Headway:</span>
      <input type="range" id="rngHeadway" min="15" max="60" value="{headway_sec}">
    </div>
    <button id="btnHeatmap" class="active">LoS Grid: ON</button>
    <button id="btnEvac" class="alert-btn">🚨 Emergency Evac Drill</button>
    <span id="evacClock" style="color: #EF4444; font-weight: 700; margin-left: auto; display: none;">T-CLEAR: 0.0s</span>
  </div>
</div>

<script>
(function() {{
  const canvas = document.getElementById('twinCanvas');
  const ctx = canvas.getContext('2d');
  const tooltip = document.getElementById('tooltip');
  const stationCfg = {cfg_json};
  const stationName = {safe_name};
  const stationType = {safe_type};

  document.getElementById('lblName').innerText = stationName;
  document.getElementById('lblType').innerText = '(' + stationType + ')';
  document.getElementById('archSubtitle').innerText = stationCfg.platform_style.toUpperCase();

  let isPlaying = true;
  let simSpeed = {float(initial_speed)};
  let showHeatmap = true;
  let evacuationMode = {evac_js};
  let evacStartTime = evacuationMode ? Date.now() : 0;
  let targetPop = {initial_pop};
  let trainHeadway = {headway_sec};

  const W = 940, H = 470;
  const layout = stationCfg.layout;

  // Build layout-specific architectural zones for all 6 stations
  function buildZones(layoutKey) {{
    if (layoutKey === 'deep_island') {{
      // STN_003: Single wide central island platform flanked by Track 1 (bottom) and Track 2 (top)
      return {{
        entrance: {{ x: 18, y: 155, w: 135, h: 160, name: "Subway Entry Vault" }},
        kiosks: {{ x: 32, y: 172, w: 36, h: 54, name: "Ticket Machines" }},
        entryGates: {{ x: 162, y: 242, w: 24, h: 80, name: "Inbound Fare Gates (4)" }},
        exitGates: {{ x: 162, y: 148, w: 24, h: 80, name: "Outbound Fare Gates" }},
        concourse: {{ x: 196, y: 130, w: 225, h: 210, name: "Underground Mezzanine" }},
        escalatorP1: {{ x: 432, y: 245, w: 72, h: 65, name: "Deep Shaft Escalator South" }},
        escalatorP2: {{ x: 432, y: 160, w: 72, h: 65, name: "Deep Shaft Escalator North" }},
        platform1: {{ x: 516, y: 170, w: 400, h: 130, name: "Central Wide Island Platform (NB & SB)" }},
        platform2: {{ x: 516, y: 170, w: 400, h: 130, name: "Central Wide Island Platform (NB & SB)" }},
        track1: {{ x: 516, y: 312, w: 400, h: 48, name: "Track 1 (Inbound Deep Bore)" }},
        track2: {{ x: 516, y: 110, w: 400, h: 48, name: "Track 2 (Outbound Deep Bore)" }},
        exitWest: {{ x: 6, y: 215, w: 14, h: 46, name: "Emergency Stair West" }},
        exitNorth: {{ x: 295, y: 116, w: 54, h: 14, name: "Emergency Vent Shaft N" }},
        exitEastP1: {{ x: 916, y: 215, w: 14, h: 42, name: "Tunnel Cross-Passage E" }},
        exitEastP2: {{ x: 916, y: 175, w: 14, h: 36, name: "Emergency Bore Exit E" }}
      }};
    }} else if (layoutKey === 'elevated_express') {{
      // STN_002: Elevated dual side platforms with center express bypass track
      return {{
        entrance: {{ x: 18, y: 145, w: 140, h: 180, name: "Ground Atrium & Escalator Hall" }},
        kiosks: {{ x: 34, y: 165, w: 38, h: 56, name: "Smartcard Kiosks" }},
        entryGates: {{ x: 168, y: 246, w: 24, h: 86, name: "Inbound Gates (6)" }},
        exitGates: {{ x: 168, y: 140, w: 24, h: 86, name: "Outbound Gates" }},
        concourse: {{ x: 202, y: 95, w: 255, h: 280, name: "Elevated Overpass Bridge" }},
        escalatorP1: {{ x: 468, y: 298, w: 72, h: 68, name: "Overpass Stairs to P1" }},
        escalatorP2: {{ x: 468, y: 102, w: 72, h: 68, name: "Overpass Stairs to P2" }},
        platform1: {{ x: 554, y: 282, w: 360, h: 98, name: "Side Platform 1 (Local Eastbound)" }},
        track1: {{ x: 554, y: 388, w: 360, h: 44, name: "Track 1 (Local Mainline)" }},
        expressTrack: {{ x: 554, y: 212, w: 360, h: 46, name: "Track 3 (Center Express Bypass)" }},
        platform2: {{ x: 554, y: 92, w: 360, h: 98, name: "Side Platform 2 (Local Westbound)" }},
        track2: {{ x: 554, y: 38, w: 360, h: 44, name: "Track 2 (Local Mainline)" }},
        exitWest: {{ x: 6, y: 215, w: 14, h: 48, name: "Plaza Street Exit W" }},
        exitNorth: {{ x: 310, y: 80, w: 56, h: 14, name: "Elevated Stairway N" }},
        exitEastP1: {{ x: 916, y: 312, w: 14, h: 40, name: "Viaduct Egress P1" }},
        exitEastP2: {{ x: 916, y: 118, w: 14, h: 40, name: "Viaduct Egress P2" }}
      }};
    }} else if (layoutKey === 'surface_terminus') {{
      // STN_004: Surface Terminus Plaza with 10 turnstiles & stub-end bumper tracks
      return {{
        entrance: {{ x: 16, y: 110, w: 155, h: 250, name: "City Market Street Plaza" }},
        kiosks: {{ x: 32, y: 135, w: 42, h: 72, name: "Market Ticket Counters" }},
        entryGates: {{ x: 182, y: 250, w: 26, h: 110, name: "High-Capacity Entry Bank (10)" }},
        exitGates: {{ x: 182, y: 115, w: 26, h: 110, name: "Market Plaza Exit Bank" }},
        concourse: {{ x: 220, y: 88, w: 280, h: 294, name: "At-Grade Terminus Concourse" }},
        escalatorP1: {{ x: 512, y: 290, w: 66, h: 68, name: "Bay A Boarding Apron" }},
        escalatorP2: {{ x: 512, y: 112, w: 66, h: 68, name: "Bay B Boarding Apron" }},
        platform1: {{ x: 590, y: 274, w: 300, h: 102, name: "Terminus Platform Bay A" }},
        track1: {{ x: 590, y: 384, w: 285, h: 46, name: "Stub Track 1 (Bumper Stop ->)" }},
        platform2: {{ x: 590, y: 92, w: 300, h: 102, name: "Terminus Platform Bay B" }},
        track2: {{ x: 590, y: 38, w: 285, h: 46, name: "Stub Track 2 (Bumper Stop ->)" }},
        exitWest: {{ x: 4, y: 215, w: 14, h: 52, name: "Market Square Exit" }},
        exitNorth: {{ x: 335, y: 74, w: 60, h: 14, name: "North Arcade Exit" }},
        exitEastP1: {{ x: 894, y: 304, w: 14, h: 42, name: "Headhouse Egress A" }},
        exitEastP2: {{ x: 894, y: 120, w: 14, h: 42, name: "Headhouse Egress B" }}
      }};
    }} else if (layoutKey === 'riverfront_linear') {{
      // STN_005: Elongated linear scenic glass concourse
      return {{
        entrance: {{ x: 16, y: 170, w: 135, h: 130, name: "Riverfront Promenade Entry" }},
        kiosks: {{ x: 30, y: 190, w: 36, h: 46, name: "Promenade Kiosks" }},
        entryGates: {{ x: 160, y: 242, w: 24, h: 72, name: "Inbound Gates (5)" }},
        exitGates: {{ x: 160, y: 156, w: 24, h: 72, name: "Outbound Gates" }},
        concourse: {{ x: 194, y: 135, w: 330, h: 200, name: "Glass Waterfront Corridor" }},
        escalatorP1: {{ x: 536, y: 278, w: 68, h: 60, name: "Riverside Ramp P1" }},
        escalatorP2: {{ x: 536, y: 132, w: 68, h: 60, name: "Cityside Ramp P2" }},
        platform1: {{ x: 616, y: 272, w: 300, h: 98, name: "Platform 1 (Riverside View)" }},
        track1: {{ x: 616, y: 378, w: 300, h: 46, name: "Track 1 (Riverside)" }},
        platform2: {{ x: 616, y: 100, w: 300, h: 98, name: "Platform 2 (Cityside)" }},
        track2: {{ x: 616, y: 46, w: 300, h: 46, name: "Track 2 (Cityside)" }},
        exitWest: {{ x: 4, y: 214, w: 14, h: 46, name: "Riverwalk Exit W" }},
        exitNorth: {{ x: 340, y: 120, w: 58, h: 14, name: "Pier Overlook Exit" }},
        exitEastP1: {{ x: 916, y: 300, w: 14, h: 40, name: "Boardwalk Exit P1" }},
        exitEastP2: {{ x: 916, y: 128, w: 14, h: 40, name: "Boardwalk Exit P2" }}
      }};
    }} else if (layoutKey === 'airport_express') {{
      // STN_006: Airport Express Terminal with luggage check-in & moving travelator
      return {{
        entrance: {{ x: 16, y: 130, w: 165, h: 210, name: "Terminal Arrivals & Check-In Hall" }},
        kiosks: {{ x: 34, y: 150, w: 52, h: 74, name: "Baggage Drop & Express Check-In" }},
        entryGates: {{ x: 190, y: 252, w: 28, h: 88, name: "Wide Luggage Fare Gates" }},
        exitGates: {{ x: 190, y: 132, w: 28, h: 88, name: "Wide Luggage Exit Gates" }},
        concourse: {{ x: 228, y: 95, w: 285, h: 280, name: "Airport Travelator Atrium" }},
        travelator: {{ x: 260, y: 215, w: 220, h: 40, name: "High-Speed Baggage Travelator" }},
        escalatorP1: {{ x: 524, y: 286, w: 72, h: 68, name: "Luggage Lift & Escalator P1" }},
        escalatorP2: {{ x: 524, y: 116, w: 72, h: 68, name: "Luggage Lift & Escalator P2" }},
        platform1: {{ x: 608, y: 274, w: 308, h: 106, name: "Express Spur Platform 1" }},
        track1: {{ x: 608, y: 388, w: 308, h: 46, name: "Track 1 (Airport Express)" }},
        platform2: {{ x: 608, y: 90, w: 308, h: 106, name: "Express Spur Platform 2" }},
        track2: {{ x: 608, y: 36, w: 308, h: 46, name: "Track 2 (Airport Express)" }},
        exitWest: {{ x: 4, y: 212, w: 14, h: 52, name: "Terminal Gate Link W" }},
        exitNorth: {{ x: 350, y: 80, w: 60, h: 14, name: "Skybridge Emergency Exit" }},
        exitEastP1: {{ x: 916, y: 308, w: 14, h: 40, name: "Airside Egress P1" }},
        exitEastP2: {{ x: 916, y: 122, w: 14, h: 40, name: "Airside Egress P2" }}
      }};
    }}
    // Default STN_001: Dual-Level Grand Interchange (4 tracks, 2 wide island platforms)
    return {{
      entrance: {{ x: 18, y: 145, w: 155, h: 180, name: "South Mezzanine & Ticketing" }},
      kiosks: {{ x: 36, y: 165, w: 42, h: 60, name: "Ticketing Kiosks" }},
      entryGates: {{ x: 182, y: 248, w: 26, h: 90, name: "Inbound Turnstiles (8)" }},
      exitGates: {{ x: 182, y: 136, w: 26, h: 90, name: "Outbound Turnstiles" }},
      concourse: {{ x: 218, y: 86, w: 295, h: 298, name: "Grand Transfer Concourse" }},
      escalatorP1: {{ x: 526, y: 285, w: 74, h: 70, name: "Escalator Bank 1 (to P1)" }},
      escalatorP2: {{ x: 526, y: 115, w: 74, h: 70, name: "Escalator Bank 2 (to P2)" }},
      platform1: {{ x: 614, y: 274, w: 300, h: 102, name: "Island Platform 1 (Blue/Red)" }},
      track1: {{ x: 614, y: 382, w: 300, h: 40, name: "Track 1 (Northbound Main)" }},
      track3: {{ x: 614, y: 232, w: 300, h: 36, name: "Track 3 (East Loop)" }},
      platform2: {{ x: 614, y: 94, w: 300, h: 102, name: "Island Platform 2 (Blue/Red)" }},
      track2: {{ x: 614, y: 46, w: 300, h: 40, name: "Track 2 (Southbound Main)" }},
      track4: {{ x: 614, y: 200, w: 300, h: 30, name: "Track 4 (West Loop)" }},
      exitWest: {{ x: 6, y: 215, w: 14, h: 48, name: "Emergency Exit West" }},
      exitNorth: {{ x: 345, y: 72, w: 60, h: 14, name: "Emergency Exit North" }},
      exitEastP1: {{ x: 916, y: 305, w: 14, h: 40, name: "Emergency Exit East P1" }},
      exitEastP2: {{ x: 916, y: 124, w: 14, h: 40, name: "Emergency Exit East P2" }}
    }};
  }}

  const zones = buildZones(layout);

  // Conservation Ledger
  let ledger = {{ spawned: 0, alighted: 0, boarded: 0, exited: 0, evacuated: 0 }};
  let agents = [];
  let agentIdCounter = 1;

  // Train State
  let train1 = {{ x: 350, state: 'EN_ROUTE', countdown: trainHeadway * 22, dwellTimer: 0, y: zones.track1.y + 4, dir: 1 }};
  let train2 = {{ x: 1120, state: 'EN_ROUTE', countdown: trainHeadway * 30, dwellTimer: 0, y: zones.track2.y + 4, dir: -1 }};
  let expressTrain = stationCfg.has_express ? {{ x: 1160, y: zones.expressTrack.y + 6, timer: 240 }} : null;

  class Agent {{
    constructor(x, y, targetPlat, isAlight = false) {{
      this.id = agentIdCounter++;
      this.x = x;
      this.y = y;
      this.targetPlat = targetPlat;
      this.isAlight = isAlight;
      this.baseSpeed = 0.85 + Math.random() * 0.65;
      this.speed = this.baseSpeed;
      this.color = isAlight ? '#F59E0B' : (targetPlat === 'P1' ? '#00A3FF' : '#10B981');
      this.state = isAlight ? 'ALIGHTING' : 'ENTERING';
      this.evacuating = false;
      this.inQueue = false;
      this.waypoints = this.createWaypoints();
      this.wpIndex = 0;
    }}

    createWaypoints() {{
      const eg = zones.entryGates, xg = zones.exitGates;
      const conc = zones.concourse;
      const esc = this.targetPlat === 'P1' ? zones.escalatorP1 : zones.escalatorP2;
      const plat = this.targetPlat === 'P1' ? zones.platform1 : zones.platform2;

      if (this.isAlight) {{
        return [
          {{ x: esc.x + esc.w * 0.5, y: esc.y + esc.h * 0.5 }},
          {{ x: conc.x + conc.w * 0.5, y: conc.y + conc.h * 0.45 }},
          {{ x: xg.x + xg.w * 0.5, y: xg.y + xg.h * 0.5 + (Math.random()*24 - 12) }},
          {{ x: zones.entrance.x + 15, y: zones.entrance.y + zones.entrance.h * 0.45 }}
        ];
      }} else {{
        return [
          {{ x: zones.entrance.x + zones.entrance.w * 0.6, y: zones.entrance.y + zones.entrance.h * 0.5 }},
          {{ x: eg.x + eg.w * 0.5, y: eg.y + eg.h * 0.5 + (Math.random()*26 - 13) }},
          {{ x: conc.x + conc.w * 0.5, y: conc.y + conc.h * 0.55 }},
          {{ x: esc.x + esc.w * 0.5, y: esc.y + esc.h * 0.5 }},
          {{ x: plat.x + 30 + Math.random() * (plat.w - 60), y: plat.y + 16 + Math.random() * (plat.h - 32) }}
        ];
      }}
    }}

    step() {{
      if (this.evacuating) {{
        if (this.targetExit) {{
          const dx = this.targetExit.x - this.x;
          const dy = this.targetExit.y - this.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 8) {{
            ledger.evacuated++;
            return false;
          }}
          this.x += (dx / dist) * this.speed * 1.45 * simSpeed;
          this.y += (dy / dist) * this.speed * 1.45 * simSpeed;
        }}
        return true;
      }}

      // Queue deceleration near turnstiles or escalators
      const nearGates = (this.x >= zones.entryGates.x - 18 && this.x <= zones.entryGates.x + zones.entryGates.w + 10);
      const nearEsc = (this.x >= zones.escalatorP1.x - 12 && this.x <= zones.escalatorP1.x + zones.escalatorP1.w + 10);
      const congestionFactor = Math.max(0.28, 1.0 - (agents.length / 450));
      this.inQueue = (nearGates || nearEsc) && agents.length > 90;
      const effSpeed = this.speed * (this.inQueue ? 0.52 * congestionFactor : congestionFactor) * simSpeed;

      if (this.wpIndex < this.waypoints.length) {{
        const target = this.waypoints[this.wpIndex];
        const dx = target.x - this.x;
        const dy = target.y - this.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 8) {{
          this.wpIndex++;
          if (this.wpIndex >= this.waypoints.length) {{
            if (this.isAlight) {{
              ledger.exited++;
              return false;
            }}
            this.state = 'WAITING';
            this.inQueue = false;
          }}
        }} else {{
          this.x += (dx / dist) * effSpeed;
          this.y += (dy / dist) * effSpeed;
        }}
        return true;
      }} else if (this.state === 'WAITING') {{
        this.x += (Math.random() - 0.5) * 0.4;
        this.y += (Math.random() - 0.5) * 0.4;
        const plat = this.targetPlat === 'P1' ? zones.platform1 : zones.platform2;
        this.x = Math.max(plat.x + 12, Math.min(plat.x + plat.w - 12, this.x));
        this.y = Math.max(plat.y + 12, Math.min(plat.y + plat.h - 12, this.y));

        if (this.targetPlat === 'P1' && train1.state === 'DWELLING' && Math.random() < 0.08 * simSpeed) {{
          ledger.boarded++;
          return false;
        }}
        if (this.targetPlat === 'P2' && train2.state === 'DWELLING' && Math.random() < 0.08 * simSpeed) {{
          ledger.boarded++;
          return false;
        }}
        return true;
      }}
      return true;
    }}
  }}

  function initAgents() {{
    agents = [];
    ledger = {{ spawned: 0, alighted: 0, boarded: 0, exited: 0, evacuated: 0 }};
    for (let i = 0; i < targetPop; i++) {{
      const p = Math.random() < 0.52 ? 'P1' : 'P2';
      let x, y;
      const r = Math.random();
      if (r < 0.24) {{
        x = zones.entrance.x + Math.random() * zones.entrance.w;
        y = zones.entrance.y + Math.random() * zones.entrance.h;
      }} else if (r < 0.58) {{
        x = zones.concourse.x + Math.random() * zones.concourse.w;
        y = zones.concourse.y + Math.random() * zones.concourse.h;
      }} else {{
        const plat = p === 'P1' ? zones.platform1 : zones.platform2;
        x = plat.x + 14 + Math.random() * (plat.w - 28);
        y = plat.y + 14 + Math.random() * (plat.h - 28);
      }}
      const a = new Agent(x, y, p, false);
      if (r >= 0.58) {{ a.state = 'WAITING'; a.wpIndex = a.waypoints.length; }}
      agents.push(a);
      ledger.spawned++;
    }}
    if (evacuationMode) triggerEvac();
  }}
  initAgents();

  function triggerEvac() {{
    evacuationMode = true;
    if (!evacStartTime) evacStartTime = Date.now();
    document.getElementById('evacClock').style.display = 'inline';
    const exits = [zones.exitWest, zones.exitNorth, zones.exitEastP1, zones.exitEastP2];
    agents.forEach(a => {{
      a.evacuating = true;
      a.color = '#EF4444';
      let best = exits[0], bestDist = Infinity;
      exits.forEach(ex => {{
        const d = Math.hypot(ex.x - a.x, ex.y - a.y);
        if (d < bestDist) {{ bestDist = d; best = ex; }}
      }});
      a.targetExit = best;
    }});
  }}

  function updateTrains() {{
    const p1StopX = zones.track1.x + 12;
    const p2StopX = zones.track2.x + 12;

    // Train 1 (supports terminus reversal for STN_004)
    if (train1.state === 'EN_ROUTE') {{
      train1.countdown -= simSpeed;
      if (train1.countdown <= 0) {{ train1.state = 'ARRIVING'; train1.x = -260; }}
    }} else if (train1.state === 'ARRIVING') {{
      train1.x += 6.5 * simSpeed;
      if (train1.x >= p1StopX) {{
        train1.x = p1StopX;
        train1.state = 'DWELLING';
        train1.dwellTimer = 170;
        if (!evacuationMode) {{
          const alightN = 14;
          for (let i = 0; i < alightN; i++) {{
            agents.push(new Agent(train1.x + 25 + Math.random() * 190, zones.platform1.y + zones.platform1.h - 14, 'P1', true));
            ledger.spawned++; ledger.alighted++;
          }}
        }}
      }}
    }} else if (train1.state === 'DWELLING') {{
      train1.dwellTimer -= simSpeed;
      if (train1.dwellTimer <= 0) train1.state = 'DEPARTING';
    }} else if (train1.state === 'DEPARTING') {{
      train1.x += (stationCfg.is_terminus ? -7.5 : 8.0) * simSpeed;
      if (train1.x > 1020 || train1.x < -300) {{
        train1.x = -280;
        train1.state = 'EN_ROUTE';
        train1.countdown = trainHeadway * 25;
      }}
    }}

    // Train 2
    if (train2.state === 'EN_ROUTE') {{
      train2.countdown -= simSpeed;
      if (train2.countdown <= 0) {{ train2.state = 'ARRIVING'; train2.x = stationCfg.is_terminus ? -260 : 1080; }}
    }} else if (train2.state === 'ARRIVING') {{
      train2.x += (stationCfg.is_terminus ? 6.5 : -6.5) * simSpeed;
      const arrived = stationCfg.is_terminus ? (train2.x >= p2StopX) : (train2.x <= p2StopX);
      if (arrived) {{
        train2.x = p2StopX;
        train2.state = 'DWELLING';
        train2.dwellTimer = 170;
        if (!evacuationMode) {{
          const alightN = 12;
          for (let i = 0; i < alightN; i++) {{
            agents.push(new Agent(train2.x + 25 + Math.random() * 190, zones.platform2.y + 14, 'P2', true));
            ledger.spawned++; ledger.alighted++;
          }}
        }}
      }}
    }} else if (train2.state === 'DWELLING') {{
      train2.dwellTimer -= simSpeed;
      if (train2.dwellTimer <= 0) train2.state = 'DEPARTING';
    }} else if (train2.state === 'DEPARTING') {{
      train2.x += (stationCfg.is_terminus ? -7.5 : -8.0) * simSpeed;
      if (train2.x < -300 || train2.x > 1060) {{
        train2.x = stationCfg.is_terminus ? -280 : 1120;
        train2.state = 'EN_ROUTE';
        train2.countdown = trainHeadway * 30;
      }}
    }}

    // Express Bypass Train for STN_002
    if (expressTrain) {{
      expressTrain.timer -= simSpeed;
      if (expressTrain.timer <= 0) {{
        expressTrain.x -= 13 * simSpeed;
        if (expressTrain.x < -340) {{ expressTrain.x = 1160; expressTrain.timer = 260; }}
      }}
    }}
  }}

  function drawTrack(t, isTerminus) {{
    ctx.fillStyle = '#050B12';
    ctx.fillRect(t.x, t.y, t.w, t.h);
    ctx.strokeStyle = '#27384C';
    ctx.lineWidth = 2;
    ctx.strokeRect(t.x, t.y + 10, t.w, 8);
    ctx.strokeRect(t.x, t.y + t.h - 18, t.w, 8);
    if (isTerminus) {{
      // Red bumper stop at east end of stub track
      ctx.fillStyle = '#EF4444';
      ctx.fillRect(t.x + t.w - 6, t.y + 4, 6, t.h - 8);
    }}
  }}

  function drawArchitecture() {{
    ctx.fillStyle = '#08101A';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = '#0E1A29';
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 30) {{ ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }}
    for (let y = 0; y < H; y += 30) {{ ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }}

    // Entrance & Kiosks
    ctx.fillStyle = '#0D1724'; ctx.strokeStyle = '#1E2C3D'; ctx.lineWidth = 1.5;
    ctx.fillRect(zones.entrance.x, zones.entrance.y, zones.entrance.w, zones.entrance.h);
    ctx.strokeRect(zones.entrance.x, zones.entrance.y, zones.entrance.w, zones.entrance.h);
    ctx.fillStyle = '#162436';
    ctx.fillRect(zones.kiosks.x, zones.kiosks.y, zones.kiosks.w, zones.kiosks.h);
    ctx.strokeRect(zones.kiosks.x, zones.kiosks.y, zones.kiosks.w, zones.kiosks.h);

    // Gates
    ctx.fillStyle = '#102235'; ctx.strokeStyle = '#00A3FF';
    ctx.fillRect(zones.entryGates.x, zones.entryGates.y, zones.entryGates.w, zones.entryGates.h);
    ctx.strokeRect(zones.entryGates.x, zones.entryGates.y, zones.entryGates.w, zones.entryGates.h);
    ctx.strokeStyle = '#8B5CF6';
    ctx.fillRect(zones.exitGates.x, zones.exitGates.y, zones.exitGates.w, zones.exitGates.h);
    ctx.strokeRect(zones.exitGates.x, zones.exitGates.y, zones.exitGates.w, zones.exitGates.h);

    // Concourse
    ctx.fillStyle = '#0B1420'; ctx.strokeStyle = '#1E2C3D';
    ctx.fillRect(zones.concourse.x, zones.concourse.y, zones.concourse.w, zones.concourse.h);
    ctx.strokeRect(zones.concourse.x, zones.concourse.y, zones.concourse.w, zones.concourse.h);

    // Airport Travelator if STN_006
    if (zones.travelator) {{
      ctx.fillStyle = '#112233'; ctx.strokeStyle = '#38BDF8'; ctx.setLineDash([6, 4]);
      ctx.fillRect(zones.travelator.x, zones.travelator.y, zones.travelator.w, zones.travelator.h);
      ctx.strokeRect(zones.travelator.x, zones.travelator.y, zones.travelator.w, zones.travelator.h);
      ctx.setLineDash([]);
      ctx.fillStyle = '#38BDF8'; ctx.font = '9.5px monospace';
      ctx.fillText('MOVING WALKWAY // BAGGAGE EXPRESS >>>', zones.travelator.x + 12, zones.travelator.y + 24);
    }}

    // Escalators
    ctx.fillStyle = '#132030'; ctx.strokeStyle = '#F59E0B'; ctx.setLineDash([4, 4]);
    ctx.fillRect(zones.escalatorP1.x, zones.escalatorP1.y, zones.escalatorP1.w, zones.escalatorP1.h);
    ctx.strokeRect(zones.escalatorP1.x, zones.escalatorP1.y, zones.escalatorP1.w, zones.escalatorP1.h);
    ctx.fillRect(zones.escalatorP2.x, zones.escalatorP2.y, zones.escalatorP2.w, zones.escalatorP2.h);
    ctx.strokeRect(zones.escalatorP2.x, zones.escalatorP2.y, zones.escalatorP2.w, zones.escalatorP2.h);
    ctx.setLineDash([]);

    // Platforms
    ctx.fillStyle = '#0E1A29'; ctx.strokeStyle = '#10B981';
    ctx.fillRect(zones.platform1.x, zones.platform1.y, zones.platform1.w, zones.platform1.h);
    ctx.strokeRect(zones.platform1.x, zones.platform1.y, zones.platform1.w, zones.platform1.h);
    if (layout !== 'deep_island') {{
      ctx.fillRect(zones.platform2.x, zones.platform2.y, zones.platform2.w, zones.platform2.h);
      ctx.strokeRect(zones.platform2.x, zones.platform2.y, zones.platform2.w, zones.platform2.h);
    }}

    // Tactile Platform Edges
    ctx.strokeStyle = '#F59E0B'; ctx.setLineDash([6, 6]); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(zones.platform1.x, zones.platform1.y + zones.platform1.h); ctx.lineTo(zones.platform1.x + zones.platform1.w, zones.platform1.y + zones.platform1.h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(zones.platform2.x, zones.platform2.y); ctx.lineTo(zones.platform2.x + zones.platform2.w, zones.platform2.y); ctx.stroke();
    ctx.setLineDash([]);

    // Tracks
    drawTrack(zones.track1, stationCfg.is_terminus);
    drawTrack(zones.track2, stationCfg.is_terminus);
    if (zones.track3) drawTrack(zones.track3, false);
    if (zones.track4) drawTrack(zones.track4, false);
    if (zones.expressTrack) drawTrack(zones.expressTrack, false);

    // Emergency Exits
    ctx.fillStyle = '#10B981';
    [zones.exitWest, zones.exitNorth, zones.exitEastP1, zones.exitEastP2].forEach(ex => {{
      ctx.fillRect(ex.x, ex.y, ex.w, ex.h);
    }});

    // Labels
    ctx.font = '9.5px monospace';
    ctx.fillStyle = '#647B96';
    ctx.fillText(zones.entrance.name.toUpperCase().slice(0, 22), zones.entrance.x + 8, zones.entrance.y + 15);
    ctx.fillStyle = '#00A3FF'; ctx.fillText('IN', zones.entryGates.x + 4, zones.entryGates.y + zones.entryGates.h + 12);
    ctx.fillStyle = '#8B5CF6'; ctx.fillText('OUT', zones.exitGates.x + 2, zones.exitGates.y - 5);
    ctx.fillStyle = '#647B96'; ctx.font = '11px monospace';
    ctx.fillText(zones.concourse.name.toUpperCase(), zones.concourse.x + 28, zones.concourse.y + 24);
    ctx.fillStyle = '#F59E0B'; ctx.font = '9px monospace';
    ctx.fillText('ESC P1', zones.escalatorP1.x + 12, zones.escalatorP1.y + 38);
    ctx.fillText('ESC P2', zones.escalatorP2.x + 12, zones.escalatorP2.y + 38);
    ctx.fillStyle = '#10B981'; ctx.font = '10.5px monospace';
    ctx.fillText(zones.platform1.name.toUpperCase(), zones.platform1.x + 16, zones.platform1.y + 20);
    if (layout !== 'deep_island') {{
      ctx.fillText(zones.platform2.name.toUpperCase(), zones.platform2.x + 16, zones.platform2.y + zones.platform2.h - 10);
    }}
    if (zones.expressTrack) {{
      ctx.fillStyle = '#F59E0B'; ctx.font = '9.5px monospace';
      ctx.fillText('EXPRESS BYPASS TRACK (NON-STOP)', zones.expressTrack.x + 65, zones.expressTrack.y + 26);
    }}
  }}

  function drawTrainEntity(x, y, state, color, label) {{
    if (x > -270 && x < 980) {{
      for (let c = 0; c < 3; c++) {{
        const cx = x + c * 82;
        ctx.fillStyle = '#1E3A5F'; ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.fillRect(cx, y, 76, 30);
        ctx.strokeRect(cx, y, 76, 30);
        ctx.fillStyle = state === 'DWELLING' ? color : '#0369A1';
        ctx.fillRect(cx + 10, y + 8, 20, 12);
        ctx.fillRect(cx + 46, y + 8, 20, 12);
      }}
      ctx.fillStyle = color; ctx.font = '9.5px monospace';
      ctx.fillText(label + ' [' + state + ']', Math.max(8, x), y + 40);
    }}
  }}

  function drawTrains() {{
    drawTrainEntity(train1.x, train1.y, train1.state, '#00A3FF', 'TRAIN 1');
    drawTrainEntity(train2.x, train2.y, train2.state, '#10B981', 'TRAIN 2');
    if (expressTrain && expressTrain.x > -280 && expressTrain.x < 980) {{
      drawTrainEntity(expressTrain.x, expressTrain.y, 'EXPRESS', '#F59E0B', 'EXPRESS');
    }}
  }}

  function drawDensityHeatmap() {{
    if (!showHeatmap) return;
    // Spatial Fruin LoS Grid (30x30 px cells)
    const cell = 30;
    const cols = Math.ceil(W / cell), rows = Math.ceil(H / cell);
    const counts = new Float32Array(cols * rows);
    for (let i = 0; i < agents.length; i++) {{
      const gx = Math.min(cols - 1, Math.max(0, Math.floor(agents[i].x / cell)));
      const gy = Math.min(rows - 1, Math.max(0, Math.floor(agents[i].y / cell)));
      counts[gy * cols + gx] += 1;
    }}
    for (let r = 0; r < rows; r++) {{
      for (let c = 0; c < cols; c++) {{
        const cnt = counts[r * cols + c];
        if (cnt <= 0) continue;
        // Scale 1 agent in 30x30px (~5 m^2 equivalent) to Fruin pax/m^2
        const density = cnt * 0.25;
        let fill;
        if (density >= 1.08) fill = 'rgba(239, 68, 68, 0.34)';
        else if (density >= 0.43) fill = 'rgba(245, 158, 11, 0.24)';
        else fill = 'rgba(16, 185, 129, 0.14)';
        ctx.fillStyle = fill;
        ctx.fillRect(c * cell, r * cell, cell, cell);
      }}
    }}
  }}

  function drawAgents() {{
    agents.forEach(a => {{
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.inQueue ? 3.8 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = a.evacuating ? '#EF4444' : (a.inQueue ? '#F97316' : a.color);
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }});
  }}

  function updateHUD() {{
    document.getElementById('hudActive').innerText = agents.length;
    const qCnt = agents.filter(a => a.inQueue).length;
    document.getElementById('hudQueue').innerText = qCnt;
    const p1Wait = agents.filter(a => a.targetPlat === 'P1' && a.state === 'WAITING').length;
    const p2Wait = agents.filter(a => a.targetPlat === 'P2' && a.state === 'WAITING').length;
    document.getElementById('hudP1').innerText = p1Wait;
    document.getElementById('hudP2').innerText = p2Wait;
    const delta = ledger.spawned - (ledger.boarded + ledger.exited + ledger.evacuated) - agents.length;
    document.getElementById('hudDelta').innerText = delta;
    const trainText = train1.state === 'DWELLING' ? 'BOARDING P1' : (train2.state === 'DWELLING' ? 'BOARDING P2' : 'EN ROUTE');
    document.getElementById('hudTrain').innerText = trainText;

    if (evacuationMode && evacStartTime > 0) {{
      const elapsed = ((Date.now() - evacStartTime) / 1000).toFixed(1);
      document.getElementById('evacClock').innerText = 'T-CLEAR: ' + elapsed + 's (' + agents.length + ' left)';
      if (agents.length === 0) {{
        document.getElementById('evacClock').innerText = 'CLEARED // ' + elapsed + 's';
        document.getElementById('evacClock').style.color = '#10B981';
      }}
    }}
  }}

  function loop() {{
    if (isPlaying) {{
      updateTrains();
      agents = agents.filter(a => a.step());
      if (!evacuationMode && agents.length < targetPop && Math.random() < 0.25 * simSpeed) {{
        const p = Math.random() < 0.52 ? 'P1' : 'P2';
        agents.push(new Agent(zones.entrance.x + 12 + Math.random() * 18, zones.entrance.y + 30 + Math.random() * (zones.entrance.h - 60), p, false));
        ledger.spawned++;
      }}
    }}
    drawArchitecture();
    drawDensityHeatmap();
    drawTrains();
    drawAgents();
    updateHUD();
    requestAnimationFrame(loop);
  }}
  requestAnimationFrame(loop);

  document.getElementById('btnPlay').addEventListener('click', function() {{
    isPlaying = !isPlaying;
    this.innerText = isPlaying ? '⏸ Pause' : '▶ Play';
    this.classList.toggle('active', isPlaying);
  }});
  document.getElementById('btnStep').addEventListener('click', function() {{
    updateTrains();
    agents = agents.filter(a => a.step());
  }});
  document.getElementById('btnReset').addEventListener('click', function() {{
    evacuationMode = false;
    evacStartTime = 0;
    document.getElementById('evacClock').style.display = 'none';
    document.getElementById('evacClock').style.color = '#EF4444';
    initAgents();
  }});
  document.getElementById('btnSpeed').addEventListener('click', function() {{
    if (simSpeed === 1.0) {{ simSpeed = 2.0; }}
    else if (simSpeed === 2.0) {{ simSpeed = 4.0; }}
    else if (simSpeed === 4.0) {{ simSpeed = 0.5; }}
    else {{ simSpeed = 1.0; }}
    this.innerText = simSpeed.toFixed(1) + 'x';
  }});
  document.getElementById('rngPop').addEventListener('input', function(e) {{ targetPop = parseInt(e.target.value); }});
  document.getElementById('rngHeadway').addEventListener('input', function(e) {{ trainHeadway = parseInt(e.target.value); }});
  document.getElementById('btnHeatmap').addEventListener('click', function() {{
    showHeatmap = !showHeatmap;
    this.innerText = showHeatmap ? 'LoS Grid: ON' : 'LoS Grid: OFF';
    this.classList.toggle('active', showHeatmap);
  }});
  document.getElementById('btnEvac').addEventListener('click', function() {{ triggerEvac(); }});

  canvas.addEventListener('mousemove', function(e) {{
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (W / rect.width);
    const my = (e.clientY - rect.top) * (H / rect.height);
    let match = null;
    for (let key in zones) {{
      const z = zones[key];
      if (mx >= z.x && mx <= z.x + z.w && my >= z.y && my <= z.y + z.h) {{ match = z; break; }}
    }}
    if (match) {{
      const inZone = agents.filter(a => a.x >= match.x && a.x <= match.x + match.w && a.y >= match.y && a.y <= match.y + match.h).length;
      const density = (inZone / Math.max(1, (match.w * match.h) / 250)).toFixed(2);
      tooltip.style.display = 'block';
      tooltip.style.left = Math.min(rect.width - 210, e.clientX - rect.left + 12) + 'px';
      tooltip.style.top = Math.min(rect.height - 80, e.clientY - rect.top + 12) + 'px';
      tooltip.innerHTML = '<strong style="color:#00A3FF;">' + match.name + '</strong><br>Commuters: <strong>' + inZone + ' pax</strong><br>Density: <strong>' + density + ' pax/m²</strong>';
    }} else {{
      tooltip.style.display = 'none';
    }}
  }});
  canvas.addEventListener('mouseleave', function() {{ tooltip.style.display = 'none'; }});
}})();
</script>
</body>
</html>
"""
