"""
TransitPulse - Streamlit Cloud Entrypoint Alias (frontend/app.py)
Delegates execution to frontend/streamlit_app.py.
"""

import os
import sys

# Ensure repository root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(current_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Execute main Streamlit cloud application
from frontend.streamlit_app import *  # noqa: F401, F403
