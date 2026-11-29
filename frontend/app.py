"""
TransitPulse - Streamlit Cloud Entrypoint Alias (frontend/app.py)
Delegates execution to frontend.streamlit_app.run_app.
"""

import os
import sys

# Ensure repository root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(current_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from frontend.streamlit_app import run_app

if __name__ == "__main__":
    run_app()
