"""
TransitPulse - Operations Copilot Module
Delegates to render_operations_copilot_page.
"""
from frontend.pages.operations_copilot import render_operations_copilot_page as render_copilot_page

__all__ = ["render_copilot_page"]

if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Operations Copilot")
