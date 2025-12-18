#!/usr/bin/env python3
"""
Simple launcher for the Voice Cloning Web App
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """Launch the Streamlit web app."""
    print("🎤 Voice Cloning System - Web App Launcher")
    print("=" * 50)

    # Check if web_app.py exists
    web_app_path = Path(__file__).parent / "web_app.py"
    if not web_app_path.exists():
        print("❌ Error: web_app.py not found!")
        sys.exit(1)

    # Check if streamlit is installed
    try:
        import streamlit
        print("✅ Streamlit is installed")
    except ImportError:
        print("❌ Error: Streamlit is not installed!")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)

    print("🚀 Launching web app...")
    print("📱 Open your browser to: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 50)

    # Launch streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(web_app_path), "--server.headless", "true"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 Web app stopped.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error launching web app: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()