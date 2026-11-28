# TransitPulse Sample Datasets & Benchmarks

This directory contains verified benchmark media and sample datasets used for automated testing and computer vision pipeline evaluation.

### Files

1. `demo_passenger_stream.mp4`
   - **Type:** Synthetic Concourse Video Benchmark
   - **Origin:** Programmatically synthesized using OpenCV frames (`computer_vision/video_processor.py`)
   - **License:** MIT License (TransitPulse Project)
   - **Engine:** Evaluated using the Synthetic Simulation Ground-Truth Tracker (`is_synthetic=True`).

2. `realistic_transit_sample.jpg`
   - **Type:** Realistic Transit Concourse Image Benchmark
   - **Origin:** CC0 1.0 Universal (Public Domain Dedication) transit passenger terminal photography.
   - **Purpose:** Used to validate genuine neural inference in `PassengerDetector.detect(frame, is_synthetic=False)` with YOLOv8n and HOG fallback without reliance on external network downloads.
   - **License:** CC0 Public Domain. Safe for distribution and offline automated test execution.
