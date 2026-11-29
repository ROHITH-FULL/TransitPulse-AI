# TransitPulse Sample Datasets & Benchmarks

This directory contains verified benchmark media and sample datasets used for automated testing and computer vision pipeline evaluation.

### Files

1. `demo_passenger_stream.mp4`
   - **Type:** Synthetic Concourse Video Benchmark
   - **Origin:** Programmatically synthesized using OpenCV frames (`computer_vision/video_processor.py`).
   - **License:** MIT License (TransitPulse Project)
   - **Engine:** Evaluated using the Synthetic Simulation Ground-Truth Tracker (`is_synthetic=True`).

2. `realistic_transit_sample.jpg`
   - **Type:** Synthetic Transit Concourse/Platform Benchmark Image
   - **Origin:** Programmatically generated using Python and OpenCV (`scripts/generate_sample_transit_image.py`).
   - **Provenance Disclosure:** This image is an artificial procedural benchmark generated from geometric primitives, floor grid lines, platform safety markings, and stylized pedestrian silhouettes. It is **NOT** a real-world photograph, CCTV capture, or third-party CC0 asset.
   - **Purpose & Scope Limitation:** Used solely for offline functional pipeline testing to verify that image decoding, array validation, and neural/HOG detection execution paths execute without exceptions. Offline testing against this synthetic image validates software pipeline execution only; it does **not** validate real-world object detection accuracy or performance under complex real-world transit concourse lighting, occlusion, or crowd conditions.
   - **License:** MIT License (TransitPulse Project).
