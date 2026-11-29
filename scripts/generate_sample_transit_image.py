"""
TransitPulse AI - Reproducible Synthetic Transit Platform Image Generator
Generates a deterministic synthetic transit concourse/platform benchmark image
for offline computer vision and object detection pipeline evaluation.
"""

import os
import hashlib
import numpy as np
import cv2


def generate_synthetic_transit_image(
    output_path: str = "data/samples/realistic_transit_sample.jpg",
    width: int = 640,
    height: int = 480,
    seed: int = 42
) -> str:
    """
    Renders a deterministic synthetic metro station platform image.
    Uses geometric shapes, floor tiles, platform markings, signage, and stylized
    pedestrian figures to benchmark offline detection and HUD rendering pipelines.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Base Concourse Architecture (BGR gradient background)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Upper concourse wall / ceiling gradient
    for y in range(int(height * 0.45)):
        ratio = y / (height * 0.45)
        # Deep blue-gray to neutral steel gray
        c = int(45 + ratio * 35)
        img[y, :] = (c + 10, c + 5, c)

    # Floor pavement gradient (lower half)
    for y in range(int(height * 0.45), height):
        ratio = (y - height * 0.45) / (height * 0.55)
        # Perspective floor darkening
        c = int(55 - ratio * 20)
        img[y, :] = (c, c + 2, c + 4)

    # 2. Concourse Floor Perspective Grid
    vanish_y = int(height * 0.45)
    for x in range(0, width + 60, 50):
        cv2.line(img, (x, vanish_y), (int(width * 0.5 + (x - width * 0.5) * 1.8), height), (40, 42, 45), 1)
    for y_step in [int(height * 0.52), int(height * 0.62), int(height * 0.75), int(height * 0.90)]:
        cv2.line(img, (0, y_step), (width, y_step), (40, 42, 45), 1)

    # 3. Platform Safety Boundary (Yellow tactile line)
    yellow_y = int(height * 0.55)
    cv2.line(img, (0, yellow_y), (width, yellow_y), (0, 205, 250), 3)
    # Tactile warning blocks
    for x in range(0, width, 25):
        cv2.rectangle(img, (x, yellow_y - 2), (x + 15, yellow_y + 2), (0, 220, 255), -1)

    # 4. Structural Columns / Architectural Pillars
    pillars = [(int(width * 0.18), int(width * 0.28)), (int(width * 0.72), int(width * 0.82))]
    for px1, px2 in pillars:
        cv2.rectangle(img, (px1, int(height * 0.15)), (px2, int(height * 0.78)), (35, 38, 42), -1)
        cv2.rectangle(img, (px1, int(height * 0.15)), (px2, int(height * 0.78)), (65, 70, 78), 2)
        # Column reflection on polished floor
        cv2.rectangle(img, (px1, int(height * 0.78)), (px2, int(height * 0.88)), (42, 44, 48), -1)

    # 5. Overhead Information Signage
    sign_x1, sign_y1 = int(width * 0.32), int(height * 0.08)
    sign_x2, sign_y2 = int(width * 0.68), int(height * 0.22)
    cv2.rectangle(img, (sign_x1, sign_y1), (sign_x2, sign_y2), (18, 22, 28), -1)
    cv2.rectangle(img, (sign_x1, sign_y1), (sign_x2, sign_y2), (0, 163, 255), 2)
    cv2.putText(
        img,
        "PLATFORM 1 - SYNTHETIC",
        (sign_x1 + 18, sign_y1 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 163, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "BENCHMARK CONCOURSE",
        (sign_x1 + 25, sign_y1 + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )

    # 6. Stylized Pedestrian Silhouettes (Deterministic positions)
    pedestrians = [
        {"cx": 240, "base_y": 380, "w": 36, "h": 90, "color": (190, 160, 140)},
        {"cx": 310, "base_y": 360, "w": 32, "h": 82, "color": (160, 180, 200)},
        {"cx": 380, "base_y": 395, "w": 38, "h": 96, "color": (140, 150, 175)},
        {"cx": 460, "base_y": 340, "w": 28, "h": 72, "color": (180, 170, 160)},
    ]

    for p in pedestrians:
        cx, base_y = p["cx"], p["base_y"]
        pw, ph = p["w"], p["h"]
        head_r = int(pw * 0.28)
        head_y = base_y - ph + head_r
        # Drop shadow on floor
        cv2.ellipse(img, (cx, base_y + 2), (int(pw * 0.6), int(pw * 0.25)), 0, 0, 360, (25, 25, 28), -1)
        # Legs / Lower body
        cv2.rectangle(img, (cx - int(pw * 0.35), base_y - int(ph * 0.45)), (cx + int(pw * 0.35), base_y), (30, 32, 35), -1)
        # Torso / Jacket
        cv2.rectangle(img, (cx - int(pw * 0.45), base_y - ph + int(head_r * 1.8)), (cx + int(pw * 0.45), base_y - int(ph * 0.42)), p["color"], -1)
        # Head
        cv2.circle(img, (cx, head_y), head_r, (200, 185, 175), -1)

    # Save to output path with standard JPEG compression
    cv2.imwrite(output_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Compute checksum
    with open(output_path, "rb") as f:
        file_bytes = f.read()
    sha256 = hashlib.sha256(file_bytes).hexdigest()

    print(f"Generated synthetic transit sample: {output_path}")
    print(f"Dimensions: {width}x{height}, Size: {len(file_bytes)} bytes, SHA-256: {sha256}")
    return output_path


if __name__ == "__main__":
    generate_synthetic_transit_image()
