#!/usr/bin/env python3

import argparse
import math
import cv2
import numpy as np

AU_KM = 149_597_870.7
C_KM_S = 299_792.458

# Rough circular-orbit assumptions
EARTH_R_AU = 1.000000
MARS_R_AU = 1.523679


def annulus_mask(shape, x, y, r, width=3):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    return (d >= r - width) & (d <= r + width)


def hue_fraction(hsv_pixels, hue_ranges, min_s=70, min_v=40):
    h, s, v = hsv_pixels[:, 0], hsv_pixels[:, 1], hsv_pixels[:, 2]

    ok = (s >= min_s) & (v >= min_v)
    hue_ok = np.zeros_like(ok, dtype=bool)

    for lo, hi in hue_ranges:
        if lo <= hi:
            hue_ok |= (h >= lo) & (h <= hi)
        else:
            # Hue wraparound case, e.g. red near 179/0.
            hue_ok |= (h >= lo) | (h <= hi)

    return float(np.mean(ok & hue_ok))


def detect_sun(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    # Bright yellow Sun blob.
    mask = cv2.inRange(
        hsv,
        np.array([20, 20, 120]),
        np.array([45, 255, 255])
    )

    # Ignore bottom UI overlay.
    mask[int(0.88 * h):, :] = 0

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)

    best = None
    image_center = np.array([w / 2, h / 2])

    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 20:
            continue

        c = np.array(centroids[i])

        # Prefer large yellow components near the image center.
        score = area - 0.05 * np.linalg.norm(c - image_center)

        if best is None or score > best[0]:
            best = (score, c)

    if best is None:
        raise RuntimeError("Could not detect Sun.")

    return tuple(map(float, best[1]))


def detect_colored_planet(img_bgr, sun_xy, planet):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape

    # Ignore bottom UI controls.
    gray2 = gray.copy()
    gray2[int(0.90 * h):, :] = 0

    blurred = cv2.medianBlur(gray2, 5)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=80,
        param2=15,
        minRadius=6,
        maxRadius=18,
    )

    if circles is None:
        raise RuntimeError(f"Could not find any small circles while looking for {planet}.")

    sx, sy = sun_xy
    candidates = []

    for x, y, r in np.round(circles[0]).astype(int):
        if y > int(0.90 * h):
            continue

        ann = annulus_mask(gray.shape, x, y, r, width=3)
        pix = hsv[ann]

        if len(pix) == 0:
            continue

        dist_from_sun = math.hypot(x - sx, y - sy)

        if planet == "earth":
            # NASA Eyes Earth marker/orbit is cyan/blue.
            # OpenCV HSV hue for cyan is roughly 85-105.
            color_score = hue_fraction(
                pix,
                hue_ranges=[(85, 105)],
                min_s=80,
                min_v=40,
            )

            if color_score < 0.15:
                continue

            # Usually only Earth is strongly cyan.
            score = color_score

        elif planet == "mars":
            # Mars marker/orbit is reddish-orange.
            # OpenCV hue for orange/red is roughly 5-25, plus possible red wraparound.
            color_score = hue_fraction(
                pix,
                hue_ranges=[(5, 25), (170, 179)],
                min_s=80,
                min_v=35,
            )

            if color_score < 0.12:
                continue

            # Venus and UI elements can also be orange.
            # In this screenshot style, Mars is the farthest orange planet marker from the Sun.
            score = dist_from_sun + 50 * color_score

        else:
            raise ValueError(f"Unknown planet type: {planet}")

        candidates.append({
            "x": float(x),
            "y": float(y),
            "r": float(r),
            "dist_from_sun_px": float(dist_from_sun),
            "color_score": float(color_score),
            "score": float(score),
        })

    if not candidates:
        raise RuntimeError(f"Could not detect {planet}. Try tuning HSV/Hough settings.")

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[0], candidates


def angle_between_from_sun(sun_xy, a_xy, b_xy):
    sx, sy = sun_xy

    ax, ay = a_xy[0] - sx, a_xy[1] - sy
    bx, by = b_xy[0] - sx, b_xy[1] - sy

    dot = ax * bx + ay * by
    na = math.hypot(ax, ay)
    nb = math.hypot(bx, by)

    cosang = dot / (na * nb)
    cosang = max(-1.0, min(1.0, cosang))

    return math.acos(cosang)


def light_time_text(distance_km):
    light_seconds = distance_km / C_KM_S
    light_minutes = light_seconds / 60.0
    return f"{light_seconds:.1f}s, {light_minutes:.2f}min"


def estimate_distance(image_path, annotate_path=None):
    img = cv2.imread(str(image_path))

    if img is None:
        raise FileNotFoundError(image_path)

    sun_xy = detect_sun(img)

    earth, _ = detect_colored_planet(img, sun_xy, "earth")
    mars, _ = detect_colored_planet(img, sun_xy, "mars")

    earth_xy = (earth["x"], earth["y"])
    mars_xy = (mars["x"], mars["y"])

    theta = angle_between_from_sun(sun_xy, earth_xy, mars_xy)

    d_au = math.sqrt(
        EARTH_R_AU ** 2
        + MARS_R_AU ** 2
        - 2 * EARTH_R_AU * MARS_R_AU * math.cos(theta)
    )

    d_km = d_au * AU_KM

    if annotate_path:
        out = img.copy()

        def mark(pt, label, color):
            x, y = map(int, map(round, pt))
            cv2.circle(out, (x, y), 14, color, 2)
            cv2.circle(out, (x, y), 2, color, -1)
            cv2.putText(
                out,
                label,
                (x + 16, y - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )

        mark(sun_xy, "Sun", (0, 255, 255))
        mark(earth_xy, "Earth", (255, 255, 0))
        mark(mars_xy, "Mars", (0, 128, 255))

        sx, sy = map(int, map(round, sun_xy))
        ex, ey = map(int, map(round, earth_xy))
        mx, my = map(int, map(round, mars_xy))

        cv2.line(out, (sx, sy), (ex, ey), (255, 255, 0), 1)
        cv2.line(out, (sx, sy), (mx, my), (0, 128, 255), 1)

        text = (
            f"angle={math.degrees(theta):.1f} deg, "
            f"d={d_au:.3f} AU = {d_km / 1e6:.1f}M km, "
            f"lt={light_time_text(d_km)}"
        )

        cv2.putText(
            out,
            text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imwrite(str(annotate_path), out)

    return {
        "sun_xy": sun_xy,
        "earth_xy": earth_xy,
        "mars_xy": mars_xy,
        "angle_deg": math.degrees(theta),
        "distance_au": d_au,
        "distance_km": d_km,
        "distance_million_km": d_km / 1e6,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Estimate Earth-Mars distance from a top-down NASA Eyes screenshot."
    )

    parser.add_argument("image", help="Input screenshot PNG/JPG")
    parser.add_argument(
        "--annotate",
        help="Optional output image showing detected Sun/Earth/Mars",
    )

    args = parser.parse_args()

    r = estimate_distance(args.image, args.annotate)

    print(f"Sun px:   ({r['sun_xy'][0]:.1f}, {r['sun_xy'][1]:.1f})")
    print(f"Earth px: ({r['earth_xy'][0]:.1f}, {r['earth_xy'][1]:.1f})")
    print(f"Mars px:  ({r['mars_xy'][0]:.1f}, {r['mars_xy'][1]:.1f})")
    print(f"Sun-centered Earth-Mars angle: {r['angle_deg']:.2f} deg")
    print(f"Estimated distance: {r['distance_au']:.4f} AU")
    print(f"Estimated distance: {r['distance_million_km']:.1f} million km")
    print(f"Light time: {light_time_text(r['distance_km'])}")

    if args.annotate:
        print(f"Wrote annotation: {args.annotate}")


if __name__ == "__main__":
    main()
