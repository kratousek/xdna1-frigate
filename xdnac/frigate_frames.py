# SPDX-License-Identifier: Apache-2.0
"""Save calibration images from your own cameras through Frigate's HTTP API.

    python3 -m xdnac.frigate_frames --frigate http://192.0.2.20:5000 --out-dir calib

Takes frames from all enabled cameras at different times of day: the current frame (`/api/<camera>/latest.jpg`) and,
if Frigate keeps recordings, frames from 6, 12 and 18 hours ago (`/api/<camera>/recordings/<time>/snapshot.jpg`).
The files are numbered in that mixed order, because the compiler uses the first 8 in name order. If there are too
few, it adds current frames at intervals of --interval seconds.

Uses Frigate's internal API port 5000, which has no login. Port 8971 (with login) does not work here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

import cv2
import numpy as np

HOURS_AGO = (0, 12, 6, 18)  # the order spreads the first frames over the day


def frigate_url(arg: str) -> str:
    """'192.0.2.20', '192.0.2.20:5000' or 'http://frigate:5000/' -> 'http://192.0.2.20:5000'."""
    url = arg.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    parts = urllib.parse.urlsplit(url)
    if parts.port is None:
        url = f"{parts.scheme}://{parts.hostname}:5000"
    return url


def fetch(url: str, timeout: float = 20.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (the user's own Frigate)
        return resp.read()


def enabled_cameras(base: str) -> List[str]:
    try:
        cfg = json.loads(fetch(f"{base}/api/config"))
    except urllib.error.HTTPError as exc:
        hint = ""
        if exc.code in (400, 401, 403):
            hint = " (use port 5000, which has no login; 8971 needs one and does not work here)"
        raise SystemExit(f"Frigate API {base}/api/config: HTTP {exc.code}{hint}")
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(
            f"cannot reach Frigate's API at {base} ({getattr(exc, 'reason', exc)}).\n"
            "Give the address of the Frigate machine with port 5000. In Docker, port 5000 must be published "
            "(ports: \"5000:5000\"); it has no login, so publish it only to your local network."
        )
    cams = [name for name, c in (cfg.get("cameras") or {}).items() if c.get("enabled", True)]
    if not cams:
        raise SystemExit("Frigate's configuration has no enabled cameras")
    return cams


def frame(base: str, cam: str, hours_ago: int) -> Optional[np.ndarray]:
    cam_q = urllib.parse.quote(cam)
    if hours_ago == 0:
        url = f"{base}/api/{cam_q}/latest.jpg"
    else:
        url = f"{base}/api/{cam_q}/recordings/{int(time.time()) - hours_ago * 3600}/snapshot.jpg"
    try:
        data = fetch(url)
    except (urllib.error.URLError, OSError):
        return None  # no recording at that time, camera offline, ...
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 100:
        return None
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Save calibration images from Frigate's cameras")
    ap.add_argument("--frigate", required=True, help="Frigate's address, e.g. http://192.0.2.20:5000")
    ap.add_argument("--out-dir", default="calib", help="where the images go (default: calib)")
    ap.add_argument("--count", type=int, default=8, help="number of images (default 8, what the compiler uses)")
    ap.add_argument("--interval", type=float, default=20.0,
                    help="seconds between extra current frames when recordings give too few (default 20)")
    args = ap.parse_args()

    base = frigate_url(args.frigate)
    cams = enabled_cameras(base)
    print(f"Frigate {base}: {len(cams)} enabled cameras ({', '.join(cams)})", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    saved = 0

    def save(img: np.ndarray, cam: str, when: str) -> None:
        nonlocal saved
        name = f"{saved:02d}-{cam}-{when}.jpg"
        cv2.imwrite(os.path.join(args.out_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
        print(f"  {name} ({img.shape[1]}x{img.shape[0]})", flush=True)

    # every camera at every time, with the times rotated between cameras so that the first frames mix them
    for r in range(len(HOURS_AGO)):
        for i, cam in enumerate(cams):
            if saved >= args.count:
                break
            h = HOURS_AGO[(r + i) % len(HOURS_AGO)]
            img = frame(base, cam, h)
            if img is not None:
                save(img, cam, "now" if h == 0 else f"{h}h-ago")

    rounds = 0
    while saved < args.count and rounds < 2 * args.count:
        if rounds == 0:
            print(f"only {saved} frames from recordings and current views; adding current frames every "
                  f"{args.interval:.0f} s", flush=True)
        time.sleep(args.interval)
        for cam in cams:
            if saved >= args.count:
                break
            img = frame(base, cam, 0)
            if img is not None:
                save(img, cam, f"now{rounds + 1}")
        rounds += 1

    if saved < args.count:
        raise SystemExit(f"got only {saved} usable frames from Frigate; put at least {args.count} JPEG images from "
                         f"your cameras into {args.out_dir} yourself")
    print(f"saved {saved} images in {args.out_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
