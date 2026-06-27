"""
Monocular Visual SLAM – 3D Map + Obstacle Cloud
================================================
Controls:
  Q  – quit
  R  – reset map

Requirements:
  pip install opencv-python numpy matplotlib
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # change to "Qt5Agg" if TkAgg is not available
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3-D projection)
import threading
import time

# ─────────────────────────────────────────────
#  TUNING KNOBS
# ─────────────────────────────────────────────
MAX_FEATURES   = 1500
MATCH_KEEP     = 60           # top-N matches used per frame
SCALE          = 0.02         # pixel-motion → world-unit scale
DEPTH_SCALE    = 0.3          # controls how "deep" landmarks appear
MIN_MATCHES    = 8            # skip frame if fewer matches
OBSTACLE_DIST  = 0.4          # landmark closer than this = obstacle (red)
MAP_SKIP       = 3            # add a landmark point every N frames


# ─────────────────────────────────────────────
#  SHARED STATE  (written by camera thread,
#                read by plot thread)
# ─────────────────────────────────────────────
lock = threading.Lock()

robot_path   = []             # list of (x, y, z) robot positions
landmarks    = []             # list of (x, y, z, is_obstacle)
camera_frame = [None]         # latest annotated BGR frame
running      = [True]


# ─────────────────────────────────────────────
#  CAMERA / SLAM THREAD
# ─────────────────────────────────────────────
def slam_thread():
    orb = cv2.ORB_create(MAX_FEATURES)
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera 0")
        running[0] = False
        return

    prev_kp  = None
    prev_des = None
    prev_pts = None           # keypoint XY arrays for optical-flow magnitude

    # Robot pose (simple integration – good enough for demo)
    rx, ry, rz = 0.0, 0.0, 0.0
    frame_idx  = 0

    while running[0]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(gray, None)
        display = frame.copy()

        if prev_des is not None and des is not None and len(kp) > 0:
            matches = bf.match(prev_des, des)
            matches = sorted(matches, key=lambda m: m.distance)
            best    = matches[:MATCH_KEEP]

            if len(best) >= MIN_MATCHES:
                # ── extract matched point pairs ──────────────────
                src_pts = np.float32([prev_kp[m.queryIdx].pt for m in best])
                dst_pts = np.float32([kp[m.trainIdx].pt      for m in best])

                # ── motion vector (camera translation) ──────────
                flow    = dst_pts - src_pts          # (N,2)
                dx      = float(np.median(flow[:, 0]))
                dy      = float(np.median(flow[:, 1]))

                # Forward motion  estimated from optical-flow magnitude
                # (objects grow when we approach → flow diverges)
                flow_mag = np.linalg.norm(flow, axis=1)
                dz       = float(np.median(flow_mag)) * SCALE * 0.5

                # Update robot pose
                rx += dx * SCALE
                ry -= dy * SCALE      # screen-Y is inverted
                rz += dz

                with lock:
                    robot_path.append((rx, ry, rz))

                # ── draw feature tracks ──────────────────────────
                for s, d in zip(src_pts, dst_pts):
                    p1 = (int(s[0]), int(s[1]))
                    p2 = (int(d[0]), int(d[1]))
                    mag = float(np.linalg.norm(d - s))
                    # colour by speed: slow=green, fast=red
                    ratio = min(mag / 15.0, 1.0)
                    color = (int(ratio * 0), int((1 - ratio) * 220), int(ratio * 220))
                    cv2.arrowedLine(display, p1, p2, color, 1, tipLength=0.3)

                # ── add landmarks every MAP_SKIP frames ─────────
                if frame_idx % MAP_SKIP == 0:
                    h, w = gray.shape
                    cx, cy = w / 2.0, h / 2.0

                    new_landmarks = []
                    for m, dp in zip(best, dst_pts):
                        px, py = dp
                        # Depth heuristic: features with high response → closer
                        response = kp[m.trainIdx].response
                        depth = DEPTH_SCALE / (response + 1e-6) * 10.0
                        depth = np.clip(depth, 0.1, 3.0)

                        lx = rx + (px - cx) / w * depth
                        ly = ry - (py - cy) / h * depth
                        lz = rz + depth

                        is_obs = depth < OBSTACLE_DIST
                        new_landmarks.append((lx, ly, lz, is_obs))

                    with lock:
                        landmarks.extend(new_landmarks)
                        # cap total landmarks to keep plot fast
                        if len(landmarks) > 4000:
                            landmarks[:] = landmarks[-4000:]

                # ── HUD overlay ──────────────────────────────────
                cv2.putText(display, f"Pose  X:{rx:+.2f}  Y:{ry:+.2f}  Z:{rz:+.2f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
                cv2.putText(display, f"Matches: {len(best)}  |  Landmarks: {len(landmarks)}",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
                cv2.putText(display, "Q=quit  R=reset", (10, display.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        prev_kp  = kp
        prev_des = des
        frame_idx += 1

        with lock:
            camera_frame[0] = display.copy()

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            running[0] = False
            break
        elif key == ord('r'):
            with lock:
                robot_path.clear()
                landmarks.clear()
            rx, ry, rz = 0.0, 0.0, 0.0
            frame_idx = 0

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  MATPLOTLIB 3-D PLOT (main thread)
# ─────────────────────────────────────────────
def run_plot():
    plt.ion()
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection='3d')
    fig.suptitle("Visual SLAM – 3D Map", fontsize=13, fontweight='bold')

    scatter_safe  = None
    scatter_obs   = None
    path_line     = None
    robot_dot     = None

    while running[0]:
        with lock:
            path_snap = list(robot_path)
            lm_snap   = list(landmarks)

        ax.cla()
        ax.set_xlabel("X (left/right)")
        ax.set_ylabel("Z (forward)")
        ax.set_zlabel("Y (up/down)")
        ax.set_title("Blue path = robot  |  Green = free space  |  Red = obstacle")
        ax.grid(True)

        # ── landmarks ────────────────────────────────────────────
        if lm_snap:
            arr      = np.array([(l[0], l[1], l[2]) for l in lm_snap])
            is_obs   = np.array([l[3]               for l in lm_snap], dtype=bool)

            safe = arr[~is_obs]
            obs  = arr[is_obs]

            if len(safe) > 0:
                ax.scatter(safe[:, 0], safe[:, 2], safe[:, 1],
                           c='limegreen', s=3, alpha=0.5, label='Landmarks')
            if len(obs) > 0:
                ax.scatter(obs[:, 0],  obs[:, 2],  obs[:, 1],
                           c='red',       s=12, alpha=0.8, label='Obstacles', marker='^')

        # ── robot path ───────────────────────────────────────────
        if len(path_snap) > 1:
            px = [p[0] for p in path_snap]
            pz = [p[2] for p in path_snap]
            py = [p[1] for p in path_snap]
            ax.plot(px, pz, py, '-b', linewidth=1.5, label='Robot path')

        # ── robot current position ───────────────────────────────
        if path_snap:
            last = path_snap[-1]
            ax.scatter([last[0]], [last[2]], [last[1]],
                       c='dodgerblue', s=120, zorder=5,
                       marker='o', edgecolors='white', linewidths=1,
                       label='Robot')
            # small "shadow" on floor
            ax.scatter([last[0]], [last[2]], [0],
                       c='blue', s=40, alpha=0.3, marker='x')

        ax.legend(loc='upper left', fontsize=8)
        plt.tight_layout()
        plt.pause(0.05)

        # ── OpenCV window (show camera feed) ─────────────────────
        with lock:
            frame = camera_frame[0]
        if frame is not None:
            cv2.imshow("SLAM – Camera Feed  (Q=quit, R=reset)", frame)
            cv2.waitKey(1)

    plt.ioff()
    plt.close('all')


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=slam_thread, daemon=True)
    t.start()

    # small delay so camera opens before plot appears
    time.sleep(1.0)

    try:
        run_plot()
    except KeyboardInterrupt:
        running[0] = False

    running[0] = False
    t.join(timeout=3)
    print("Done.")