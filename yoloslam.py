"""
Monocular Obstacle SLAM — YOLOv8 + MiDaS-ONNX + Live 3D Map
=============================================================

NO transformers. NO timm. NO torch.hub.
Uses OpenCV DNN to run a tiny MiDaS ONNX file (~25 MB, auto-downloaded once).

Install (once) — these are the ONLY packages needed:
  pip install ultralytics opencv-python numpy matplotlib requests

Controls (camera window):
  Q  — quit
  R  — reset map + robot pose
  D  — toggle depth heatmap overlay
  S  — save 3D map screenshot
"""

import threading
import time
import colorsys
import sys
import os
import urllib.request

import cv2
import numpy as np

import matplotlib
matplotlib.use("TkAgg")   # swap to "Qt5Agg" if TkAgg unavailable
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("\n[ERROR] Run:  pip install ultralytics\n")

# =============================================================================
#  MIDAS ONNX — tiny model, no PyTorch needed for depth
# =============================================================================
# MiDaS v2.1 small — 25 MB, runs via OpenCV DNN (CPU fine)
MIDAS_URL  = (
    "https://github.com/isl-org/MiDaS/releases/download/"
    "v2_1/midas_v21_small_256.onnx"
)
MIDAS_PATH = os.path.join(
    os.path.expanduser("~"), ".cache", "midas_v21_small_256.onnx"
)
MIDAS_INPUT_SIZE = 256   # the model's fixed input resolution

def download_midas_onnx():
    if os.path.exists(MIDAS_PATH):
        print(f"[INFO] MiDaS ONNX found: {MIDAS_PATH}")
        return
    os.makedirs(os.path.dirname(MIDAS_PATH), exist_ok=True)
    print(f"[INFO] Downloading MiDaS ONNX (~25 MB) → {MIDAS_PATH}")
    print("       This happens once; future runs are instant.")

    def progress(count, block_size, total):
        pct = min(count * block_size / total * 100, 100)
        bar = int(pct / 2)
        print(f"\r  [{'█'*bar}{'░'*(50-bar)}] {pct:.0f}%", end="", flush=True)

    urllib.request.urlretrieve(MIDAS_URL, MIDAS_PATH, reporthook=progress)
    print("\n[INFO] Download complete.")

def load_midas_onnx():
    download_midas_onnx()
    net = cv2.dnn.readNetFromONNX(MIDAS_PATH)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("[INFO] MiDaS ONNX loaded (OpenCV DNN).")
    return net

def run_depth_onnx(net, bgr_frame: np.ndarray) -> np.ndarray:
    """
    Returns float32 depth map (H×W) normalised to [0,1].
    0 = very near,  1 = very far.
    MiDaS outputs inverse-depth (high = close) → we invert it.
    """
    h, w = bgr_frame.shape[:2]
    s = MIDAS_INPUT_SIZE

    # pre-process exactly as MiDaS expects
    blob = cv2.dnn.blobFromImage(
        bgr_frame,
        scalefactor = 1.0 / 255.0,
        size        = (s, s),
        mean        = (0.485 * 255, 0.456 * 255, 0.406 * 255),
        swapRB      = True,
        crop        = False,
    )
    # normalise std
    blob[0, 0] /= 0.229
    blob[0, 1] /= 0.224
    blob[0, 2] /= 0.225

    net.setInput(blob)
    raw = net.forward()          # shape: (1, 1, 256, 256) or (1, 256, 256)
    raw = raw.squeeze()          # → (256, 256)

    # invert: MiDaS closer → higher value
    raw = 1.0 / (raw + 1e-6)

    # normalise to [0, 1]
    lo, hi = raw.min(), raw.max()
    if hi > lo:
        raw = (raw - lo) / (hi - lo)
    else:
        raw[:] = 0.5

    # resize back to camera resolution
    raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
    return raw.astype(np.float32)   # 0=near, 1=far

# =============================================================================
#  CONFIGURATION
# =============================================================================
CFG = dict(
    yolo_model       = "yolov8n.pt",
    yolo_conf        = 0.40,
    depth_near       = 0.25,   # metres — closer → danger (red)
    depth_far        = 5.0,    # metres — farther → ignored
    cam_id           = 0,
    cam_w            = 640,
    cam_h            = 480,
    cam_fov_deg      = 65.0,
    yolo_every       = 2,
    depth_every      = 2,
    cloud_pixel_step = 6,
    max_cloud_pts    = 8000,
    plot_fps         = 12,
    orb_features     = 600,
    orb_matches      = 40,
    move_scale       = 0.018,
)

# =============================================================================
#  SHARED STATE
# =============================================================================
_lock       = threading.Lock()
robot_path  = []    # (x, y, z)
point_cloud = []    # (wx, wy, wz, label, is_danger)
cam_frame   = [None]
alive       = [True]

# =============================================================================
#  COLOUR HELPERS
# =============================================================================
_label_rgb: dict = {}

def get_label_rgb(label: str) -> tuple:
    if label not in _label_rgb:
        h = (abs(hash(label)) * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.80, 0.95)
        _label_rgb[label] = (r, g, b)
    return _label_rgb[label]

def to_bgr(rgb: tuple) -> tuple:
    return tuple(int(v * 255) for v in reversed(rgb))

# =============================================================================
#  3-D BACK-PROJECTION
# =============================================================================
def norm_to_metres(d: float | np.ndarray) -> float | np.ndarray:
    return CFG["depth_near"] + d * (CFG["depth_far"] - CFG["depth_near"])

def backproject_bbox(depth_map, x1, y1, x2, y2,
                     label, rx, ry, rz, h, w) -> list:
    fov  = np.radians(CFG["cam_fov_deg"])
    fx   = w / (2.0 * np.tan(fov / 2.0))
    fy   = fx
    cx_i = w / 2.0
    cy_i = h / 2.0
    step = CFG["cloud_pixel_step"]

    x1c, y1c = max(x1, 0), max(y1, 0)
    x2c, y2c = min(x2, w - 1), min(y2, h - 1)
    xs = np.arange(x1c, x2c, step)
    ys = np.arange(y1c, y2c, step)
    if not len(xs) or not len(ys):
        return []

    Xg, Yg = np.meshgrid(xs, ys)
    Xg, Yg = Xg.ravel(), Yg.ravel()

    d_norm = depth_map[Yg, Xg].astype(np.float32)
    d_m    = norm_to_metres(d_norm)

    mask = d_m < CFG["depth_far"] * 0.92
    Xg, Yg, d_m = Xg[mask], Yg[mask], d_m[mask]
    if not len(Xg):
        return []

    Xc =  (Xg - cx_i) / fx * d_m
    Yc = -(Yg - cy_i) / fy * d_m
    Zc =  d_m

    danger = CFG["depth_near"] * 3.0
    return [
        (float(rx + Xc[i]), float(ry + Yc[i]), float(rz + Zc[i]),
         label, bool(d_m[i] < danger))
        for i in range(len(Xg))
    ]

# =============================================================================
#  CAMERA + INFERENCE THREAD
# =============================================================================
def camera_thread(midas_net, yolo):
    cap = cv2.VideoCapture(CFG["cam_id"])
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        alive[0] = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG["cam_w"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["cam_h"])

    orb      = cv2.ORB_create(CFG["orb_features"])
    bf       = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev_kp  = None
    prev_des = None

    rx, ry, rz  = 0.0, 0.0, 0.0
    depth_map    = None
    show_depth   = False
    fidx         = 0

    while alive[0]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        # ── ODOMETRY ────────────────────────────────────────────────────────
        kp, des = orb.detectAndCompute(gray, None)
        if prev_des is not None and des is not None and len(kp) > 4:
            matches = bf.match(prev_des, des)
            matches = sorted(matches, key=lambda m: m.distance)[: CFG["orb_matches"]]
            if len(matches) >= 6:
                src  = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                dst  = np.float32([kp[m.trainIdx].pt      for m in matches])
                flow = dst - src
                dx   = float(np.median(flow[:, 0]))
                dy   = float(np.median(flow[:, 1]))
                dz   = float(np.median(np.linalg.norm(flow, axis=1))) \
                       * CFG["move_scale"] * 0.4
                rx  += dx * CFG["move_scale"]
                ry  -= dy * CFG["move_scale"]
                rz  += dz
                with _lock:
                    robot_path.append((rx, ry, rz))
                for s, d in zip(src, dst):
                    spd   = float(np.linalg.norm(d - s))
                    ratio = min(spd / 12.0, 1.0)
                    col   = (0, int(255 * (1 - ratio)), int(255 * ratio))
                    cv2.arrowedLine(disp, s.astype(int), d.astype(int),
                                    col, 1, tipLength=0.35)
        prev_kp, prev_des = kp, des

        # ── DEPTH (ONNX) ────────────────────────────────────────────────────
        if fidx % CFG["depth_every"] == 0:
            depth_map = run_depth_onnx(midas_net, frame)

        if show_depth and depth_map is not None:
            hm = cv2.applyColorMap(
                (depth_map * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            disp = cv2.addWeighted(disp, 0.4, hm, 0.6, 0)

        # ── YOLO ────────────────────────────────────────────────────────────
        new_pts = []
        if fidx % CFG["yolo_every"] == 0:
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = yolo(rgb, conf=CFG["yolo_conf"], verbose=False)[0]

            for box in results.boxes:
                cls_id = int(box.cls[0])
                label  = yolo.names[cls_id]
                conf   = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])

                rgb_c = get_label_rgb(label)
                bgr_c = to_bgr(rgb_c)

                cx_b  = int(np.clip((x1 + x2) / 2, 0, w - 1))
                cy_b  = int(np.clip((y1 + y2) / 2, 0, h - 1))
                obj_dm = None
                if depth_map is not None:
                    obj_dm = norm_to_metres(float(depth_map[cy_b, cx_b]))

                is_danger = obj_dm is not None and obj_dm < CFG["depth_near"] * 3

                # bounding box
                cv2.rectangle(disp, (x1, y1), (x2, y2), bgr_c,
                              3 if is_danger else 2)

                # label pill
                dist_txt = f"{obj_dm:.2f}m" if obj_dm else "?"
                pill     = f" {label}  {conf:.0%}  [{dist_txt}] "
                (tw, th), _ = cv2.getTextSize(
                    pill, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
                pill_y = max(y1 - 2, th + 4)
                cv2.rectangle(disp,
                              (x1, pill_y - th - 4), (x1 + tw, pill_y + 2),
                              bgr_c, -1)
                cv2.putText(disp, pill, (x1, pill_y - 2),
                            cv2.FONT_HERSHEY_DUPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)

                # depth bar
                if obj_dm is not None:
                    bar_ratio = np.clip(obj_dm / CFG["depth_far"], 0, 1)
                    bar_h     = int(bar_ratio * max(y2 - y1, 1))
                    bar_col   = (0, 0, 220) if is_danger else (0, 200, 80)
                    cv2.rectangle(disp,
                                  (x2 + 4, y1), (x2 + 12, y1 + bar_h),
                                  bar_col, -1)
                    cv2.rectangle(disp,
                                  (x2 + 4, y1), (x2 + 12, y2),
                                  (70, 70, 70), 1)

                # 3-D back-projection
                if depth_map is not None:
                    pts = backproject_bbox(
                        depth_map, x1, y1, x2, y2,
                        label, rx, ry, rz, h, w)
                    new_pts.extend(pts)

        if new_pts:
            with _lock:
                point_cloud.extend(new_pts)
                if len(point_cloud) > CFG["max_cloud_pts"]:
                    point_cloud[:] = point_cloud[-CFG["max_cloud_pts"]:]

        # ── HUD ─────────────────────────────────────────────────────────────
        for i, txt in enumerate([
            f"X:{rx:+.2f}  Y:{ry:+.2f}  Z:{rz:+.2f}",
            f"Cloud: {len(point_cloud)} pts",
            "Q=quit  R=reset  D=depth  S=save",
        ]):
            cv2.putText(disp, txt, (8, 22 + i * 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (0, 255, 220), 1, cv2.LINE_AA)

        with _lock:
            cam_frame[0] = disp.copy()

        cv2.imshow("Obstacle Detection  (Q / R / D / S)", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            alive[0] = False
            break
        elif key == ord('r'):
            with _lock:
                robot_path.clear()
                point_cloud.clear()
            rx, ry, rz = 0.0, 0.0, 0.0
            fidx = 0
            continue
        elif key == ord('d'):
            show_depth = not show_depth
        elif key == ord('s'):
            fname = f"obstacle_map_{int(time.time())}.png"
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            print(f"[INFO] Saved → {fname}")

        fidx += 1

    cap.release()
    cv2.destroyAllWindows()

# =============================================================================
#  LIVE 3-D PLOT  (main thread)
# =============================================================================
def run_3d_plot():
    plt.ion()
    fig = plt.figure(figsize=(13, 8), facecolor="#080c14")
    ax  = fig.add_subplot(111, projection="3d")

    interval = 1.0 / CFG["plot_fps"]

    while alive[0]:
        t0 = time.time()

        with _lock:
            path_snap  = list(robot_path)
            cloud_snap = list(point_cloud)

        ax.cla()
        ax.set_facecolor("#080c14")
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor("#1a2030")
        ax.grid(True, color="#1a2030", linewidth=0.5)
        ax.tick_params(colors="#55667a", labelsize=7)
        ax.set_xlabel("X  left/right", color="#55667a", fontsize=8, labelpad=4)
        ax.set_ylabel("Z  depth",      color="#55667a", fontsize=8, labelpad=4)
        ax.set_zlabel("Y  height",     color="#55667a", fontsize=8, labelpad=4)

        # group by (label, danger)
        groups: dict = {}
        for wx, wy, wz, lbl, iso in cloud_snap:
            groups.setdefault((lbl, iso), []).append((wx, wz, wy))

        n_danger = 0
        for (lbl, iso), pts in groups.items():
            arr = np.asarray(pts, dtype=np.float32)
            if iso:
                n_danger += len(arr)
                c, mark, sz, alp = [[1.0, 0.15, 0.15]] * len(arr), "^", 20, 0.90
                zlbl = f"⚠ {lbl}"
            else:
                rgb = get_label_rgb(lbl)
                c, mark, sz, alp = [rgb] * len(arr), "o", 5, 0.55
                zlbl = lbl
            ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2],
                       c=c, s=sz, alpha=alp, marker=mark,
                       label=zlbl, depthshade=True)

        # robot path
        if len(path_snap) > 1:
            ax.plot([p[0] for p in path_snap],
                    [p[2] for p in path_snap],
                    [p[1] for p in path_snap],
                    color="#3a9ef5", linewidth=1.6, alpha=0.9, label="Robot path")

        # robot position
        if path_snap:
            lx, ly, lz = path_snap[-1]
            ax.scatter([lx], [lz], [ly], c="white", s=180, zorder=10,
                       marker="D", edgecolors="#3a9ef5", linewidths=2,
                       label="Robot")
            ax.scatter([lx], [lz], [0], c="#3a9ef5", s=50, alpha=0.2, marker="x")

        handles, labels_ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels_, loc="upper left", fontsize=7,
                      framealpha=0.25, facecolor="#0d1520",
                      labelcolor="white", markerscale=1.8)

        fig.suptitle(
            f"Live 3D Obstacle Map  ·  {len(cloud_snap)} pts  ·  "
            f"{n_danger} danger pts",
            color="white", fontsize=11, fontweight="bold", y=0.97)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.pause(max(0.001, interval - (time.time() - t0)))

    plt.ioff()
    plt.close("all")

# =============================================================================
#  ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    print("=" * 55)
    print("  Obstacle SLAM  —  YOLOv8 + MiDaS-ONNX")
    print("=" * 55)

    midas_net = load_midas_onnx()
    yolo      = YOLO(CFG["yolo_model"])
    print("[INFO] All models ready.\n")

    cam_t = threading.Thread(
        target=camera_thread,
        args=(midas_net, yolo),
        daemon=True,
    )
    cam_t.start()
    time.sleep(1.5)

    try:
        run_3d_plot()
    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")
    finally:
        alive[0] = False
        cam_t.join(timeout=4)
        print("[INFO] Done.")