import cv2
import numpy as np
import open3d as o3d
from collections import deque

cap = cv2.VideoCapture(0)  # Change to 1 if needed

print("Press 'q' to generate 3D map")

points = deque(maxlen=50000)  # limit memory
colors = deque(maxlen=50000)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Simple feature points for demo
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=800, qualityLevel=0.01, minDistance=10)

    if corners is not None:
        for corner in corners:
            x, y = corner[0]
            # Fake depth based on position (for visualization only)
            depth = 8.0 - (y / 50)
            points.append([x/40 - 8, -y/40 + 6, depth])
            color = frame[int(y), int(x)] / 255.0
            colors.append(color)

    cv2.imshow("Live", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Create nice 3D output
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.array(points))
pcd.colors = o3d.utility.Vector3dVector(np.array(colors))

# Voxel for blocky look
voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
    pcd, voxel_size=0.08)

print("Saving output...")
vis = o3d.visualization.Visualizer()
vis.create_window(visible=False, width=1200, height=800)
vis.add_geometry(voxel_grid)
vis.get_render_option().background_color = [0.05, 0.05, 0.1]
vis.get_render_option().point_size = 6
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("BETTER_3D_OUTPUT.png")
vis.destroy_window()

print("✅ Saved: BETTER_3D_OUTPUT.png")
o3d.visualization.draw_geometries([voxel_grid])
