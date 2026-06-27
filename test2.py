# import cv2
# import numpy as np
# import open3d as o3d
# from collections import deque
# import time

# cap = cv2.VideoCapture(0)  # Change to 1 if needed

# print("Press 'q' to generate better 3D map")

# points = deque(maxlen=80000)
# colors = deque(maxlen=80000)

# frame_count = 0

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame_count += 1
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     # Better feature detection
#     corners = cv2.goodFeaturesToTrack(
#         gray,
#         maxCorners=1000,
#         qualityLevel=0.015,
#         minDistance=8,
#         blockSize=7
#     )

#     if corners is not None:
#         for c in corners:
#             x, y = c[0]

#             # Improved fake depth (more natural look)
#             depth = 10.0 - (y / 35.0) + np.random.normal(0, 0.3)

#             # Add some variation for realism
#             points.append([
#                 (x - 320) / 55.0,
#                 (240 - y) / 55.0,
#                 depth
#             ])

#             # Get color
#             color = frame[int(y), int(x)][::-1] / 255.0
#             colors.append(color)

#     cv2.putText(frame, f"Points: {len(points)}", (10, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
#     cv2.imshow("Live Camera", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

# print(f"Generating final map with {len(points)} points...")

# # ================== BETTER 3D PROCESSING ==================
# pcd = o3d.geometry.PointCloud()
# pcd.points = o3d.utility.Vector3dVector(np.array(points))
# pcd.colors = o3d.utility.Vector3dVector(np.array(colors))

# # Clean the point cloud
# pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)

# # Downsample
# pcd = pcd.voxel_down_sample(voxel_size=0.05)

# # Create voxel grid for blocky green look like your original image
# voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
#     pcd, voxel_size=0.08)

# # Save high quality image
# vis = o3d.visualization.Visualizer()
# vis.create_window(visible=False, width=1400, height=900)
# vis.add_geometry(voxel_grid)
# vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=4.0))

# opt = vis.get_render_option()
# opt.background_color = np.array([0.02, 0.02, 0.08])
# opt.point_size = 5.0

# vis.poll_events()
# vis.update_renderer()
# vis.capture_screen_image("HIGH_QUALITY_3D_OUTPUT.png")
# vis.destroy_window()

# print("✅ Saved as HIGH_QUALITY_3D_OUTPUT.png")
# print("Opening interactive viewer...")

# o3d.visualization.draw_geometries([voxel_grid],
#                                   window_name="Final 3D Map",
#                                   width=1200,
#                                   height=800)


import cv2
import numpy as np
import open3d as o3d

cap = cv2.VideoCapture(0)

points = []
colors = []

print("Press 'q' to generate improved map")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=800, qualityLevel=0.012, minDistance=8)

    if corners is not None:
        for c in corners:
            x, y = c[0]
            # More realistic depth
            depth = 12.0 - (y / 25) + np.sin(x/50)*2
            points.append([(x - 320)/50, (240 - y)/50, depth])
            colors.append(frame[int(y), int(x)][::-1] / 255.0)

    cv2.putText(frame, f"Points: {len(points)}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Better processing
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.array(points))
pcd.colors = o3d.utility.Vector3dVector(np.array(colors))

pcd = pcd.voxel_down_sample(voxel_size=0.04)
voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
    pcd, voxel_size=0.07)

vis = o3d.visualization.Visualizer()
vis.create_window(visible=False)
vis.add_geometry(voxel_grid)
vis.get_render_option().background_color = [0.02, 0.02, 0.08]
vis.get_render_option().point_size = 4
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("IMPROVED_OUTPUT.png")
vis.destroy_window()

print("Saved as IMPROVED_OUTPUT.png")
o3d.visualization.draw_geometries([voxel_grid])
