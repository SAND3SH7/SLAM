import open3d as o3d
import numpy as np
import time

pcd = o3d.geometry.PointCloud()

vis = o3d.visualization.Visualizer()
vis.create_window("Test")

pcd.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))
vis.add_geometry(pcd)

for i in range(200):
    pcd.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))

    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
    time.sleep(0.05)

vis.destroy_window()