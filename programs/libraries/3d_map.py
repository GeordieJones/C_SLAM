'''import open3d as o3d
import os

# Path to your exported file
ply_path = "output/environment_map.ply"  # Change this to your actual file path if different

if not os.path.exists(ply_path):
    print(f"Error: {ply_path} not found. Make sure the file is in this directory.")
else:
    print(f"Loading {ply_path}...")
    # Load the point cloud
    pcd = o3d.io.read_point_cloud(ply_path)
    
    print(f"Successfully loaded point cloud with {len(pcd.points)} points.")
    
    # Create a coordinate frame visualization at origin (0,0,0) for scale reference
    # Red = X, Green = Y, Blue = Z
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    
    # Draw the geometries
    print("Opening 3D viewer window...")
    o3d.visualization.draw_geometries([pcd, coord_frame], 
                                      window_name="SLAM Volumetric Map Viewer",
                                      width=1024, height=768)


'''

import open3d as o3d
import os

ply_path = "output/environment_map.ply"

if not os.path.exists(ply_path):
    print(f"Error: {ply_path} not found.")
else:
    print(f"Loading {ply_path}...")
    pcd = o3d.io.read_point_cloud(ply_path)
    print(f"Successfully loaded point cloud with {len(pcd.points)} points.")

    # Give the points a default uniform color (e.g., Gray/Black) if your PLY doesn't have RGB channels
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.2, 0.2, 0.2])

    # Create a coordinate frame at origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    # Setup Visualizer to customize point size
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="SLAM Volumetric Map Viewer", width=1024, height=768)

    # Add geometries
    vis.add_geometry(pcd)
    vis.add_geometry(coord_frame)

    # --- THE FIXES ---
    # 1. Boost point size so they look like thick voxels/cubes instead of tiny pixels
    render_option = vis.get_render_option()
    render_option.point_size = 8.0  # Adjust this up or down as needed
    render_option.background_color = [0.0, 0.0, 0.0] # Changing background to black helps points pop!

    # 2. Force the camera to look directly at your point cloud's center, not just (0,0,0)
    vis.reset_view_point(True)


    print("Opening 3D viewer window...")
    vis.run()
    vis.destroy_window()
