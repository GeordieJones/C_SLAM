import cv2
import glob
import os
import numpy as np

def display_images(frame_path):    

    prefix = frame_path.replace("_1_original.ppm", "")
    gray_path = prefix + "_2_preprocessed.pgm"
    depth_txt_path = prefix + "_3_depth_map.txt"
    
    # 1. Show Original RGB
    rgb_img = cv2.imread(frame_path)
    cv2.imshow("1. Camera View (RGB)", rgb_img)
    
    # 2. Show Grayscale Preprocessed
    if os.path.exists(gray_path):
        gray_img = cv2.imread(gray_path, cv2.IMREAD_GRAYSCALE)
        cv2.imshow("2. Preprocessed Grayscale", gray_img)
        
    # 3. Read raw float text file and convert to an image map
    if os.path.exists(depth_txt_path):
        try:
            with open(depth_txt_path, 'r') as f:
                # First line contains: height width
                header = f.readline().split()
                h, w = int(header[0]), int(header[1])
                
                # Read the rest as float values
                depth_data = np.fromstring(f.read(), sep=' ')
                
                # Reshape to matrix dimensions
                depth_matrix = depth_data.reshape((h, w))
                
                # Normalize floats to 0-255 scale for visualization
                depth_min, depth_max = depth_matrix.min(), depth_matrix.max()
                print(f"Depth Matrix - Min: {depth_matrix.min()}, Max: {depth_matrix.max()}, Mean: {depth_matrix.mean()}")
                if depth_max > depth_min:
                    depth_norm = ((depth_matrix - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
                else:
                    depth_norm = np.zeros((h, w), dtype=np.uint8)
                
                # Apply a colormap so closer objects look bright/different colors
                depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
                cv2.imshow("3. Live Depth Estimation Map", depth_colored)
        except Exception as e:
            print(f"Could not parse depth map text file: {e}")





def play_diagnostics(directory="consol_out"):
    # Find original frames
    frames = sorted(glob.glob(os.path.join(directory, "frame_*_1_original.ppm")))
    
    if not frames:
        print("No diagnostic frames found in this directory!")
        return

    for i in range(len(frames)):
        print(f"{frames[i]}")

    print(f"Found {len(frames)} frames. Press 'q' to exit playback.")
    print("[n] to move to the next frame [b] to move back")

    idx = 0;

    while True:
        print(f"\n showing frame {idx+1}/{len(frames)}: {frames[idx]}")
        display_images(frames[idx])

        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('n'):
            if idx < len(frames) -1:
                idx += 1
            else:
                print("at last frame")
        elif key == ord('b'):
            if idx > 0:
                idx -= 1;
            else:
                print('already at first frame')


    print("Playback finished.")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    play_diagnostics()
