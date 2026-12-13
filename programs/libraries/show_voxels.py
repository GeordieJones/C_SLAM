import csv
import cv2
import numpy as np


def project_3d_to_2d(
    x, y, z, fx=500.0, fy=500.0, cx=320.0, cy=320.0, img_w=640, img_h=640
):
    if z == 0:
        z = 1e-5 
    u = int((x * fx / abs(z)) + cx)
    v = int((y * fy / abs(z)) + cy)
    return u, v


def draw_voxel_boxes_on_ppm(
    ppm_path, csv_path, output_path="visualized_voxels.png"
):
    img = cv2.imread(ppm_path)
    if img is None:
        print(f"Error: Could not load image from {ppm_path}")
        return

    img_h, img_w, _ = img.shape

    fx, fy = 500.0, 500.0
    cx, cy = img_w / 2.0, img_h / 2.0

    try:
        with open(csv_path, mode="r") as file:
            reader = csv.DictReader(file)
            box_count = 0

            for row in reader:
                box_count += 1
                obj_id = row["id"]
                label = row["label"]

                x_min = float(row["x_min"])
                y_min = float(row["y_min"])
                z_min = float(row["z_min"])
                x_max = float(row["x_max"])
                y_max = float(row["y_max"])
                z_max = float(row["z_max"])

                corners_3d = [
                    (x_min, y_min, z_min),
                    (x_max, y_min, z_min),
                    (x_max, y_max, z_min),
                    (x_min, y_max, z_min),
                    (x_min, y_min, z_max),
                    (x_max, y_min, z_max),
                    (x_max, y_max, z_max),
                    (x_min, y_max, z_max),
                ]

                corners_2d = []
                for pt in corners_3d:
                    u, v = project_3d_to_2d(
                        pt[0], pt[1], pt[2], fx, fy, cx, cy, img_w, img_h
                    )
                    corners_2d.append((u, v))

                u_coords = [c[0] for c in corners_2d]
                v_coords = [c[1] for c in corners_2d]

                min_u, max_u = max(0, min(u_coords)), min(img_w, max(u_coords))
                min_v, max_v = max(0, min(v_coords)), min(img_h, max(v_coords))

                cv2.rectangle(
                    img, (min_u, min_v), (max_u, max_v), (255, 0, 0), 2
                )

                text = f"ID:{obj_id} ({label})"
                cv2.putText(
                    img,
                    text,
                    (min_u, max(0, min_v - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2,
                )

                print(
                    f"Plotted Box ID {obj_id} at 2D region: [u:{min_u}-{max_u}, v:{min_v}-{max_v}]"
                )


    except FileNotFoundError:
        print(f"Error: Could not find CSV file at {csv_path}")
        return

    cv2.imwrite(output_path, img)
    print(f"Visualization saved successfully to: {output_path}")


if __name__ == "__main__":
    draw_voxel_boxes_on_ppm(
        ppm_path="output_heatmap.ppm",
        csv_path="consol_out/single_image_4_tracking.csv",
        output_path="visualized_voxels.png",
    )
