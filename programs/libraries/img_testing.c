// Single-image depth test.
//
//   ./img_run test.jpeg            -> output_heatmap.ppm, output_input.pgm, consol_out/single_image_*.{txt,csv}
//
// The image is shrunk to the network's 120x160 input (the size it was trained on),
// run through the model, and the predicted inverse depth is written as a metric
// depth heatmap (red = near, blue = far, fixed 0.5 m .. 6 m scale) plus the
// projected point cloud clusters.
#include <stdio.h>
#include <stdlib.h>

#include "../../neural_network/libraries/dataset.h"
#include "../../neural_network/libraries/network.h"

#include "../../computer_vision/libraries/stb_image.h"
#include "../../computer_vision/libraries/image_decoders.h"
#include "../../computer_vision/libraries/raycasting.h"
#include "../../computer_vision/libraries/scene_graph.h"
#include "../../computer_vision/libraries/point_cloud.h"

#include "../../metrics/libraries/image_handler.h"

#include "pipelines.h"


int main(int argc, char* argv[]){

    if (argc < 2) {
        printf("Usage: %s <path_to_image> [heatmap_out.ppm]\n", argv[0]);
        return 1;
    }
    const char* image_path = argv[1];
    const char* heatmap_path = (argc > 2) ? argv[2] : "output_heatmap.ppm";

    // Must match the size the model was trained at (see distance_detection_train.c).
    const int target_height = 120;
    const int target_width = 160;

    Hyperparameters params = {
        .learning_rate = 0.001f,
        .batch_size = 1,
        .losstype = LOSS_MASKED_MSE,
        .save_location = "models/nyu_distance_model.nn",
        .input_height = target_height,
        .input_width = target_width,
        .stride = 1,
        .padding = 1,
        .pool_size = 2
    };

    Network* model = Network_make();
    Trainer_load_model(model, &params, NULL);
    if (!model || model->num_layers == 0) {
        fprintf(stderr, "ERROR: Neural network model failed to load from %s.\n", params.save_location);
        return EXIT_FAILURE;
    }

    int img_w, img_h, channels;
    unsigned char* raw_rgb = stbi_load(image_path, &img_w, &img_h, &channels, 3);
    if (!raw_rgb) {
        fprintf(stderr, "ERROR: Failed to load raw image data from %s.\n", image_path);
        Network_free(model);
        return EXIT_FAILURE;
    }
    printf("[IMG] Loaded %s (%dx%d), resizing to %dx%d\n", image_path, img_w, img_h, target_width, target_height);

    Tensor* input_frame = Pipeline_rgb_to_input_tensor(raw_rgb, img_w, img_h, target_width, target_height,
                                                       Pipeline_model_input_channels(model));
    stbi_image_free(raw_rgb);
    if (!input_frame) {
        fprintf(stderr, "ERROR: Tensor conversion failed.\n");
        Network_free(model);
        return EXIT_FAILURE;
    }

    Tensor* output_map = Network_forward(model, input_frame, 0);
    if (!output_map || output_map->ndim != 4) {
        fprintf(stderr, "ERROR: Network returned an invalid output tensor.\n");
        Tensor_free(input_frame);
        Network_free(model);
        return EXIT_FAILURE;
    }

    // Report the predicted range in metres.
    float min_m = 1e9f, max_m = 0.0f, sum_m = 0.0f;
    int n = output_map->shape[2] * output_map->shape[3];
    for (int i = 0; i < n; i++) {
        float inv = output_map->data[i];
        float d = (inv > 1e-3f) ? 1.0f / inv : 1000.0f;
        if (d < min_m) min_m = d;
        if (d > max_m) max_m = d;
        sum_m += d;
    }
    printf("[IMG] Predicted depth: min %.2f m | max %.2f m | mean %.2f m\n", min_m, max_m, sum_m / n);

    Pipeline_export_depth_heatmap(heatmap_path, output_map, 0.5f, 6.0f);
    printf("[IMG] Depth heatmap (red = near, blue = far, 0.5-6 m) -> %s\n", heatmap_path);
    Diagnostic_dump_depth("consol_out/single_image", input_frame, output_map);

    // 3D projection + clustering, as in the streaming pipeline.
    CameraIntrinsics intrinsics = {
        .width = target_width,
        .height = target_height,
        .fx = 129.7f,               // NYU Kinect fx (518.9 px at 640 wide) scaled to 160 wide
        .fy = 129.7f,
        .cx = (float)target_width / 2.0f,
        .cy = (float)target_height / 2.0f
    };

    Octree_system_init(500000);
    Point3D scene_min = {-5.0f, -5.0f, 0.0f};
    Point3D scene_max = { 5.0f,  5.0f, 10.0f};
    OctreeNode* root_node = Octree_make_node(scene_min, scene_max);

    int valid_points = 0;
    Point3D* local_points = project_depth_to_3d(output_map, &intrinsics, &valid_points);
    printf("[IMG] Projected %d valid 3D points\n", valid_points);

    if (local_points && valid_points > 0) {
        Transform3D current_pose = make_transform_identity();
        Point3D camera_origin = {0.0f, 0.0f, 0.0f};

        for (int i = 0; i < valid_points; i++) {
            Point3D world_pt = transform_identity_3D(&current_pose, &local_points[i]);
            Octree_insert_ray(root_node, &camera_origin, &world_pt, 1);
        }

        uint32_t cluster_count = 0;
        TrackedObject* detected_shapes = SceneGraph_extract_clusters_from_octree(root_node, &cluster_count, 0.15f, current_pose);
        printf("[IMG] Extracted %u voxel groupings from image\n", cluster_count);
        Diagnostic_dump_tracking("consol_out/single_image", detected_shapes, cluster_count);

        if (detected_shapes) free(detected_shapes);
        free(local_points);
    }

    Octree_free(root_node);
    Tensor_free(input_frame);
    Network_free(model);   // output_map is owned by the network

    return EXIT_SUCCESS;
}
