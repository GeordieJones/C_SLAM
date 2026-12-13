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
        printf("Usage: %s <path_to_image>\n", argv[0]);
        return 1;
    }
    const char* image_path = argv[1];
    Hyperparameters params = {
        .learning_rate = 0.001f,
        .batch_size = 32,
        .max_epochs = 1,
        .early_stop = 5,
        .early_stop_delta = 0.005f,
        .losstype = LOSS_MSE, 
        .classification_axis = 1,
        .training_ratio = 0.80f,
        .save_location = "models/nyu_distance_model.nn",
        .input_height = 640, 
        .input_width = 640,
        .stride = 1,
        .padding = 1,
        .pool_size = 2
    };

    printf("[PIPELINE] Allocating Network workspace and calling Trainer_load_model...\n");
    Network* model = Network_make();
    Trainer_load_model(model, &params, NULL);
    if (!model) {
        fprintf(stderr, "ERROR: Neural network model failed to load.\n");
        return EXIT_FAILURE;
    }

    printf("[PIPELINE] Loading image: %s\n", image_path);
    int img_w, img_h, channels;
    unsigned char* raw_rgb = stbi_load(image_path, &img_w, &img_h, &channels, 3);
    if (!raw_rgb) {
        fprintf(stderr, "ERROR: Failed to load raw image data from %s.\n", image_path);
        Network_free(model);
        return EXIT_FAILURE;
    }

    int target_height = 640;
    int target_width = 640;

    int img_tensor_shape[4] = {1, 1, target_height, target_width};

    Tensor* input_frame = Tensor_make(4, img_tensor_shape);
    img_rgb_to_greyscale(raw_rgb, input_frame, img_w, img_h);

    stbi_image_free(raw_rgb);

    if (!input_frame) {
        fprintf(stderr, "ERROR: Tensor conversion failed.\n");
        Network_free(model);
        return EXIT_FAILURE;
    }

    int verbose = 0;
    Tensor* output_map = Network_forward(model, input_frame, verbose);

    if (!output_map || output_map->ndim < 2) {
        fprintf(stderr, "ERROR: Network returned an invalid output tensor.\n");
    }

    printf("[PIPELINE] Generating pixel heatmap...\n");
    export_tensor_to_heatmap_ppm("output_heatmap.ppm", output_map, 0.0f, 5.0f);

    Octree_system_init(50000);
    Point3D scene_min = {-5.0f,-5.0f, 0.5f};
    Point3D scene_max = {5.0f, 5.0f, 10.0f};
    OctreeNode* root_node = Octree_make_node(scene_min, scene_max, verbose);

    CameraIntrinsics intrinsics = {
        .width = target_width,
        .height = target_height,
        .fx = 500.0f,
        .fy = 500.0f,
        .cx = (float)target_width / 2.0f,
        .cy = (float)target_height / 2.0f
    };


    int valid_points = 0;
    Point3D* local_points = project_depth_to_3d(output_map, &intrinsics, &valid_points, verbose);

    if(local_points && valid_points >0){
        Transform3D current_pose = make_transform_identity();
        Point3D camera_origin = {0.0f, 0.0f, 0.0f};

        for(int i = 0; i < valid_points; i++){

            Point3D world_pt = transform_identity_3D(&current_pose, &local_points[i]);
            Octree_insert_ray(root_node, &camera_origin, &world_pt, 1, verbose);
        }

        uint32_t cluster_count = 0;
        printf("going into scene graph");
        TrackedObject* detected_shapes = SceneGraph_extract_clusters_from_octree(root_node, &cluster_count, 0.15f, current_pose);
        printf("\n\n\n\nExtracted %u voxel groupings from image\n\n", cluster_count);

        Diagnostic_dump_tracking("consol_out/single_image", detected_shapes, cluster_count);

        printf("going into free stage (check for seg fualts)");
        if(detected_shapes) free(detected_shapes);
        free(local_points);

    }

    Octree_free(root_node);
    Tensor_free(input_frame);
    Tensor_free(output_map);
    Network_free(model);

    return EXIT_SUCCESS;
    


}



