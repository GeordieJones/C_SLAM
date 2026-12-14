#ifndef PIPELINES_H
#define PIPELINES_H

#include "../../neural_network/libraries/trainer.h"
#include "../../neural_network/libraries/layer.h"

#include "../../computer_vision/libraries/slam_math.h"

//essentially trainer.c / .h handels the training we just need to set up the network and layers for it to run on

typedef struct{
    
    //paths to files needed
    const char* dataset_path;
    const char* model_save_path;
    const char* checkpoint_save_path;
    const char* metrics_csv_path;
    const char* metrics_json_path;

    //struct in trainer.h with all params including train_test_ratio and checkpoint frequency
    Hyperparameters params;

    //parameters for making network
    int input_dim;
    int hidden_layer_count;
    LayerType* hidden_types;
    int* hidden_dims; //array of dimesions for each layer
    ActivationType hidden_act; //Activation type is in layer.c
    int output_dim;
    ActivationType output_act;
    LayerType output_type;


    //varibles for convolution and pooling 
    //padding, pool size, and stride are in Hyperparameters
    int kernel_size;
    int output_channels;

    // If set and the file exists, training resumes from this saved model instead of
    // building the architecture above (used to train across dataset shards).
    const char* init_model_path;

    int verbose;

}Training_config;


typedef struct{

    const char* model_path;
    const char* point_cloud_path;
    const char* generated_dataset_path;

    int operational_mode; //1 = only run, 2 = just save data, 3 = online training
    int max_octree_nodes;
    int initial_objects;
    CameraIntrinsics intrinsics;

    Hyperparameters params;

    float dt;
    float min_iou_thresh;
    int frame_count_initialization;
    float dist_thresh;
    float sg_tracking_threshold;

    int running;   
    long int max_frames;

    int verbose;

}Slam_pipeline;


int make_and_run_training(const Training_config* config);

// RGB bytes -> [1,C,H,W] tensor in [0,1], box-filtered to the target size.
// channels = 3 keeps RGB (current model), channels = 1 gives grayscale (older models).
Tensor* Pipeline_rgb_to_input_tensor(const unsigned char* raw_rgb, int src_width, int src_height, int target_width, int target_height, int channels);

// Number of input channels the loaded model's first layer expects (1 or 3).
int Pipeline_model_input_channels(const Network* model);

// Writes the network's inverse-depth output as a metric depth heatmap (PPM).
int Pipeline_export_depth_heatmap(const char* filepath, const Tensor* inv_depth, float min_m, float max_m);

int run_slam_pipeline(const Slam_pipeline* config);



#endif
