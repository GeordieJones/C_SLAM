#include "pipelines.h"
#include <stdio.h>


int main(void) {

    int verbose_in = 0;

    printf("------------running distance_detection_train.c ----------------\n");

    int hidden_layers = 6;
    LayerType hidden_topology[] = {
        LAYER_CONVOLUTION, // 120x160 -> 16 channels
        LAYER_POOLING,     // 120x160 -> 60x80
        LAYER_CONVOLUTION, // 60x80   -> 32 channels
        LAYER_POOLING,     // 60x80   -> 30x40
        LAYER_UPSAMPLE,    // 30x40   -> 60x80 (Brings spatial detail back up)
        LAYER_UPSAMPLE     // 60x80   -> 120x160
    };

    int hidden_dimensions[] = {16, 16, 32, 32, 32, 32};

    int input_h = 120;
    int input_w = 160;
    int total_output_dim = input_h * input_w;


    Training_config nyu_config = {
        .dataset_path = "../../Python_files/filtered_data/nyu_training_set.bin",
        .model_save_path = "models/nyu_distance_model.nn",
        .checkpoint_save_path = "models/nyu_chk.nn",
        .metrics_csv_path = "models/nyu_performance_profile.csv",
        .metrics_json_path = "models/nyu_performance_profile.json",

        .params = {
            .learning_rate = 0.001f,
            .batch_size = 32,
            .max_epochs = 4,
            .early_stop = 5,
            .early_stop_delta = 0.005f,
            .losstype = LOSS_MASKED_MSE, // MSE that ignores pixels with no ground-truth depth (target == 0)
            .classification_axis = 1,
            .training_ratio = 0.80f,
            
            // Spatial dimensions matching your compiled NYU binary frames
            .input_height = 120, 
            .input_width = 160,
            .stride = 1,
            .padding = 1, // keeps 120x160 with 3x3 kernels
            .pool_size = 2
        },

        .input_dim = 1,              // 3 Channels (RGB input stream) [temp changed to 1 for NYU]
        .hidden_layer_count = hidden_layers,
        .hidden_types = hidden_topology,
        .hidden_dims = hidden_dimensions,
        .hidden_act = ACTIVATION_RELU,

        .output_dim = 1,//total_output_dim,//nyu_config.params.input_height * nyu_config.params.input_width, // 120 * 160 = 19200             // Regressing a single depth/distance value per spatial point
        .output_type = LAYER_CONVOLUTION,
        .output_act = ACTIVATION_NONE, // No bounding clamp for true regression distance calculations

        .kernel_size = 3, // 3x3 so each conv sees neighbouring pixels (1x1 only saw one pixel)
        .output_channels = 1, //conv =1 dense =16
        
        .verbose = verbose_in
    };

    if(verbose_in) printf("\n[EXECUTION] Launching Pipeline Iteration on NYU Depth Dataset...\n");
    if (!make_and_run_training(&nyu_config)) {
        fprintf(stderr, "[ERROR] Pipeline sequence failed on NYU Depth training block.\n");
    }

    printf("process ran without runtime bugs\n");
    
    return 0;
}












