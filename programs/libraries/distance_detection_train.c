#include "pipelines.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Trains the monocular depth network (RGB 120x160 -> inverse depth 120x160).
//
// Usage:
//   ./train_distance [--data FILE] [--epochs N] [--lr LR] [--init MODEL] [--out MODEL]
//
//   --data    dataset .bin (built by Python_files/Dataset_managment/build_shards.py)
//   --init    resume from this saved model (used to continue across dataset shards)
//   --out     where the best model is saved (default models/nyu_distance_model.nn)
//
// train_sharded.sh drives this over several dataset shards.

static void usage(const char* prog) {
    printf("Usage: %s [--data FILE] [--epochs N] [--lr LR] [--init MODEL] [--out MODEL]\n", prog);
}

int main(int argc, char* argv[]) {

    int verbose_in = 0;

    const char* dataset_path = "../../Python_files/filtered_data/shard_000.bin";
    const char* init_model = NULL;
    const char* out_model = "models/nyu_distance_model.nn";
    int max_epochs = 3;
    float learning_rate = 0.001f;

    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--data") && a + 1 < argc) dataset_path = argv[++a];
        else if (!strcmp(argv[a], "--epochs") && a + 1 < argc) max_epochs = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--lr") && a + 1 < argc) learning_rate = (float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--init") && a + 1 < argc) init_model = argv[++a];
        else if (!strcmp(argv[a], "--out") && a + 1 < argc) out_model = argv[++a];
        else { usage(argv[0]); return 1; }
    }

    printf("------------running distance_detection_train.c ----------------\n");
    printf("data: %s | epochs: %d | lr: %g | init: %s | out: %s\n",
           dataset_path, max_epochs, (double)learning_rate, init_model ? init_model : "(new model)", out_model);

    // U-Net style encoder-decoder (RGB in, inverse depth out).
    //
    // The encoder pools down to 15x20 so the bottleneck sees the whole room
    // layout. The decoder upsamples back to 120x160, and at each resolution
    // a LAYER_ADD skip connection adds the matching encoder features back in, so
    // object outlines (which are lost in the 15x20 bottleneck) reach the output.
    // Without the skips the output can only be a blurry upscaled 15x20 guess.
    //
    // For LAYER_ADD entries, hidden_dimensions[i] is the index of the layer whose
    // output is added; it must have the same channels and size as the input.
    LayerType hidden_topology[] = {
        LAYER_CONVOLUTION, //  0: 120x160, 3  -> 16   (skip source for 15)
        LAYER_POOLING,     //  1: -> 60x80
        LAYER_CONVOLUTION, //  2: 60x80,  16 -> 32    (skip source for 12)
        LAYER_POOLING,     //  3: -> 30x40
        LAYER_CONVOLUTION, //  4: 30x40,  32 -> 64    (skip source for 9)
        LAYER_POOLING,     //  5: -> 15x20
        LAYER_CONVOLUTION, //  6: 15x20,  64 -> 64    bottleneck
        LAYER_CONVOLUTION, //  7: 15x20,  64 -> 64
        LAYER_UPSAMPLE,    //  8: -> 30x40
        LAYER_ADD,         //  9: + layer 4
        LAYER_CONVOLUTION, // 10: 30x40,  64 -> 32
        LAYER_UPSAMPLE,    // 11: -> 60x80
        LAYER_ADD,         // 12: + layer 2
        LAYER_CONVOLUTION, // 13: 60x80,  32 -> 16
        LAYER_UPSAMPLE,    // 14: -> 120x160
        LAYER_ADD,         // 15: + layer 0
        LAYER_CONVOLUTION  // 16: 120x160, 16 -> 16
    };                     // output conv: 16 -> 1 (inverse depth)
    int hidden_dimensions[] = {16, 0, 32, 0, 64, 0, 64, 64, 0, 4, 32, 0, 2, 16, 0, 0, 16};
    int hidden_layers = (int)(sizeof(hidden_topology) / sizeof(hidden_topology[0]));

    Training_config config = {
        .dataset_path = dataset_path,
        .model_save_path = out_model,
        .checkpoint_save_path = "models/nyu_chk.nn",
        .metrics_csv_path = "models/nyu_performance_profile.csv",
        .metrics_json_path = "models/nyu_performance_profile.json",

        .params = {
            .learning_rate = learning_rate,
            .batch_size = 16,
            .max_epochs = max_epochs,
            .early_stop = 10,
            .early_stop_delta = 0.0001f,
            .losstype = LOSS_MIDAS,       // scale/shift-invariant + gradient matching + metric anchor
            .classification_axis = 1,
            .training_ratio = 0.90f,

            .input_height = 120,
            .input_width = 160,
            .stride = 1,
            .padding = 1,
            .pool_size = 2,

            .optimizer = OPTIMIZER_ADAM,
            .max_samples = 0,
            .augment_flip = 1
        },

        .input_dim = 3,                   // RGB
        .hidden_layer_count = hidden_layers,
        .hidden_types = hidden_topology,
        .hidden_dims = hidden_dimensions,
        .hidden_act = ACTIVATION_RELU,

        .output_dim = 1,                  // one inverse-depth value per pixel
        .output_type = LAYER_CONVOLUTION,
        .output_act = ACTIVATION_NONE,

        .kernel_size = 3,
        .output_channels = 1,

        .init_model_path = init_model,

        .verbose = verbose_in
    };

    if (!make_and_run_training(&config)) {
        fprintf(stderr, "[ERROR] Training failed.\n");
        return 1;
    }

    printf("process ran without runtime bugs\n");
    return 0;
}
