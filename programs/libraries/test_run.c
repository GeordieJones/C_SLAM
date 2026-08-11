#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// Include stb_image for loading the single raw image
#include "../../computer_vision/libraries/stb_image.h"

// Include your network headers as defined in your pipeline
#include "../../neural_network/libraries/dataset.h"
#include "../../neural_network/libraries/network.h"
#include "../../computer_vision/libraries/image_decoders.h"
#include "pipelines.h"

// -------------------------------------------------------------------------
// 1. Preprocessing: Extracted from your pipelines.c
// -------------------------------------------------------------------------
static Tensor* convert_raw_rgb_to_grayscale_tensor(unsigned char* raw_rgb, int src_width, int src_height) {
    // Force the tensor to be exactly the 120x160 size your NN expects[cite: 5]
    int target_height = 120;
    int target_width = 160;
    int shape[4] = {1, 1, target_height, target_width};

    Tensor* t = Tensor_make(4, shape);
    if (!t) return NULL;

    // Loop through the tiny 120x160 target space[cite: 5]
    for (int y = 0; y < target_height; y++) {
        for (int x = 0; x < target_width; x++) {

            // Map target pixels backward to find closest source pixel coordinates[cite: 5]
            int src_x = (x * src_width) / target_width;
            int src_y = (y * src_height) / target_height;

            // Index into the native resolution input data stream[cite: 5]
            int raw_idx = (src_y * src_width + src_x) * 3;

            // Destination offset into flat tensor data array (now safely inside 0 to 19199)[cite: 5]
            int out_idx = y * target_width + x;

            float r = (float)raw_rgb[raw_idx + 0];
            float g = (float)raw_rgb[raw_idx + 1];
            float b = (float)raw_rgb[raw_idx + 2];

            // Apply formula normalized to [0.0, 1.0][cite: 5]
            t->data[out_idx] = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
        }
    }
    return t;
}

// -------------------------------------------------------------------------
// 2. Heatmap Generation: Map tensor float values to an RGB gradient
// -------------------------------------------------------------------------
void export_tensor_to_heatmap_ppm(const char* filepath, Tensor* output_tensor) {
    if (!output_tensor || output_tensor->total_elements == 0) return;

    int width = output_tensor->shape[3];  // Assuming [Batch, Channel, Height, Width]
    int height = output_tensor->shape[2];
    int total_pixels = width * height;

    // A. Find Min/Max to normalize the heatmap range dynamically
    float min_val = output_tensor->data[0];
    float max_val = output_tensor->data[0];
    for (int i = 1; i < total_pixels; i++) {
        if (output_tensor->data[i] < min_val) min_val = output_tensor->data[i];
        if (output_tensor->data[i] > max_val) max_val = output_tensor->data[i];
    }
    
    float range = max_val - min_val;
    if (range == 0.0f) range = 1.0f; // Prevent division by zero

    // B. Write to a simple PPM image format (requires no external libraries)
    FILE* fp = fopen(filepath, "wb");
    if (!fp) {
        printf("ERROR: Cannot open %s for writing heatmap.\n", filepath);
        return;
    }

    // Write PPM Header (P6 format, Width, Height, Max Color Value)
    fprintf(fp, "P6\n%d %d\n255\n", width, height);

    // C. Map values to Blue-Green-Red gradient
    for (int i = 0; i < total_pixels; i++) {
        // Normalize current pixel between 0.0 and 1.0
        float normalized = (output_tensor->data[i] - min_val) / range;
        
        unsigned char r = 0, g = 0, b = 0;

        // Simple colormap (Blue -> Green -> Red)
        if (normalized < 0.5f) {
            // Lower half: Blue to Green
            float blend = normalized * 2.0f; // 0.0 to 1.0
            r = 0;
            g = (unsigned char)(blend * 255);
            b = (unsigned char)((1.0f - blend) * 255);
        } else {
            // Upper half: Green to Red
            float blend = (normalized - 0.5f) * 2.0f; // 0.0 to 1.0
            r = (unsigned char)(blend * 255);
            g = (unsigned char)((1.0f - blend) * 255);
            b = 0;
        }

        fputc(r, fp);
        fputc(g, fp);
        fputc(b, fp);
    }

    fclose(fp);
    printf("[HEATMAP] Saved successfully to: %s\n", filepath);
}

// -------------------------------------------------------------------------
// 3. Main Execution
// -------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    if (argc < 2) {
        printf("Usage: %s <path_to_image>\n", argv[0]);
        return 1;
    }
    const char* image_path = argv[1];

    printf("========================================================\n");
    printf("        SINGLE IMAGE HEATMAP INFERENCE PIPELINE         \n");
    printf("========================================================\n");

    // 1. Setup Hyperparameters matching your specific config[cite: 6]
    Hyperparameters params = {
        .learning_rate = 0.001f,
        .batch_size = 32,
        .max_epochs = 1,
        .early_stop = 5,
        .early_stop_delta = 0.005f,
        .losstype = LOSS_MSE, // Distance/regression mapping uses Mean Squared Error[cite: 6]
        .classification_axis = 1,
        .training_ratio = 0.80f,
        .save_location = "models/nyu_distance_model.nn",
        .input_height = 120, // Spatial dimensions matching your compiled NYU binary frames[cite: 6]
        .input_width = 160,
        .stride = 1,
        .padding = 1,
        .pool_size = 2
    };

    // 2. Initialize and Load Network
    printf("[PIPELINE] Allocating Network workspace and calling Trainer_load_model...\n");
    Network* model = Network_make();
    Trainer_load_model(model, &params, NULL);
    if (!model) {
        fprintf(stderr, "ERROR: Neural network model failed to load.\n");
        return EXIT_FAILURE;
    }

    // 3. Load Raw Image via stb_image
    printf("[PIPELINE] Loading image: %s\n", image_path);
    int img_w, img_h, channels;
    unsigned char* raw_rgb = stbi_load(image_path, &img_w, &img_h, &channels, 3); // Force 3 channels
    if (!raw_rgb) {
        fprintf(stderr, "ERROR: Failed to load raw image data from %s.\n", image_path);
        Network_free(model);
        return EXIT_FAILURE;
    }

    // 4. Convert to Grayscale Tensor (forces 120x160)
    printf("[PIPELINE] Converting raw RGB to 120x160 Grayscale tensor...\n");
    Tensor* input_frame = convert_raw_rgb_to_grayscale_tensor(raw_rgb, img_w, img_h);
    stbi_image_free(raw_rgb); // Free raw bytes

    if (!input_frame) {
        fprintf(stderr, "ERROR: Tensor conversion failed.\n");
        Network_free(model);
        return EXIT_FAILURE;
    }

    // 5. Run Model Forward Inference
    int verbose = 1;
    printf("[PIPELINE] Running Network forward inference pass...\n");
    Tensor* output_map = Network_forward(model, input_frame, verbose);

    if (!output_map || output_map->ndim < 2) {
        fprintf(stderr, "ERROR: Network returned an invalid output tensor.\n");
    } else {
        // 6. Generate and Save Heatmap
        printf("[PIPELINE] Generating pixel heatmap...\n");
        export_tensor_to_heatmap_ppm("output_heatmap.ppm", output_map);
    }

    // 7. Clean up
    printf("[PIPELINE] Releasing processing workspace variables...\n");
    Tensor_free(input_frame);
    Network_free(model);

    printf("========================================================\n");
    printf("                  EXECUTION COMPLETE                    \n");
    printf("========================================================\n");

    return EXIT_SUCCESS;
}
