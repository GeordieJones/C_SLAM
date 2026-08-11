#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "dataset.h"
#include "tensor.h"
#include "trainer.h"
#include "layer.h"


void Trainer_train(Network* net, const char* dataset_path, Hyperparameters* params, Progress* progress, int last_dataset_point, int verbose) {
    
    (void)last_dataset_point;

    if(verbose){
        printf("\n==================================================\n");
        printf("\t[TRAINER] Entering Trainer_train\n");
        printf("\t[TRAINER] Dataset path: %s\n", dataset_path);
        printf("\t[TRAINER] Batch size configured: %d\n", params->batch_size);
        printf("\t[TRAINER] Network Layers Count: %d\n", net ? net->num_layers : -1);
        printf("==================================================\n");
    }

    int save_count = 0;

    FILE* header_file = fopen(dataset_path, "rb");
    if (!header_file) {
        printf("ERROR: Could not open dataset file for header parsing: %s\n", dataset_path);
        return;
    }
    uint32_t magic, num_samples, channels, height, width;
    if (fread(&magic, sizeof(uint32_t), 1, header_file)) {}
    if (fread(&num_samples, sizeof(uint32_t), 1, header_file)) {}
    if (fread(&channels, sizeof(uint32_t), 1, header_file)) {}
    if (fread(&height, sizeof(uint32_t), 1, header_file)) {}
    if (fread(&width, sizeof(uint32_t), 1, header_file)) {}
    fclose(header_file);

    num_samples = flip_endian(num_samples);
    channels = flip_endian(channels);
    height = flip_endian(height);
    width = flip_endian(width);

    if(verbose) printf("\t[trainer] num_samples: %d | channels: %d | height: %d | width: %d \n", num_samples, channels, height, width);

    
    if (num_samples > 400) {
        if(verbose) printf("\n\t[TRAINER] Capping total samples from %u down to 400 for testing.\n", num_samples);
        num_samples = 400;
    }


    if(verbose) printf("\t[TRAINER] File Headers -> Samples: %u, Channels: %u, HxW: %ux%u\n",
           num_samples, channels, height, width);


    int train_samples = (int)(num_samples * params->training_ratio);
    int val_samples = num_samples - train_samples;

    train_samples = (train_samples / params->batch_size) * params->batch_size;
    val_samples = (val_samples / params->batch_size) * params->batch_size;



    // Determine the sample index offsets for training and validation segments
    int train_start_sample = 0;
    int val_start_sample = train_samples;

    if(verbose) printf("\t[TRAINER] Total Samples: %u | Train Samples: %d (Starts at %d) | Val Samples: %d (Starts at %d)\n",
           num_samples, train_samples, train_start_sample, val_samples, val_start_sample);





    //int total_features = channels * height * width;

    if (!net || net->num_layers == 0) {
        printf("\t[TRAINER ERROR] Network is NULL or empty!\n");
        return;
    }

    NetworkLayer* final_net_layer = &(net->layers[net->num_layers - 1]);
    Layer* final_layer = (Layer*)final_net_layer->layer_data;
    if (!final_layer) {
        printf("[TRAINER ERROR] Final layer data payload is missing!\n");
        return;
    }
    int output_dim = final_layer->output_dim;
    if(verbose) printf("\t[TRAINER] Calculated Output Dim: %d\n", output_dim);

    if(verbose) printf("\t[TRAINER] Allocating tensor workspaces...\n");
    int* x_batch_shape = malloc(4 * sizeof(int));
    x_batch_shape[0] = params->batch_size;
    x_batch_shape[1] = channels;
    x_batch_shape[2] = height;
    x_batch_shape[3] = width;

    //-----------------------------------------------------------------------------------------------------------------------------
    int* y_batch_shape = malloc(4 * sizeof(int));
    y_batch_shape[0] = params->batch_size;
    y_batch_shape[1] = 1;
    y_batch_shape[2] = height;
    y_batch_shape[3] = width;

    if(verbose) printf("\t[TRAINER DEBUG] Creating x_work (4D) (%d, %d, %d, %d)\n", params->batch_size, channels, height, width);
    Tensor* x_work = Tensor_make(4, x_batch_shape);
    if(verbose) printf("\t[TRAINER DEBUG] Creating y_work (4D)(%d, 1, %d, %d)\n", params->batch_size, height, width);
    //------------------------------------------------------------------------------------------------------------------------------
    Tensor* y_work = Tensor_make(4, y_batch_shape);
    if(verbose) printf("\t[TRAINER] Wrapping into Dataset structure (x,y)\n");
    Dataset* batch = Dataset_make(x_work, y_work);

    //-----------------------------------------------------------------------------------------------------------------------------
    int grad_shape[4] = {params->batch_size, 1, height, width};
    if(verbose) printf("\t[TRAINER] Creating loss_grad_work.\n");


    //-------------------------------------------------------------------------------------------------------------------------------
    Tensor* loss_grad_work = Tensor_make(4, grad_shape);

    if(verbose) printf("\t[TRAINER] Creating dummy_input_grad (4D)...\n");
    Tensor* dummy_input_grad = Tensor_make(4, x_batch_shape);
    Tensor* predictions = NULL;
    float avg_loss;

    int total_batches = (train_samples + params->batch_size - 1) / params->batch_size;
    if(verbose) printf("\t[TRAINER] Total calculation runs planned: %d batches per epoch\n", total_batches);

    for(int i = progress->current_epoch; i < params->max_epochs; i++){
        progress->current_epoch = i;
        float epoch_loss_sum = 0.0f;
        int batch_count = 0;

        printf("\n\t--- Starting Epoch %d ---\n", i + 1);

        for(int b = 0; b < total_batches; b++){
            if(verbose) printf("\t\t[BATCH %d/%d] Reading binary raw batch memory data stream...\n", b, total_batches);
            int samples_read = Dataset_read_batch(dataset_path, b, params->batch_size, batch, verbose);
            if(verbose) printf("\t\t[BATCH %d/%d] Raw bytes translated. Samples returned: %d\n", b, total_batches, samples_read);

            if (samples_read <= 0) {
                printf("\t\t[BATCH %d] Empty execution space block. Skipping iteration step.\n", b);
                continue;
            }

            // Adjust dynamically tracked dimension layouts
            batch->x->shape[0] = samples_read;
            batch->y->shape[0] = samples_read;
            loss_grad_work->shape[0] = samples_read;
            dummy_input_grad->shape[0] = samples_read;

            if(verbose) printf("\t\t[trainer batch] batch at x,y,loss_grad_work, dummy input at [0] is %d\n", samples_read);

            //printf("[BATCH %d/%d] Executing graph Network_forward pass...\n", b);
            if(verbose) printf("\t\t[trainer] entering Network forward \n");
            predictions = Network_forward(net, batch->x, verbose);
            //printf("[BATCH %d/%d] Forward pass completed. Predictions pointer validation: %p\n", b, (void*)predictions);

            //printf("[BATCH %d/%d] Computing categorical/loss properties error margins...\n", b);
            if(verbose) printf("\t\t[trainer] entering Network compute loss \n");
            float current_loss = Network_compute_loss(net, predictions, batch->y, params->losstype, loss_grad_work);
            epoch_loss_sum += current_loss;
            printf("\n\t\t[BATCH %d] Segment evaluation complete. epoch_loss_sum: %.4f | current loss value: %.4f\n", b,(double)epoch_loss_sum, (double)current_loss);

            //printf("[BATCH %d/%d] Executing backward graph validation auto-diff matrix trace...\n", b);

            if(verbose) printf("\t\t[trainer] entering Network backward \n");
            Network_backward(net, loss_grad_work, dummy_input_grad, verbose);

            //printf("[BATCH %d/%d] Error derivatives propagated cleanly.\n", b);

            //printf("[BATCH %d/%d] Updating stochastic optimization structural weights...\n", b);
            if(verbose) printf("\t\t[trainer] entering Network update \n");
            Network_update(net, params->learning_rate, verbose);
            //printf("[BATCH %d/%d] Optimization cycle iteration completed successfully.\n", b);

            batch_count++;
        }

        if(verbose) printf("\t[TRAINER] Finalizing batch sequence steps. Calling validation tracking modules...\n");
        avg_loss = Trainer_evaluate(net, (char*)dataset_path, val_start_sample, val_samples, *params);
        printf("\n\n\t[TRAINER DEBUG] Validation tracking completed. Validation score returned: %.4f\n\n", avg_loss);

        // Early stopping metrics evaluation
        float min_range = progress->best_validation_loss - params->early_stop_delta;
        float max_range = progress->best_validation_loss + params->early_stop_delta;

        if(avg_loss >= min_range && avg_loss <= max_range){
            progress->unchanged_counter++;
        }
        if(avg_loss < progress->best_validation_loss){
            progress->best_validation_loss = avg_loss;
            progress->unchanged_counter = 0;
        }

        if(progress->unchanged_counter == params->early_stop){
            printf("early stop due to little change in validation\n");
            break;
        }

        // Periodic saves
        if(save_count == params->save_frequency){
            printf("\t[TRAINER] Reached file checkpoint flag limits. Serializing structure to storage disk...\n");
            printf("\t[trainer] saving model in trainer save model");
            Trainer_save_model(net, params, progress);
            save_count = 0;
        }else{
            save_count++;
        }

        float display_loss = 0.0f;
        if (batch_count > 0) {
            display_loss = epoch_loss_sum / batch_count;
        } else {
            printf("[WARNING] batch_count is 0! Check dataset file layout.\n");
        }

        printf("\tEpoch %d | Train Loss: %.4f | Val Loss: %.4f\n", i + 1, display_loss, avg_loss);
    }

    printf("finished training best validation was: %f", progress->best_validation_loss);
    printf("\t[trainer] saving model in trainer save model");
    Trainer_save_model(net, params, progress);

    if(verbose) printf("[TRAINER DEBUG] Freeing memory allocations...\n");
    Tensor_free(dummy_input_grad);
    Tensor_free(loss_grad_work);
    Dataset_free(batch);

    free(x_batch_shape);
    free(y_batch_shape);
    printf("[TRAINER DEBUG] Exiting Trainer_train cleanly.\n");
}


void Trainer_save_model(Network* net, Hyperparameters* params, Progress* progress){
    printf("\n==================================================\n");
    printf("[SERIALIZATION DEBUG] Entering Trainer_save_model\n");
    printf("[SERIALIZATION DEBUG] Target Save Path: %s\n", params->save_location);
    printf("==================================================\n");

    char temp_location[512];
    snprintf(temp_location, sizeof(temp_location), "%s.tmp", params->save_location);

    printf("[SERIALIZATION DEBUG] Opening temporary file: %s\n", temp_location);
    FILE* file = fopen(temp_location, "wb");

    if(!file){
        printf("[SERIALIZATION CRITICAL] Failed to open file path: %s\n", temp_location);
        return;
    }

    char id[] = {"NN"};
    printf("[SERIALIZATION DEBUG] Writing network identifier cookie: '%s'\n", id);
    fwrite(id, sizeof(char), strlen(id), file);

    printf("[SERIALIZATION DEBUG] Archiving progress state (Epoch: %d)\n", progress->current_epoch);
    fwrite(progress, sizeof(Progress), 1, file);

    printf("[SERIALIZATION DEBUG] Archiving total network layer count: %d\n", net->num_layers);
    fwrite(&(net->num_layers), sizeof(int), 1, file);

    for(int i = 0; i < net->num_layers; i++){
        NetworkLayer* net_layer = &(net->layers[i]);

        printf("\n  --> [LAYER %d/%d] Processing structural block...\n", i, net->num_layers - 1);
        printf("      [LAYER %d] Internal Type Token: %d\n", i, net_layer->type);

        // 1. Handle weightless, pooling, or bypass layers safely first
        if (net_layer->type == LAYER_UPSAMPLE || net_layer->type == LAYER_ADD || 
            net_layer->type == LAYER_POOLING) {
            
            printf("      [LAYER %d] Weightless/Bypass Layer Type (No Weights/Biases)\n", i);
            
            // Save metadata headers
            fwrite(&(net_layer->type), sizeof(LayerType), 1, file);
            ActivationType dummy_act = ACTIVATION_NONE;
            fwrite(&dummy_act, sizeof(ActivationType), 1, file);

            // Mark learnable parameters state as FALSE
            int has_weights = 0;
            fwrite(&has_weights, sizeof(int), 1, file);

            continue; // Safely skip to the next layer
        }

        Layer* layer = (Layer*)net_layer->layer_data;
        if (!layer) {
            printf("[SERIALIZATION ERROR] Layer %d layer_data is NULL!\n", i);
            continue;
        }

        printf("      [LAYER %d] Activation Token: %d\n", i, layer->activation);

        // Save metadata headers
        fwrite(&(net_layer->type), sizeof(LayerType), 1, file);
        fwrite(&(layer->activation), sizeof(ActivationType), 1, file);

        // Evaluate learnable parameters state
        int has_weights = (layer->weights != NULL) ? 1 : 0;
        printf("      [LAYER %d] Learnable parameters flag evaluation: %s\n", i, has_weights ? "TRUE (Has Weights/Biases)" : "FALSE (No Weights/Biases)");
        fwrite(&has_weights, sizeof(int), 1, file);

        if (has_weights) {
            int true_ndim = layer->weights->ndim;
            printf("\t[storage] true_ndim: %d\n", true_ndim);

            // Check if it's a convolution layer that has been flattened into a 2D GEMM matrix
            if (net_layer->type == LAYER_CONVOLUTION && true_ndim == 2) {
                true_ndim = 4;
                
                int prev_out_channels = 1; // Fallback for the first layer
                if (i > 0) {
                    for(int idx = i-1; idx >= 0; idx--){
                        NetworkLayer* prev_nl = &(net->layers[idx]);
                        if(prev_nl->type == LAYER_CONVOLUTION){
                            Layer* prev_conv = (Layer*)prev_nl->layer_data;
                            if(prev_conv) prev_out_channels = prev_conv->output_channels;
                            break;
                        }else if(prev_nl->type == LAYER_DENSE){
                            Layer* prev_dense = (Layer*)prev_nl->layer_data;
                            if(prev_dense) prev_out_channels = prev_dense->output_channels;
                            break;
                        }
                    }
                }

                int k_size = (layer->kernel_size > 0) ? layer->kernel_size : 3;

                int custom_shape[4] = {
                    layer->output_channels,  // out_channels
                    prev_out_channels,       // in_channels
                    k_size,                  // kernel_height
                    k_size                   // kernel_width
                };

                printf("\t[storage] custom shape[4] = {out_channels: %d, in_channels: %d, kernel_height: %d, kernel_width: %d}\n", layer->output_channels, prev_out_channels, k_size, k_size);
                
                fwrite(&true_ndim, sizeof(int), 1, file);
                fwrite(custom_shape, sizeof(int), 4, file);
            } else {
                fwrite(&true_ndim, sizeof(int), 1, file);
                fwrite(layer->weights->shape, sizeof(int), true_ndim, file);
            }

            // Data payload
            fwrite(layer->weights->data, sizeof(float), layer->weights->total_elements, file);
            
            // --- BIASES ---
            if (layer->biases) {
                fwrite(&(layer->biases->ndim), sizeof(int), 1, file);
                fwrite(layer->biases->shape, sizeof(int), layer->biases->ndim, file);
                fwrite(layer->biases->data, sizeof(float), layer->biases->total_elements, file);
            }
        }
    }





    printf("\n[SERIALIZATION DEBUG] Checking file stream integrity flags...\n");
    if(ferror(file)){
        printf("[SERIALIZATION CRITICAL] OS I/O error occurred during serialization layout pass!\n");
        fclose(file);
        remove(temp_location);
        return;
    } else {
         printf("[SERIALIZATION DEBUG] Layout pass completed smoothly. Closing temporary file context.\n");
    }
    fclose(file);

    printf("[SERIALIZATION DEBUG] Swapping temporary file into final location placement...\n");
    if(rename(temp_location, params->save_location) != 0){
        printf("[SERIALIZATION CRITICAL] File rename step failed! check disk write permissions.\n");
        remove(temp_location);
        return;
    }

    printf("[SERIALIZATION DEBUG] Model fully serialized and saved to: %s\n", params->save_location);
    printf("==================================================\n\n");
}

  

void Trainer_load_model(Network* net, Hyperparameters* params, Progress* progress) {
    printf("\n==================================================\n");
    printf("[DESERIALIZATION DEBUG] Entering Trainer_load_model\n");
    printf("[DESERIALIZATION DEBUG] Target Load Path: %s\n", params->save_location);
    printf("==================================================\n");

    FILE* file = fopen(params->save_location, "rb");
    if (!file) {
        printf("[DESERIALIZATION CRITICAL] Could not open file for loading: %s\n", params->save_location);
        return;
    }

    char header[2];
    size_t header_read = fread(header, sizeof(char), 2, file);
    printf("[DESERIALIZATION DEBUG] Header bytes read: %zu, Value: '%.2s'\n", header_read, header);

    if (header_read != 2 || strncmp(header, "NN", 2) != 0) {
        printf("[DESERIALIZATION CRITICAL] ERROR: 'NN' header cookie mismatch or not found!\n");
        fclose(file);
        return;
    }

    if (progress != NULL) {
        printf("[DESERIALIZATION DEBUG] progress pointer provided (%p). Reading Progress struct (%zu bytes)...\n", (void*)progress, sizeof(Progress));
        if (fread(progress, sizeof(Progress), 1, file) != 1) {
            printf("[DESERIALIZATION WARNING] Progress struct read incomplete.\n");
        }
    } else {
        printf("[DESERIALIZATION DEBUG] progress pointer is NULL. Skipping Progress struct (%zu bytes) via fseek...\n", sizeof(Progress));
        fseek(file, sizeof(Progress), SEEK_CUR);
    }

    int num_layers = 0;
    size_t layers_read = fread(&num_layers, sizeof(int), 1, file);
    printf("[DESERIALIZATION DEBUG] Read layer count variable. Success: %zu, Value found: %d layers\n", layers_read, num_layers);

    if (!net) {
        printf("[DESERIALIZATION CRITICAL] Passed network object context is NULL!\n");
        fclose(file);
        return;
    }

    // Force network allocation sequence to use Option B if it's a blank template
    if (net->layers == NULL) {
        printf("[DESERIALIZATION DEBUG] net->layers is NULL! Forcing net->num_layers to 0 to target Option B initialization.\n");
        net->num_layers = 0;
    }

    printf("[DESERIALIZATION DEBUG] Diverging into layout parser loops. Evaluating options condition...\n");
    if (net->num_layers > 0) {
        printf("[DESERIALIZATION DEBUG] ---> branching to OPTION A (Existing layout match)\n");
    } else {
        printf("[DESERIALIZATION DEBUG] ---> branching to OPTION B (Build architecture dynamically)\n");
    }
    printf("==================================================\n\n");

    // =========================================================================
    // OPTION A: Network structure already made (e.g., initialized in pipeline)
    // =========================================================================
    if (net->num_layers > 0) {
        if (net->num_layers != num_layers) {
            printf("ERROR: inputted layers count (%d) does not match loaded layers (%d)\n", net->num_layers, num_layers);
            fclose(file);
            return;
        }

        for (int i = 0; i < num_layers; i++) {
            NetworkLayer* net_layer = &(net->layers[i]);
            Layer* layer = (Layer*)net_layer->layer_data;

            LayerType saved_type;
            ActivationType saved_act;
            int has_weights;

            if (fread(&saved_type, sizeof(LayerType), 1, file) != 1) {break;}
            if (fread(&saved_act, sizeof(ActivationType), 1, file) != 1) {break;}
            if (fread(&has_weights, sizeof(int), 1, file) != 1) {break;}

            net_layer->type = saved_type;
            layer->activation = saved_act;

            if (has_weights) {
                int w_ndim;
                if (fread(&w_ndim, sizeof(int), 1, file) != 1) {}
                if (layer->weights->ndim != w_ndim) {
                    printf("ERROR: Layer %d weights dimensions mismatch\n", i);
                    fclose(file);
                    return;
                }

                int* temp_w = malloc(w_ndim * sizeof(int));
                if (fread(temp_w, sizeof(int), w_ndim, file) != (size_t)w_ndim) {}
                for (int j = 0; j < w_ndim; j++) {
                    if (layer->weights->shape[j] != temp_w[j]) {
                        printf("ERROR: Layer %d weights shape mismatch\n", i);
                        free(temp_w);
                        fclose(file);
                        return;
                    }
                }
                free(temp_w);
                if (fread(layer->weights->data, sizeof(float), layer->weights->total_elements, file) != (size_t)layer->weights->total_elements) {}

                int b_ndim;
                if (fread(&b_ndim, sizeof(int), 1, file) != 1) {}
                if (layer->biases->ndim != b_ndim) {
                    printf("ERROR: Layer %d biases dimensions mismatch\n", i);
                    fclose(file);
                    return;
                }

                int* temp_b = malloc(b_ndim * sizeof(int));
                if (fread(temp_b, sizeof(int), b_ndim, file) != (size_t)b_ndim) {} 
                for (int j = 0; j < b_ndim; j++) {
                    if (layer->biases->shape[j] != temp_b[j]) {
                        printf("ERROR: Layer %d biases shape mismatch\n", i);
                        free(temp_b);
                        fclose(file);
                        return;
                    }
                }
                free(temp_b);
                if (fread(layer->biases->data, sizeof(float), layer->biases->total_elements, file) != (size_t)layer->biases->total_elements) {}
            }
        }
    }
    // =========================================================================
    // OPTION B: Building network layers from scratch using passed-in hparams
    // =========================================================================


    else
    {

       if(!net){
            printf("ERROR: must have a valid pointer to network\n");
            fclose(file);
            return;
        }

        net->num_layers = 0;
        net->layers = NULL;

        //int current_height = params->input_height;
        //int current_width = params->input_width;
        int current_height = 120;
        int current_width  = 160;
        int current_channels = 1; 

        printf("[LOOP DEBUG] Entering dynamic loop for %d expected layers...\n", num_layers);
        fflush(stdout);

        for(int i = 0; i < num_layers; i++){
            printf("\n--------------------------------------------------\n");
            printf("[LOOP LAYER %d] Starting iteration layout check...\n", i);
            fflush(stdout);


            LayerType type;
            ActivationType activation;
            int has_weights = -1;

            if (fread(&type, sizeof(LayerType), 1, file) != 1) { break; }
            if (fread(&activation, sizeof(ActivationType), 1, file) != 1) { break; }
            if (fread(&has_weights, sizeof(int), 1, file) != 1) { break; }


            printf("[LOOP LAYER %d] Decoded structural types: Type=%d, Act=%d, HasWeights=%d\n", i, type, activation, has_weights);
            fflush(stdout);

            if (type == LAYER_ADD) {
                printf("[LOOP LAYER %d] Execution path: LAYER_ADD\n", i); fflush(stdout);
                Network_add_addition(net, 0, 0); 
                continue;
            }
            if (type == LAYER_UPSAMPLE) {
                printf("[LOOP LAYER %d] Execution path: LAYER_UPSAMPLE\n", i); fflush(stdout);
                Network_add_upsample(net, 2, 0); 
                continue;
            }

            Layer* new_layer = NULL;

            

            if (has_weights) {
                int w_dim = 0;
                if (fread(&w_dim, sizeof(int), 1, file) != 1) {
                    printf("[LOOP LAYER %d] Error reading w_dim\n", i); fflush(stdout);
                }
                printf("[LOOP LAYER %d] Raw file metadata -> w_dim: %d\n", i, w_dim);
                fflush(stdout);
                
                int* w_shape = malloc(w_dim * sizeof(int));
                if (fread(w_shape, sizeof(int), w_dim, file) != (size_t)w_dim) {
                    printf("[LOOP LAYER %d] Error reading w_shape array\n", i); fflush(stdout);
                }

                // PRINT EXACTLY WHAT THE FILE SAYS THE SHAPE IS
                printf("[LOOP LAYER %d] Raw file metadata -> w_shape elements: ", i);
                for(int d = 0; d < w_dim; d++) {
                    printf("[%d]: %d  ", d, w_shape[d]);
                }
                printf("\n");
                fflush(stdout);


            if (type == LAYER_DENSE) {
                    printf("[LOOP LAYER %d] Building DENSE with shape: %d x %d\n", i, w_shape[0], w_shape[1]); fflush(stdout);
                    new_layer = Layer_make_dense(w_shape[0], w_shape[1], activation, 0);
                    
                    size_t r_w = fread(new_layer->weights->data, sizeof(float), new_layer->weights->total_elements, file);
                    printf("[LOOP LAYER %d] Read %zu / %d weights.\n", i, r_w, new_layer->weights->total_elements);
                    
                    printf("[DIAGNOSTIC LAYER %d] First 5 Dense weights: ", i);
                    for(int w = 0; w < (new_layer->weights->total_elements < 5 ? new_layer->weights->total_elements : 5); w++) {
                        printf("%f ", new_layer->weights->data[w]);
                    }
                    printf("\n"); fflush(stdout);



                    int b_dim = 0;
                    if (fread(&b_dim, sizeof(int), 1, file) != 1) {}
                    int* b_shape = malloc(b_dim * sizeof(int));
                    if (fread(b_shape, sizeof(int), b_dim, file) != (size_t)b_dim) {}
                    free(w_shape);
                    if (fread(new_layer->biases->data, sizeof(float), new_layer->biases->total_elements, file) != (size_t)new_layer->biases->total_elements) {}
                    free(b_shape);

                    Network_add_dense(net, new_layer,0);

                } 
                else if (type == LAYER_CONVOLUTION) {
                    int out_channels = w_shape[0];
                    int in_channels  = w_shape[1];
                    int kernel_size  = w_shape[2];

                    if (in_channels == 0 && current_channels > 0) {
                        printf("[PATCH] Detected 0 input channels in file. Overriding with tracked current_channels: %d\n", current_channels);
                        fflush(stdout);
                        in_channels = current_channels;
                    }
                    
                    printf("[LOOP LAYER %d] Passing to Layer_make_convolution -> In: %d, Out: %d, K: %d\n", i, in_channels, out_channels, kernel_size);
                    fflush(stdout);

                    new_layer = Layer_make_convolution(in_channels, out_channels, current_height, current_width, kernel_size, 1,0, activation,0);//params->stride, params->padding

                    int expected_elements = out_channels * in_channels * kernel_size * kernel_size;
                    printf("[LOOP LAYER %d] Allocated layer weights buffer pointer: %p, Total Expected Elements to read: %d\n", i, (void*)new_layer->weights->data, expected_elements);
                    fflush(stdout);
                    
                    size_t read_elements = fread(new_layer->weights->data, sizeof(float), new_layer->weights->total_elements, file);
                    printf("[LOOP LAYER %d] Fread weights completion status: read %zu elements\n", i, read_elements);
                    
                    printf("[DIAGNOSTIC LAYER %d] First 5 Conv weights: ", i);
                    for(int w = 0; w < (expected_elements < 5 ? expected_elements : 5); w++) {
                        printf("%f ", new_layer->weights->data[w]);
                    }
                    printf("\n"); fflush(stdout);
                    
                    free(w_shape);

                    int b_dim = 0;
                    if (fread(&b_dim, sizeof(int), 1, file) != 1) {}
                    int* b_shape = malloc(b_dim * sizeof(int));
                    if (fread(b_shape, sizeof(int), b_dim, file) != (size_t)b_dim) {}
                    if (fread(new_layer->biases->data, sizeof(float), new_layer->biases->total_elements, file) != (size_t)new_layer->biases->total_elements) {}
                    free(b_shape);

                    int next_height = (current_height - kernel_size + 2 * params->padding) / params->stride + 1;
                    int next_width  = (current_width  - kernel_size + 2 * params->padding) / params->stride + 1;
                    //
                    Network_add_convolution(net, new_layer, next_height, next_width,0);
                    current_height = next_height;
                    current_width  = next_width;
                    current_channels = out_channels;




                    int new_idx = net->num_layers - 1;
                    int conv_out_shape[4] = {1, current_channels, current_height, current_width};
                    net->Layer_outputs[new_idx] = Tensor_make(4, conv_out_shape);





                }
            }




            else if (type == LAYER_POOLING) {
                printf("[LOOP LAYER %d] Constructing POOLING\n", i);
                fflush(stdout);
                
                new_layer = Layer_make_pooling(current_channels, current_height, current_width, params->pool_size, 2, 0);
                Network_add_pooling(net, new_layer, 0);
                
                current_height = ((current_height - params->pool_size) / 2) + 1;
                current_width  = ((current_width  - params->pool_size) / 2) + 1;


                int new_idx = net->num_layers - 1;
                int pool_out_shape[4] = {1, current_channels, current_height, current_width};
                net->Layer_outputs[new_idx] = Tensor_make(4, pool_out_shape);
            }
            
            printf("[LOOP LAYER %d] Finished processing successfully.\n", i);
            fflush(stdout);
        }
    }







    if (ferror(file)) {
        printf("ERROR: OS error occurred while parsing saved file\n");
    } else {
        printf("Model state successfully loaded!\n");
    }

    fclose(file);
}





float Trainer_evaluate(Network* net, char* dataset_path, int val_start_sample, int val_samples, Hyperparameters params){

    float total_loss = 0.0f;
    int correct_predictions = 0;
    int total_samples = 0;

    if (params.batch_size == 0) {
        return 0.0f;
    }

    int num_batches = (val_samples + params.batch_size - 1) / params.batch_size;

    int in_channels = net->layers[0].type == 1 ? ((Layer*)net->layers[0].layer_data)->x_cache->shape[1] : 1;
    int in_height = params.input_height;
    int in_width  = params.input_width;

    int x_shape[4] = {params.batch_size, in_channels, in_height, in_width};
    Tensor* x_work = Tensor_make(4, x_shape);

    int y_shape[4] = {params.batch_size, 1, in_height, in_width};
    Tensor* y_work = Tensor_make(4, y_shape);

    Dataset* batch = Dataset_make(x_work, y_work);

    int grad_shape[4] = {params.batch_size, 1, in_height, in_width};
    Tensor* evaluation_grad_work = Tensor_make(4, grad_shape);

    for(int b = 0; b < num_batches; b++){
        int validation_file_batch_idx = (val_start_sample / params.batch_size) + b;

        int samples_read = Dataset_read_batch(dataset_path, validation_file_batch_idx, params.batch_size, batch, 0);

        if (samples_read <= 0) {
            continue;
        }

        // Dynamically adjust shapes
        batch->x->shape[0] = samples_read;
        batch->y->shape[0] = samples_read;
        evaluation_grad_work->shape[0] = samples_read;

        batch->x->total_elements = batch->x->shape[0] * batch->x->shape[1] * batch->x->shape[2] * batch->x->shape[3];
        batch->y->total_elements = batch->y->shape[0] * batch->y->shape[1] * batch->y->shape[2] * batch->y->shape[3];
        evaluation_grad_work->total_elements = evaluation_grad_work->shape[0] * evaluation_grad_work->shape[1] * evaluation_grad_work->shape[2] * evaluation_grad_work->shape[3];

        Tensor* predictions = Network_forward(net, batch->x, 0);

        total_loss += Network_compute_loss(net, predictions, batch->y, params.losstype, evaluation_grad_work);

        // For regression/distance tasks, accuracy metrics via argsmax don't apply,
        total_samples += samples_read;
    }

    float avg_loss = 0.0f;
    if (num_batches > 0) {
        avg_loss = total_loss / num_batches;
    }

    printf("\t[trainer evaluate] Evaluation | Avg_loss: %.4f\n", avg_loss);

    Tensor_free(evaluation_grad_work);
    Dataset_free(batch);

    return avg_loss;
}
