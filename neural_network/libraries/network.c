#include "network.h"
#include "layer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <float.h>



Network* Network_make(){
    Network* network = (Network*)malloc(sizeof(Network));
    if(!network) return NULL;
    
    network->num_layers = 0;
    network->layers = NULL;
    network->Layer_outputs = NULL;
    network->Layer_gradients = NULL;
    network->skip_grad_accum = NULL;
    network->skip_grad_accum_count = 0;
    network->current_loss = 0.0f;
    
    printf("\t network made\n");
    return network;
}


void Network_add_dense(Network* net, Layer* layer, int verbose){
    int new_layers = net->num_layers +1;

    NetworkLayer* temp_layers  = (NetworkLayer*)realloc(net->layers, sizeof(NetworkLayer) * new_layers);
    Tensor** temp_outputs = (Tensor**)realloc(net->Layer_outputs, sizeof(Tensor*) * new_layers);
    Tensor** temp_gradients = (Tensor**)realloc(net->Layer_gradients, sizeof(Tensor*) * new_layers);


    if(temp_layers == NULL || temp_outputs == NULL || temp_gradients == NULL){
        printf("ERROR out of memory when expanding\n");
        return;
    }

    if(net->num_layers > 0){
        NetworkLayer* prev_nl = &temp_layers[net->num_layers - 1];
        int prev_output_features = 0;
        
        if (prev_nl->type == LAYER_DENSE) {
            Layer* prev_layer = (Layer*)prev_nl->layer_data;
            prev_output_features = prev_layer->output_dim;
        } else if (prev_nl->type == LAYER_CONVOLUTION || prev_nl->type == LAYER_POOLING) {
            // Read directly from the allocated placeholder tensor shape configuration!
            Tensor* prev_out_tensor = temp_outputs[net->num_layers - 1]; // net->Layer_outputs may already be freed by the realloc above
            // If it's a 4D spatial volume, flatten it conceptually to match the incoming Dense input size
            if (prev_out_tensor->ndim == 4) {
                prev_output_features = prev_out_tensor->shape[1] * prev_out_tensor->shape[2] * prev_out_tensor->shape[3];
                if(verbose) printf("\t[NETWORK ADD DENSE] flattening prev_out tensor to %d", prev_output_features);
            } else {
                prev_output_features = prev_out_tensor->shape[1];
            }
        } else {
            // Pass validation for helper/structural nodes
            prev_output_features = layer->input_dim;
        }

        if(verbose) printf("\t[network add dense] Prev resolved elements: %d, New input_dim: %d\n", prev_output_features, layer->input_dim);
        if(prev_output_features != layer->input_dim){
            if(verbose) printf("ERROR: dimensions of new layer do not match\n");
            // Free the allocations we just expanded to avoid leaks
            net->layers = temp_layers;
            net->Layer_outputs = temp_outputs;
            net->Layer_gradients = temp_gradients;
            return;
        }
    }


    net->layers = temp_layers;
    net->Layer_outputs = temp_outputs;
    net->Layer_gradients = temp_gradients;

    int target_idx = net->num_layers;
    net->layers[target_idx].type = LAYER_DENSE;
    net->layers[target_idx].layer_data = (void*)layer;

    
    int temp_size[2] = {1, layer->output_dim};
    Tensor* temp_tensor = Tensor_make(2, temp_size);
    Tensor* grad_temp_tensor = Tensor_make(2, temp_size);

    net->Layer_outputs[target_idx] = temp_tensor;
    net->Layer_gradients[target_idx] = grad_temp_tensor;


    net->num_layers = new_layers;
    if(verbose) printf("\t[network add dense] num layers: %d | target idx: %d", new_layers, target_idx);

}


// Number of channels produced by layer idx, walking back through layers that
// keep the channel count (pooling, upsample, add).
static int channels_out_of(const NetworkLayer* layers, int idx){
    for(int k = idx; k >= 0; k--){
        if(layers[k].type == LAYER_CONVOLUTION && layers[k].layer_data){
            return ((Layer*)layers[k].layer_data)->output_channels;
        }
        if(layers[k].type == LAYER_DENSE && layers[k].layer_data){
            return ((Layer*)layers[k].layer_data)->output_dim;
        }
        if(layers[k].type == LAYER_POOLING && layers[k].layer_data){
            return ((Layer*)layers[k].layer_data)->input_dim;
        }
    }
    return 0;
}


void Network_add_convolution(Network* net, Layer* layer, int out_height, int out_width, int verbose) {
    int new_layers = net->num_layers + 1;

    NetworkLayer* temp_layers  = (NetworkLayer*)realloc(net->layers, sizeof(NetworkLayer) * new_layers);
    Tensor** temp_outputs = (Tensor**)realloc(net->Layer_outputs, sizeof(Tensor*) * new_layers);
    Tensor** temp_gradients = (Tensor**)realloc(net->Layer_gradients, sizeof(Tensor*) * new_layers);

    if(temp_layers == NULL || temp_outputs == NULL || temp_gradients == NULL){
        printf("ERROR out of memory when expanding network for convolution\n");
        return;
    }


    if(net->num_layers > 0){
        int prev_channels = channels_out_of(temp_layers, net->num_layers - 1); // net->layers may be freed by the realloc above

        if(verbose) printf("\t[network add convolution] Prev layer output channels: %d, New conv input channels: %d\n", prev_channels, layer->input_dim);
        
        if(prev_channels != layer->input_dim){
            if(verbose) printf("ERROR: convolution input channels do not match previous layer output channels\n");
            net->layers = temp_layers;
            net->Layer_outputs = temp_outputs;
            net->Layer_gradients = temp_gradients;
            return; 
        }
    }




    net->layers = temp_layers;
    net->Layer_outputs = temp_outputs;
    net->Layer_gradients = temp_gradients;

    int target_idx = net->num_layers;
    net->layers[target_idx].type = LAYER_CONVOLUTION;
    net->layers[target_idx].layer_data = (void*)layer;
    net->layers[target_idx].skip_source_idx = -1; 

    // layer->inputs_cache shape is [flat_kernel_features, out_height * out_width]
    //int out_spatial_elements = layer->inputs_cache->shape[1];

    // Network_forward will dynamically scale this buffer later if batch size changes
    //int temp_size[4] = {1, layer->output_channels, 4, 4};
    int temp_size[4] = {1, layer->output_channels, out_height, out_width};
    if(verbose) printf("\t[network add convolution] new sizes( channels: 1 | idx2: %d | height: %d | width: %d)\n",layer->output_channels, out_height, out_width);

    // For safety with get_layer_output_shape, we assign a placeholder that matches element boundaries
    net->Layer_outputs[target_idx] = Tensor_make(4, temp_size);
    net->Layer_gradients[target_idx] = Tensor_make(4, temp_size);

    net->num_layers = new_layers;
    if(verbose) printf("\t[network add convolution] new num layers: %d\n",net->num_layers);
}

void Network_add_pooling(Network* net, Layer* layer, int verbose) {
    int new_layers = net->num_layers + 1;

    NetworkLayer* temp_layers  = (NetworkLayer*)realloc(net->layers, sizeof(NetworkLayer) * new_layers);
    Tensor** temp_outputs = (Tensor**)realloc(net->Layer_outputs, sizeof(Tensor*) * new_layers);
    Tensor** temp_gradients = (Tensor**)realloc(net->Layer_gradients, sizeof(Tensor*) * new_layers);

    if(temp_layers == NULL || temp_outputs == NULL || temp_gradients == NULL){
        printf("ERROR out of memory when expanding network for pooling\n");
        return;
    }

    net->layers = temp_layers;
    net->Layer_outputs = temp_outputs;
    net->Layer_gradients = temp_gradients;

    int target_idx = net->num_layers;
    net->layers[target_idx].type = LAYER_POOLING;
    net->layers[target_idx].layer_data = (void*)layer;
    net->layers[target_idx].skip_source_idx = -1;
    if(verbose) printf("\t[network add pooling] skip source at target idx: %d\n",target_idx);

    int temp_size[4] = {
        1,
        layer->pooling_indices->shape[1], // channels
        layer->pooling_indices->shape[2], // out_height
        layer->pooling_indices->shape[3]  // out_width
    };

    if(verbose) printf("\t[network add pooling] (shapes) 1 | %d | %d | %d\n",layer->pooling_indices->shape[1] ,layer->pooling_indices->shape[2] ,layer->pooling_indices->shape[3]);

    net->Layer_outputs[target_idx] = Tensor_make(4, temp_size);
    net->Layer_gradients[target_idx] = Tensor_make(4, temp_size);

    net->num_layers = new_layers;
}


void Network_add_addition(Network* net, int skip_source_idx, int verbose) {
    net->num_layers++;
    net->layers = realloc(net->layers, net->num_layers * sizeof(NetworkLayer));
    net->Layer_outputs = realloc(net->Layer_outputs, net->num_layers * sizeof(Tensor*));
    net->Layer_gradients = realloc(net->Layer_gradients, net->num_layers * sizeof(Tensor*));

    int new_idx = net->num_layers - 1;
    net->layers[new_idx].type = LAYER_ADD;
    net->layers[new_idx].layer_data = NULL;
    net->layers[new_idx].skip_source_idx = skip_source_idx;

    net->Layer_outputs[new_idx] = NULL;
    net->Layer_gradients[new_idx] = NULL;

    if(verbose) printf("\t[network add addtion] new idx added: %d", new_idx);
}

void Network_add_upsample(Network* net, int scale_factor, int verbose) {
    // 1. Expand arrays
    int new_layers = net->num_layers + 1;
    NetworkLayer* temp_layers = (NetworkLayer*)realloc(net->layers, sizeof(NetworkLayer) * new_layers);
    Tensor** temp_outputs = (Tensor**)realloc(net->Layer_outputs, sizeof(Tensor*) * new_layers);
    Tensor** temp_gradients = (Tensor**)realloc(net->Layer_gradients, sizeof(Tensor*) * new_layers);

    if(!temp_layers || !temp_outputs || !temp_gradients) {
        printf("ERROR: Memory allocation failed in Network_add_upsample\n");
        return;
    }

    net->layers = temp_layers;
    net->Layer_outputs = temp_outputs;
    net->Layer_gradients = temp_gradients;

    // 2. Setup layer metadata
    int new_idx = net->num_layers;
    net->layers[new_idx].type = LAYER_UPSAMPLE;
    net->layers[new_idx].layer_data = NULL; // weightless; left uninitialised, Network_free would free a garbage pointer
    // We store the scale factor in skip_source_idx as a trick
    // since Upsample doesn't have a source index.
    net->layers[new_idx].skip_source_idx = scale_factor;
    if(verbose) printf("\t[network add upsample] upsample doesnt have source index so it is set to: %d", scale_factor);

    // 3. Initialize placeholders (Forward loop will auto-resize these)
    int default_shape[4] = {1, 1, 1, 1};
    net->Layer_outputs[new_idx] = Tensor_make(4, default_shape);
    net->Layer_gradients[new_idx] = Tensor_make(4, default_shape);

    net->num_layers = new_layers;
}



// Static local helper to resolve the output shape of a layer dynamically
static void get_layer_output_shape(const Network* net, int layer_idx, const Tensor* input, int* out_ndim, int* out_shape) {
    NetworkLayer* nl = &net->layers[layer_idx];

    if (nl->type == LAYER_DENSE) {
      // [Batch, Output_Dim]
        Layer* dense = (Layer*)nl->layer_data;



        if (layer_idx == net->num_layers - 1) {

            Tensor* first_layer_out = net->Layer_outputs[0];
            if (first_layer_out && first_layer_out->ndim == 4) {
                int orig_height = first_layer_out->shape[2]; // e.g., 120
                int orig_width  = first_layer_out->shape[3]; // e.g., 160
                
                // Does this terminal dense layer match the pixel canvas size?
                if (dense->output_dim == (orig_height * orig_width)) {
                    *out_ndim = 4;
                    out_shape[0] = input->shape[0]; // Batch size
                    out_shape[1] = 1;               // 1 Channel (Spatial Depth Map)
                    out_shape[2] = orig_height;     // Dynamically match your exact camera height config
                    out_shape[3] = orig_width;      // Dynamically match your exact camera width config
                    return;
                }
            }

        }


        *out_ndim = 2;
        out_shape[0] = input->shape[0]; // Batch size
        out_shape[1] = dense->output_dim;
        out_shape[2] = 0; 
        out_shape[3] = 0;

    } else if (nl->type == LAYER_CONVOLUTION) {
        //[Batch, Channels, Height, Width]
        Layer* conv = (Layer*)nl->layer_data;
        *out_ndim = 4;
        out_shape[0] = input->shape[0]; // Batch 
        out_shape[1] = conv->output_channels;

        int h_num = input->shape[2] - conv->kernel_size + 2 * conv->padding;
        int w_num = input->shape[3] - conv->kernel_size + 2 * conv->padding;
        
        out_shape[2] = (h_num < 0 ? 0 : (h_num / conv->stride)) + 1;
        out_shape[3] = (w_num < 0 ? 0 : (w_num / conv->stride)) + 1;

    } else if (nl->type == LAYER_POOLING) {
        Layer* pool = (Layer*)nl->layer_data;
        *out_ndim = 4;
        out_shape[0] = input->shape[0]; // Batch size
        out_shape[1] = input->shape[1]; // Channels stay the same

        int h_num = input->shape[2] - pool->pool_size;
        int w_num = input->shape[3] - pool->pool_size;

        out_shape[2] = (h_num < 0 ? 0 : (h_num / pool->stride)) + 1;
        out_shape[3] = (w_num < 0 ? 0 : (w_num / pool->stride)) + 1;
        

    } else if (net->layers[layer_idx].type == LAYER_ADD) {

        *out_ndim = input->ndim;

        for (int d = 0; d < input->ndim; d++) {
            out_shape[d] = input->shape[d];
        }
    }else if (nl->type == LAYER_UPSAMPLE) {
        int scale_factor = nl->skip_source_idx; 
        *out_ndim = 4;
        out_shape[0] = input->shape[0]; 
        out_shape[1] = input->shape[1];
        out_shape[2] = input->shape[2] * scale_factor; 
        out_shape[3] = input->shape[3] * scale_factor;
    }

}



Tensor* Network_forward(Network* net, const Tensor* input, int verbose){
    if(!net || !input) return NULL;    

    if(verbose) printf("\n=== MODEL ARCHITECTURE SHAPE RUNTIME GRAPH ===\n");
    if(verbose){ 
        for(int j = 0; j < net->num_layers; j++) {
            Tensor* out_t = net->Layer_outputs[j];
            printf("Layer %2d [Type Enum: %d]: Placeholder Shape -> [%d, %d, %d, %d]\n",
                   j, net->layers[j].type, 
                   out_t ? out_t->shape[0] : -1,
                   out_t ? out_t->shape[1] : -1,
                   out_t ? out_t->shape[2] : -1,
                   out_t ? out_t->shape[3] : -1);
        }
        printf("==============================================\n\n");
    }

    for(int i = 0; i < net->num_layers; i++){
        Tensor* current_input = (i == 0) ? (Tensor*)input : net->Layer_outputs[i-1];
        int target_ndim = 0;
        int target_shape[4] = {0};
        get_layer_output_shape(net, i, current_input, &target_ndim, target_shape);

        if(verbose) printf("about to go into tensor_matches_shape\n");
        if(!Tensor_matches_shape(net->Layer_outputs[i], target_ndim, target_shape)){
            Tensor_free(net->Layer_outputs[i]);
            if(verbose) printf("\t[network forward before tensor make for layer outputs] target_ndim: %d, target_shape: [%d, %d, %d, %d]\n", target_ndim, target_shape[0], target_shape[1], target_shape[2], target_shape[3]);
            net->Layer_outputs[i] = Tensor_make(target_ndim,target_shape); 
        }

        if(!Tensor_matches_shape(net->Layer_gradients[i], target_ndim, target_shape)){            
            Tensor_free(net->Layer_gradients[i]);
            if(verbose) printf("\t[network forward before tensor make for layer gradients] target_ndim: %d, target_shape: [%d, %d, %d, %d]\n", target_ndim, target_shape[0], target_shape[1], target_shape[2], target_shape[3]);
            net->Layer_gradients[i] = Tensor_make(target_ndim, target_shape); 
        }


        Tensor* current_output = net->Layer_outputs[i];
        Layer* layer = (Layer*)net->layers[i].layer_data;

        
        //later make case for more types
        if(net->layers[i].type == LAYER_DENSE){
            DenseLayer_forward(layer, current_input, current_output, verbose);
        }else if(net->layers[i].type == LAYER_CONVOLUTION){
            ConvolutionLayer_forward(layer, current_input, current_output, verbose);     
        }else if(net->layers[i].type == LAYER_POOLING){
            PoolingLayer_forward(layer, current_input, current_output);
        }else if(net->layers[i].type == LAYER_ADD){ 
            int skip_idx = net->layers[i].skip_source_idx;
            Tensor* skip_tensor = net->Layer_outputs[skip_idx];
            if(!skip_tensor || skip_tensor->total_elements != current_output->total_elements){
                fprintf(stderr, "[NETWORK ERROR] Add layer %d: skip source %d has %d elements, input has %d. Check the skip index and channel counts.\n",
                        i, skip_idx, skip_tensor ? skip_tensor->total_elements : -1, current_output->total_elements);
                exit(EXIT_FAILURE);
            }
            Layer_forward_add(current_input, skip_tensor, current_output);
        }else if(net->layers[i].type == LAYER_UPSAMPLE){
            int scale_factor = net->layers[i].skip_source_idx;
            Layer_forward_upsample(current_input, current_output, scale_factor);
        }

    }
    if(verbose) printf("exiting network forward\n");
    
    return net->Layer_outputs[net->num_layers-1];
}



void Network_backward(Network* net, const Tensor* loss_gradient, Tensor* grad_input, int verbose){

    if(net->skip_grad_accum_count != net->num_layers){
        if(net->skip_grad_accum){
            for(int k = 0; k < net->skip_grad_accum_count; k++) Tensor_free(net->skip_grad_accum[k]);
            free(net->skip_grad_accum);
        }
        net->skip_grad_accum = (Tensor**)calloc(net->num_layers, sizeof(Tensor*));
        net->skip_grad_accum_count = net->num_layers;
    }
    
    for(int i = net->num_layers -1; i>= 0; i--){
        if(verbose) printf("DEBUG: Processing Layer %d (Type Enum Value: %d)\n", i, net->layers[i].type);

        Tensor* current_output_gradient = NULL;
        if(i == net->num_layers -1){
            current_output_gradient = (Tensor*)loss_gradient;
        }else{
            current_output_gradient = net->Layer_gradients[i];
            // Add any skip-connection gradient that LAYER_ADD layers further up routed here.
            Tensor* acc = net->skip_grad_accum[i];
            if(acc && current_output_gradient && acc->total_elements == current_output_gradient->total_elements){
                for(int g = 0; g < acc->total_elements; g++){
                    current_output_gradient->data[g] += acc->data[g];
                    acc->data[g] = 0.0f;
                }
            }
        }

        if(verbose) printf("  -> current_output_gradient: %s (Elements: %d)\n",current_output_gradient ? "VALID" : "NULL",current_output_gradient ? current_output_gradient->total_elements : 0);

        Tensor* current_input_gradient = NULL;
        if(i == 0){ 
            current_input_gradient = grad_input;
        }else{ 
            current_input_gradient = net->Layer_gradients[i-1];
        }

        if(verbose) printf("  -> current_input_gradient: %s\n", current_input_gradient ? "VALID" : "NULL");

        Layer* layer = (Layer*)net->layers[i].layer_data;


        if(net->layers[i].type == LAYER_DENSE){ 
            if(verbose) printf("  -> Executing Dense Layer Backward...\n");
            //------------------------------

            if (current_output_gradient && current_output_gradient->ndim == 4) {
                current_output_gradient->ndim = 2;
                current_output_gradient->shape[1] = current_output_gradient->shape[1] * current_output_gradient->shape[2] * current_output_gradient->shape[3];
                current_output_gradient->shape[2] = 0;
                current_output_gradient->shape[3] = 0;
            }

            //------------------------------
            DenseLayer_backward(layer, current_output_gradient, current_input_gradient, verbose);
        }else if(net->layers[i].type == LAYER_CONVOLUTION){
            if(verbose) printf("  -> Executing Convolution Layer Backward...\n");
            if(!layer->x_cache) printf("     WARNING: layer->x_cache is NULL!\n");
            ConvolutionLayer_backward(layer, current_output_gradient, current_input_gradient, verbose);     
        }else if(net->layers[i].type == LAYER_POOLING){
            if(verbose) printf("  -> Executing Pooling Layer Backward...\n");
            PoolingLayer_backward(layer, current_output_gradient, current_input_gradient);
        }else if(net->layers[i].type == LAYER_ADD){
            if(verbose) printf("  -> Executing Add Layer Backward (Skip Index: %d)...\n", net->layers[i].skip_source_idx);
            // d(out)/d(input) = 1 for both branches.
            if(i > 0){
                for(int g = 0; g < current_output_gradient->total_elements; g++){
                    current_input_gradient->data[g] = current_output_gradient->data[g];
                }
            }
            // The skip branch's gradient can't be written straight into
            // Layer_gradients[skip_idx]: the layer after skip_idx overwrites that
            // buffer when it runs its own backward later in this loop (this is
            // what used to silently drop all skip gradients). Park it in
            // skip_grad_accum and add it once that layer is done.
            int skip_idx = net->layers[i].skip_source_idx;
            Tensor* acc = net->skip_grad_accum[skip_idx];
            if(!acc || acc->total_elements != current_output_gradient->total_elements){
                Tensor_free(acc);
                acc = Tensor_make(current_output_gradient->ndim, (int*)current_output_gradient->shape);
                net->skip_grad_accum[skip_idx] = acc;
            }
            for(int g = 0; g < current_output_gradient->total_elements; g++){
                acc->data[g] += current_output_gradient->data[g];
            }
        }else if(net->layers[i].type == LAYER_UPSAMPLE){
            if(verbose) printf("  -> Executing Upsample Layer Backward...\n");
            int scale_factor = net->layers[i].skip_source_idx;
            Layer_backward_upsample(current_output_gradient, current_input_gradient, scale_factor);
        }
        if(verbose) printf("DEBUG: Layer %d Complete.\n\n", i);
    }
}




void Network_update(Network* net, float learning_rate, int verbose){
    for(int i = 0; i < net->num_layers; i++){
        int type = net->layers[i].type;
        void* data = net->layers[i].layer_data;

         if(type == LAYER_DENSE || type == LAYER_CONVOLUTION) {
            if (data != NULL) {
                if(verbose) printf("  -> Calling Layer_update on Layer %d...\n", i);
                Layer* layer = (Layer*)data;
                Layer_update(layer, learning_rate);
                if(verbose) printf("  -> Layer %d updated successfully.\n", i);
            } else {
                printf("  -> WARNING: Layer %d is weights-based but data pointer is NULL!\n", i);
            }
        }
    } 
}


void Network_update_adam(Network* net, float learning_rate, int step){
    for(int i = 0; i < net->num_layers; i++){
        int type = net->layers[i].type;
        if((type == LAYER_DENSE || type == LAYER_CONVOLUTION) && net->layers[i].layer_data){
            Layer_update_adam((Layer*)net->layers[i].layer_data, learning_rate, step);
        }
    }
}


// ---------------------------------------------------------------------------
// MiDaS-style depth loss (Ranftl et al., "Towards Robust Monocular Depth
// Estimation"), on inverse depth, per image, over pixels with target > 0:
//
//   s, t   = least-squares fit of  s*pred + t  to target          (scale/shift)
//   r      = s*pred + t - target                                  (aligned residual)
//   L_ssi  = mean(r^2)                       -> relative structure, any camera/dataset
//   L_grad = mean over scales k=1,2,4 of mean(|r(x+k)-r(x)| + |r(y+k)-r(y)|)
//                                            -> sharp depth edges
//   L_met  = mean((pred - target)^2)         -> keeps output in metric inverse depth
//                                               so the SLAM projection still works
//   loss   = W_SSI*L_ssi + W_GRAD*L_grad + W_MET*L_met   (averaged over the batch)
//
// The gradient is exact, including the dependence of s on pred (t cancels in
// the gradient term; for L_ssi the derivatives through s and t vanish because
// they are least-squares optimal).
// ---------------------------------------------------------------------------
#define MIDAS_W_SSI  1.0f
#define MIDAS_W_GRAD 0.5f
#define MIDAS_W_MET  0.5f

static float midas_loss(const Tensor* pred, const Tensor* target, Tensor* grad){
    int B = pred->shape[0];
    int H = (pred->ndim == 4) ? pred->shape[2] : 1;
    int W = (pred->ndim == 4) ? pred->shape[3] : pred->total_elements / B;
    int HW = H * W;
    const int scales[3] = {1, 2, 4};
    const int num_scales = 3;

    float* g_r = (float*)malloc(HW * sizeof(float)); // dL_grad / dr for one image
    double total = 0.0;

    for(int i = 0; i < pred->total_elements; i++) grad->data[i] = 0.0f;

    for(int b = 0; b < B; b++){
        const float* p = &pred->data[b * HW];
        const float* y = &target->data[b * HW];
        float* g = &grad->data[b * HW];

        int n = 0;
        double sp = 0.0, sy = 0.0;
        for(int i = 0; i < HW; i++) if(y[i] > 0.0f){ sp += p[i]; sy += y[i]; n++; }
        if(n < 2) continue;
        double mp = sp / n, my = sy / n;
        double sxx = 0.0, sxy = 0.0;
        for(int i = 0; i < HW; i++) if(y[i] > 0.0f){
            double dp = p[i] - mp;
            sxx += dp * dp;
            sxy += dp * (y[i] - my);
        }
        int s_valid = sxx > 1e-8;
        double s = s_valid ? sxy / sxx : 1.0;
        double t = my - s * mp;

        // L_ssi and L_met
        double l_ssi = 0.0, l_met = 0.0;
        for(int i = 0; i < HW; i++) if(y[i] > 0.0f){
            double r = s * p[i] + t - y[i];
            double m = p[i] - y[i];
            l_ssi += r * r;
            l_met += m * m;
            g[i] += (float)((MIDAS_W_SSI * 2.0 * s * r + MIDAS_W_MET * 2.0 * m) / (n * (double)B));
        }
        l_ssi /= n;
        l_met /= n;

        // L_grad on the aligned residual
        for(int i = 0; i < HW; i++) g_r[i] = 0.0f;
        double l_grad = 0.0;
        double dL_ds = 0.0; // through r = s*p + t - y, d r / d s = p
        for(int si = 0; si < num_scales; si++){
            int k = scales[si];
            int pairs = 0;
            for(int r0 = 0; r0 < H; r0++) for(int c = 0; c < W; c++){
                int a = r0 * W + c;
                if(y[a] <= 0.0f) continue;
                if(c + k < W && y[a + k] > 0.0f) pairs++;
                if(r0 + k < H && y[a + k * W] > 0.0f) pairs++;
            }
            if(pairs == 0) continue;
            double norm = 1.0 / ((double)pairs * num_scales);
            for(int r0 = 0; r0 < H; r0++) for(int c = 0; c < W; c++){
                int a = r0 * W + c;
                if(y[a] <= 0.0f) continue;
                int nbr[2] = { (c + k < W) ? a + k : -1, (r0 + k < H) ? a + k * W : -1 };
                for(int q = 0; q < 2; q++){
                    int bi = nbr[q];
                    if(bi < 0 || y[bi] <= 0.0f) continue;
                    double d = s * (p[bi] - p[a]) - (y[bi] - y[a]);
                    l_grad += fabs(d) * norm;
                    double sg = (d > 0.0) ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
                    g_r[bi] += (float)(sg * norm);
                    g_r[a]  -= (float)(sg * norm);
                    dL_ds   += sg * norm * (p[bi] - p[a]);
                }
            }
        }
        // dL_grad/dp_i = s * dL/dr_i  +  dL/ds * ds/dp_i,
        // ds/dp_i = ((y_i - my) - 2 s (p_i - mp)) / sxx   (valid pixels only)
        for(int i = 0; i < HW; i++) if(y[i] > 0.0f){
            double dsdp = s_valid ? ((y[i] - my) - 2.0 * s * (p[i] - mp)) / sxx : 0.0;
            g[i] += (float)(MIDAS_W_GRAD * (s * g_r[i] + dL_ds * dsdp) / (double)B);
        }

        total += MIDAS_W_SSI * l_ssi + MIDAS_W_GRAD * l_grad + MIDAS_W_MET * l_met;
    }

    free(g_r);
    return (float)(total / B);
}


float Network_compute_loss(Network* net, const Tensor* predictions, const Tensor* targets, LossType loss_type, Tensor* loss_gradient_dest){

    if(predictions->total_elements !=  targets->total_elements){
        printf("ERROR: total elements do not match for pred and targets");
        return 0.0f;
    }

    if(loss_gradient_dest->total_elements != predictions->total_elements){
        printf("ERROR: loss_gradient_dest capacity mismatch! (Expected: %d, Got: %d)\n", 
               predictions->total_elements, loss_gradient_dest->total_elements);
        return 0.0f;
    }   
    
    float avg_loss = 0.0f;

    switch(loss_type){
        case LOSS_MSE:{
            float l_squared = 0.0;
            for(int i = 0; i < predictions->total_elements; i++){
                float diff = predictions->data[i] - targets->data[i];
                l_squared += diff * diff;
                loss_gradient_dest->data[i] = (2.0f*(diff)) / (float)(predictions->total_elements);
            }
            avg_loss = l_squared / (float)(predictions->total_elements);
            break;
        }

        case LOSS_MASKED_MSE:{
            // Depth datasets store missing depth as 0. Leave those pixels out of
            // both the loss and the gradient so the model isn't trained to call them "infinitely far".
            int valid = 0;
            for(int i = 0; i < predictions->total_elements; i++){
                if(targets->data[i] > 0.0f) valid++;
            }
            float denom = (valid > 0) ? (float)valid : 1.0f;
            float l_squared = 0.0f;
            for(int i = 0; i < predictions->total_elements; i++){
                if(targets->data[i] > 0.0f){
                    float diff = predictions->data[i] - targets->data[i];
                    l_squared += diff * diff;
                    loss_gradient_dest->data[i] = (2.0f * diff) / denom;
                }else{
                    loss_gradient_dest->data[i] = 0.0f;
                }
            }
            avg_loss = l_squared / denom;
            break;
        }

        case LOSS_MIDAS:{
            avg_loss = midas_loss(predictions, targets, loss_gradient_dest);
            break;
        }

        case LOSS_CROSS_ENTROPY:{
            
            float l_sum = 0.0f;
            for(int i = 0; i < predictions->total_elements; i++){
                float pred_val = predictions->data[i] < 1e-15f ? 1e-15f: predictions->data[i];
                l_sum += (targets->data[i] * logf(pred_val));
                loss_gradient_dest->data[i] = -(predictions->data[i] - targets->data[i]) / (float)predictions->shape[0];
            }
            avg_loss = -(l_sum / (float)predictions->shape[0]);
            break;
        }    


    }

    net->current_loss = avg_loss;
    return avg_loss;    
}



void Network_free(Network* net){
    for(int i = 0; i < net->num_layers; i++){
        if(net->layers[i].layer_data){
            Layer* layer = (Layer*)net->layers[i].layer_data;
            Layer_free(layer);
        }
        
        if(net->Layer_outputs[i]){
            Tensor_free(net->Layer_outputs[i]);
        }
        if(net->Layer_gradients[i]){
            Tensor_free(net->Layer_gradients[i]);
        }
    }

    if(net->skip_grad_accum){
        for(int k = 0; k < net->skip_grad_accum_count; k++) Tensor_free(net->skip_grad_accum[k]);
        free(net->skip_grad_accum);
    }

    if(net->layers) free(net->layers);
    if(net->Layer_gradients) free(net->Layer_gradients);
    if(net->Layer_outputs) free(net->Layer_outputs);

    printf("\t[network free] freed network\n");

    free(net);
}




