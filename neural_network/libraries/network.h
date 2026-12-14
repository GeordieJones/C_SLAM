#ifndef NETWORK_H
#define NETWORK_H

#include "layer.h"
#include "tensor.h"

typedef enum {
    LAYER_DENSE,
    LAYER_CONVOLUTION,
    LAYER_POOLING,
    LAYER_ADD,
    LAYER_UPSAMPLE
} LayerType;

typedef struct {
    LayerType type;
    void* layer_data;
    int skip_source_idx;
} NetworkLayer;

typedef struct {

    int num_layers;
    NetworkLayer* layers;    
    Tensor** Layer_outputs; 
    Tensor** Layer_gradients; 

    // Skip-connection gradients waiting to be added to Layer_gradients[i]
    // (filled by LAYER_ADD in Network_backward). Allocated lazily.
    Tensor** skip_grad_accum;
    int skip_grad_accum_count;
 
    float current_loss;
} Network;

typedef enum {
    LOSS_MSE,
    LOSS_CROSS_ENTROPY,
    LOSS_MASKED_MSE,  // MSE over pixels whose target > 0 (missing depth is stored as 0)
    LOSS_MIDAS        // MiDaS-style: scale/shift-invariant MSE + multi-scale gradient matching
                      // + a metric MSE anchor so outputs stay in metric inverse depth (see network.c)
} LossType;


Network* Network_make();


void Network_add_dense(Network* net, Layer* dense_layer, int verbose);

void Network_add_convolution(Network* net, Layer* convolution_layer, int out_height, int out_width, int verbose);

void Network_add_pooling(Network* net, Layer* pooling_layer, int verbose);

void Network_add_addition(Network* net, int skip_source_idx, int verbose);

void Network_add_upsample(Network* net, int scale_factor, int verbose);


Tensor* Network_forward(Network* net, const Tensor* input, int verbose);


void Network_backward(Network* net, const Tensor* loss_gradient, Tensor* grad_input, int verbose);


void Network_update(Network* net, float learning_rate, int verbose);

// Adam variant of Network_update. step is the 1-based optimiser step count.
void Network_update_adam(Network* net, float learning_rate, int step);

float Network_compute_loss(Network* net, const Tensor* predictions, const Tensor* targets, LossType loss_type, Tensor* loss_gradient_dest);


void Network_add_addition(Network* net, int skip_source_idx, int verbose);


void Network_free(Network* net);

#endif
