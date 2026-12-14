#ifndef LAYER_H
#define LAYER_H

#include "tensor.h"



typedef enum {
    ACTIVATION_NONE,
    ACTIVATION_RELU,
    ACTIVATION_LEAKY_RELU,
    ACTIVATION_SIGMOID,
    ACTIVATION_SOFTMAX
} ActivationType;

typedef struct { 
    int input_dim;
    int output_dim;

    ActivationType activation;


    //varibles for convolution and pooling
    int kernel_size;
    int stride;
    int padding;
    int output_channels;
    int pool_size;

    int scale_factor;



    struct Layer* skip_source_layer;
 
    Tensor* weights;           // Shape: [input_dim, output_dim] (Contiguous for X * W)
    Tensor* biases;            // Shape: [output_dim] (1D Tensor for easy broadcasting)

   
    Tensor* inputs_cache;      // Caches incoming 'X' (Shape: [batch_size, input_dim])
    Tensor* z_cache;           // Caches raw linear output: Z = X*W + b (Shape: [batch_size, output_dim])
    Tensor* a_cache;           // Caches activated output: A = activation(Z) (Shape: [batch_size, output_dim])

    Tensor* x_cache;            // this is for convolution

    Tensor* d_weights;         // Gradient of loss w.r.t weights (Shape: [input_dim, output_dim])
    Tensor* d_biases;          // Gradient of loss w.r.t biases (Shape: [output_dim])
                               //
    Tensor* pooling_indices;   // keeping track of pooling locations

    // Adam optimiser state (allocated on the first Layer_update_adam call)
    Tensor* adam_m_w;
    Tensor* adam_v_w;
    Tensor* adam_m_b;
    Tensor* adam_v_b;

} Layer;


void img2col(const Tensor* input, int batch_idx, int channels, int height, int width, int kernel_size, int stride, int padding, Tensor* output);

void col2img(const Tensor* input, int batch_idx, int channels, int height, int width, int kernel_size, int stride, int padding, Tensor* output);


Layer* Layer_make_dense(int input_dim, int output_dim, ActivationType activation, int verbose);

Layer* Layer_make_convolution(int in_channels, int out_channels, int in_height, int in_width, int kernel_size, int stride, int padding, ActivationType activation, int verbose);

Layer* Layer_make_pooling(int in_channels, int in_height, int in_width, int pool_size, int stride, int verbose);

void Layer_free(Layer* self);

void DenseLayer_forward(Layer* layer, const Tensor* inputs, Tensor* outputs, int verbose);

void DenseLayer_backward(Layer* layer, const Tensor* grad_output, Tensor* grad_input, int verbose);

void Layer_update(Layer* layer, float learning_rate);

// Adam update. step is the 1-based optimiser step count (used for bias correction).
void Layer_update_adam(Layer* layer, float learning_rate, int step);

void Layer_upsample();

void ConvolutionLayer_forward(Layer* layer, const Tensor* input, Tensor* output, int verbose);

void ConvolutionLayer_backward(Layer* layer, const Tensor* output_gradient, Tensor* input_gradient, int verbose);


void PoolingLayer_forward(Layer* layer, const Tensor* input, Tensor* output);


void PoolingLayer_backward(Layer* layer, const Tensor* output_gradient, Tensor* input_gradient);


void Layer_forward_add(Tensor* inputA, Tensor* inputB, Tensor* output);

void Layer_forward_upsample(const Tensor* input, Tensor* output, int scale_factor); 

void Layer_backward_upsample(const Tensor* output_gradient, Tensor* input_gradient, int scale_factor);

#endif 
