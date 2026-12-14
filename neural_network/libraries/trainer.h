#ifndef TRAINER_H
#define TRAINER_H

#include "network.h"
#include "dataset.h"

typedef enum {
    OPTIMIZER_SGD = 0,   // default, plain gradient descent
    OPTIMIZER_ADAM
} OptimizerType;

typedef struct{
    float learning_rate;
    int batch_size;
    int max_epochs;
    int early_stop;
    float early_stop_delta;
    float training_ratio;
    LossType losstype;
    int classification_axis;
    const char* save_location;
    int save_frequency;

    //added to account for convolutions
    int input_height;
    int input_width;
    int stride;
    int padding;
    int pool_size;

    OptimizerType optimizer;  // OPTIMIZER_SGD (default) or OPTIMIZER_ADAM
    int max_samples;          // 0 = use every sample in the dataset file
    int augment_flip;         // 1 = randomly mirror training images (and their depth) left/right

}Hyperparameters;

typedef struct{
    int current_epoch;
    float best_validation_loss;
    int unchanged_counter;
}Progress;

//assumes that the network has already been made along with the data
//void Trainer_train(Network* net, Dataset* data, Hyperparameters* params, Progress* state);
//batch version 
void Trainer_train(Network* net, const char* dataset_path, Hyperparameters* params, Progress* progress, int last_dataset_point, int verbose);

void Trainer_save_model(Network* net, Hyperparameters* params, Progress* progress);

void Trainer_load_model(Network* net, Hyperparameters* params, Progress* progress);

//assumes data is already split from the training data
float Trainer_evaluate(Network* net, char* dataset_path, int val_start_sample, int val_samples, Hyperparameters params);

#endif
