// Numerical gradient check for the conv / pooling / upsample stack.
//
// Compares the analytic weight gradients from Network_backward with central
// finite differences of the loss. This is what caught col2img zeroing the whole
// batch gradient (only the last sample of each batch reached earlier layers).
//
// Build & run (from neural_network/tests):
//   gcc -O0 -g -I../libraries test_gradcheck.c ../libraries/layer.c ../libraries/network.c \
//       ../libraries/dataset.c ../libraries/tensor.c ../libraries/activation.c -lm -o test_gradcheck
//   ./test_gradcheck
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "network.h"
#include "layer.h"

static float loss_of(Network* n, Tensor* x, Tensor* y, Tensor* g) {
    Tensor* p = Network_forward(n, x, 0);
    return Network_compute_loss(n, p, y, LOSS_MSE, g);
}

// mode 0: conv -> conv
// mode 1: conv -> pool -> conv
// mode 2: conv -> upsample -> conv
// mode 3: conv -> conv(relu) -> conv
// mode 4: conv -> pool -> conv -> upsample -> add(skip from layer 0) -> conv   (U-Net skip)
static int check(int mode) {
    srand(3);
    const int B = 2, H = 8, W = 8, C = 2;
    const double eps = 1e-2;

    Network* n = Network_make();
    Layer* first = Layer_make_convolution(1, C, H, W, 3, 1, 1, ACTIVATION_NONE, 0);
    Network_add_convolution(n, first, H, W, 0);

    int h = H, w = W;
    if (mode == 1) { Layer* p = Layer_make_pooling(C, H, W, 2, 2, 0); Network_add_pooling(n, p, 0); h /= 2; w /= 2; }
    if (mode == 2) { Network_add_upsample(n, 2, 0); h *= 2; w *= 2; }
    if (mode == 3) { Layer* m = Layer_make_convolution(C, C, H, W, 3, 1, 1, ACTIVATION_RELU, 0); Network_add_convolution(n, m, H, W, 0); }
    if (mode == 4) {
        Layer* p = Layer_make_pooling(C, H, W, 2, 2, 0); Network_add_pooling(n, p, 0);
        Layer* m = Layer_make_convolution(C, C, H / 2, W / 2, 3, 1, 1, ACTIVATION_RELU, 0); Network_add_convolution(n, m, H / 2, W / 2, 0);
        Network_add_upsample(n, 2, 0);
        Network_add_addition(n, 0, 0);
    }

    Layer* last = Layer_make_convolution(C, 1, h, w, 3, 1, 1, ACTIVATION_NONE, 0);
    Network_add_convolution(n, last, h, w, 0);

    int xs[4] = {B, 1, H, W}, ys[4] = {B, 1, h, w};
    Tensor* x = Tensor_make(4, xs);
    Tensor* y = Tensor_make(4, ys);
    Tensor* g = Tensor_make(4, ys);
    Tensor* gi = Tensor_make(4, xs);
    for (int i = 0; i < x->total_elements; i++) x->data[i] = rand() / (float)RAND_MAX;
    for (int i = 0; i < y->total_elements; i++) y->data[i] = rand() / (float)RAND_MAX;

    loss_of(n, x, y, g);
    Network_backward(n, g, gi, 0);

    double worst = 0.0;
    for (int i = 0; i < first->weights->total_elements; i++) {
        float analytic = first->d_weights->data[i];
        float orig = first->weights->data[i];
        first->weights->data[i] = orig + (float)eps; double lp = loss_of(n, x, y, g);
        first->weights->data[i] = orig - (float)eps; double lm = loss_of(n, x, y, g);
        first->weights->data[i] = orig;
        double numeric = (lp - lm) / (2.0 * eps);
        double rel = fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-6);
        if (rel > worst) worst = rel;
    }

    int ok = worst < 0.01;
    printf("mode %d: first-layer weight gradient max relative error %.5f -> %s\n", mode, worst, ok ? "PASS" : "FAIL");

    Tensor_free(x); Tensor_free(y); Tensor_free(g); Tensor_free(gi);
    Network_free(n);
    return ok;
}

// Gradient of LOSS_MIDAS with respect to the predictions.
static int check_midas_loss(void) {
    srand(7);
    const int B = 2, H = 6, W = 7;
    int sh[4] = {B, 1, H, W};
    Tensor* p = Tensor_make(4, sh);
    Tensor* y = Tensor_make(4, sh);
    Tensor* g = Tensor_make(4, sh);
    Tensor* scratch = Tensor_make(4, sh);
    for (int i = 0; i < p->total_elements; i++) {
        p->data[i] = rand() / (float)RAND_MAX;
        y->data[i] = (rand() % 5 == 0) ? 0.0f : 0.2f + rand() / (float)RAND_MAX; // some missing depth
    }
    Network* n = Network_make();
    Network_compute_loss(n, p, y, LOSS_MIDAS, g);
    const double eps = 1e-3;
    double worst = 0.0;
    for (int i = 0; i < p->total_elements; i++) {
        float orig = p->data[i];
        p->data[i] = orig + (float)eps; double lp = Network_compute_loss(n, p, y, LOSS_MIDAS, scratch);
        p->data[i] = orig - (float)eps; double lm = Network_compute_loss(n, p, y, LOSS_MIDAS, scratch);
        p->data[i] = orig;
        double numeric = (lp - lm) / (2.0 * eps);
        // The loss is accumulated in float, so finite differences are only good to
        // ~1e-5; the 1e-3 floor stops near-zero gradients from dominating.
        double err = fabs(numeric - g->data[i]) / (fabs(numeric) + fabs(g->data[i]) + 1e-3);
        if (err > worst) worst = err;
    }
    int ok = worst < 0.02;
    printf("LOSS_MIDAS: gradient max relative error %.5f -> %s\n", worst, ok ? "PASS" : "FAIL");
    Tensor_free(p); Tensor_free(y); Tensor_free(g); Tensor_free(scratch);
    Network_free(n);
    return ok;
}

int main(void) {
    int all_ok = 1;
    for (int mode = 0; mode < 5; mode++) all_ok &= check(mode);
    all_ok &= check_midas_loss();
    printf(all_ok ? "ALL GRADIENT CHECKS PASSED\n" : "GRADIENT CHECK FAILURES\n");
    return all_ok ? 0 : 1;
}
