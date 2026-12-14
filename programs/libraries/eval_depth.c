// Evaluate a depth model on the held-out test set built by build_shards.py --test.
//
//   ./eval_depth [model.nn] [test_set.bin] [--dump DIR]
//
// Reports, per dataset (NYU / DIODE / vKITTI, in the order build_shards.py writes them):
//   metric  AbsRel, delta<1.25   - raw predictions as metres (what the SLAM projection uses)
//   aligned AbsRel, delta<1.25   - after a per-image scale+shift fit in inverse depth,
//                                  the standard MiDaS-style relative-depth score
// Depths beyond 80 m (vKITTI sky = 655 m) are excluded from the scores.
// With --dump DIR, writes DIR/test_XXX.bin = [pred | rgb(3 planes) | target] floats.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "../../neural_network/libraries/trainer.h"
#include "../../neural_network/libraries/dataset.h"

// Sample counts per dataset in the test set (see build_shards.py: NYU_TEST, DIODE 10%, VKITTI_TEST).
static const char* GROUP_NAMES[3] = {"NYU (indoor)", "DIODE (in+outdoor)", "vKITTI (driving)"};
static const int GROUP_SIZES[3] = {145, 77, 150};

#define MAX_EVAL_DEPTH 80.0f

typedef struct { double absrel, d1, a_absrel, a_d1; int n; } Stats;

static void score(const float* pred_inv, const float* gt_inv, int hw, Stats* st) {
    // scale/shift fit in inverse depth over valid pixels
    double sp = 0, sy = 0; int n = 0;
    for (int i = 0; i < hw; i++) if (gt_inv[i] > 1.0f / MAX_EVAL_DEPTH) { sp += pred_inv[i]; sy += gt_inv[i]; n++; }
    if (n < 10) return;
    double mp = sp / n, my = sy / n, sxx = 0, sxy = 0;
    for (int i = 0; i < hw; i++) if (gt_inv[i] > 1.0f / MAX_EVAL_DEPTH) {
        double dp = pred_inv[i] - mp; sxx += dp * dp; sxy += dp * (gt_inv[i] - my);
    }
    double s = sxx > 1e-12 ? sxy / sxx : 1.0, t = my - s * mp;

    double absrel = 0, d1 = 0, a_absrel = 0, a_d1 = 0;
    for (int i = 0; i < hw; i++) {
        if (gt_inv[i] <= 1.0f / MAX_EVAL_DEPTH) continue;
        double g = 1.0 / gt_inv[i];
        double p = 1.0 / fmax(pred_inv[i], 1.0 / 1000.0);
        double a = 1.0 / fmax(s * pred_inv[i] + t, 1.0 / 1000.0);
        absrel += fabs(p - g) / g;
        d1 += fmax(p / g, g / p) < 1.25;
        a_absrel += fabs(a - g) / g;
        a_d1 += fmax(a / g, g / a) < 1.25;
    }
    st->absrel += absrel / n; st->d1 += d1 / n;
    st->a_absrel += a_absrel / n; st->a_d1 += a_d1 / n;
    st->n++;
}

int main(int argc, char* argv[]) {
    const char* model_path = "models/nyu_distance_model.nn";
    const char* data_path = "../../Python_files/filtered_data/depth_test_set.bin";
    const char* dump_dir = NULL;
    int pos = 0;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump_dir = argv[++a];
        else if (pos == 0) { model_path = argv[a]; pos++; }
        else { data_path = argv[a]; pos++; }
    }

    FILE* f = fopen(data_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", data_path); return 1; }
    uint32_t hdr[5];
    if (fread(hdr, 4, 5, f) != 5) { fprintf(stderr, "bad header\n"); return 1; }
    int N = (int)flip_endian(hdr[1]), C = (int)flip_endian(hdr[2]);
    int H = (int)flip_endian(hdr[3]), W = (int)flip_endian(hdr[4]);
    int HW = H * W;

    Hyperparameters params = {
        .batch_size = 1, .save_location = model_path,
        .input_height = H, .input_width = W, .stride = 1, .padding = 1, .pool_size = 2
    };
    Network* net = Network_make();
    Trainer_load_model(net, &params, NULL);
    if (net->num_layers == 0) { fprintf(stderr, "could not load %s\n", model_path); return 1; }

    int xs[4] = {1, C, H, W};
    Tensor* x = Tensor_make(4, xs);
    float* y = malloc(HW * sizeof(float));

    Stats groups[3] = {{0}}, all = {0};
    for (int s = 0; s < N; s++) {
        fseek(f, 20 + (long)s * C * HW * 4, SEEK_SET);
        if (fread(x->data, 4, (size_t)C * HW, f) != (size_t)C * HW) break;
        fseek(f, 20 + (long)N * C * HW * 4 + (long)s * HW * 4, SEEK_SET);
        if (fread(y, 4, HW, f) != (size_t)HW) break;

        Tensor* out = Network_forward(net, x, 0);

        int g = (s < GROUP_SIZES[0]) ? 0 : (s < GROUP_SIZES[0] + GROUP_SIZES[1]) ? 1 : 2;
        score(out->data, y, HW, &groups[g]);
        score(out->data, y, HW, &all);

        if (dump_dir) {
            char path[512];
            snprintf(path, sizeof(path), "%s/test_%03d.bin", dump_dir, s);
            FILE* d = fopen(path, "wb");
            if (d) { fwrite(out->data, 4, HW, d); fwrite(x->data, 4, (size_t)C * HW, d); fwrite(y, 4, HW, d); fclose(d); }
        }
    }
    fclose(f);

    printf("\n%-20s %6s | %14s %10s | %14s %10s\n", "dataset", "frames", "metric AbsRel", "delta<1.25", "aligned AbsRel", "delta<1.25");
    for (int g = 0; g < 3; g++) {
        Stats* st = &groups[g];
        if (!st->n) continue;
        printf("%-20s %6d | %14.3f %10.3f | %14.3f %10.3f\n", GROUP_NAMES[g], st->n,
               st->absrel / st->n, st->d1 / st->n, st->a_absrel / st->n, st->a_d1 / st->n);
    }
    printf("%-20s %6d | %14.3f %10.3f | %14.3f %10.3f\n", "ALL", all.n,
           all.absrel / all.n, all.d1 / all.n, all.a_absrel / all.n, all.a_d1 / all.n);

    Tensor_free(x);
    free(y);
    Network_free(net);
    return 0;
}
