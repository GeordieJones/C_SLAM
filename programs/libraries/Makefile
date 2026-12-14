CC = gcc

# Optimization flags and include headers search paths
# ADDED: -finstrument-functions to instrument the pipeline + metrics include path
CFLAGS = -O3 -Wall -Wextra -finstrument-functions \
         -I. \
         -I../../neural_network/libraries \
         -I../../computer_vision/libraries \
         -I../../metrics/libraries

# -g only: a trailing -O2 here used to override the -O3 above.
CFLAGS += -g
CFLAGS += -no-pie
# OpenMP parallelises the matrix multiplies (timer.c only records the main thread).
CFLAGS += -fopenmp

# Linker flags including Math library and structural FFmpeg codec suites
LDFLAGS = -lm -lavcodec -lavformat -lavutil -lswscale

# Core Computer Vision components requested from the CV repository
SRC_CV = ../../computer_vision/libraries/auto_labeler.c \
         ../../computer_vision/libraries/image_decoders.c \
         ../../computer_vision/libraries/raycasting.c \
         ../../computer_vision/libraries/scene_graph.c \
         ../../computer_vision/libraries/slam_math.c \
         ../../computer_vision/libraries/point_cloud.c

# Core Neural Network layers
SRC_NN = ../../neural_network/libraries/trainer.c \
         ../../neural_network/libraries/layer.c \
         ../../neural_network/libraries/network.c \
         ../../neural_network/libraries/dataset.c \
         ../../neural_network/libraries/tensor.c \
         ../../neural_network/libraries/activation.c

SRC_METRICS = ../../metrics/libraries/image_handler.c

# Your execution engine files
SRC_PIPELINE = distance_detection_run.c pipelines.c

# Consolidated dependency list containing all actual implementation files
SRC_COMMON = $(SRC_PIPELINE) $(SRC_CV) $(SRC_NN) $(SRC_METRICS)

TARGET = run_slam

all: $(TARGET)

$(TARGET): $(SRC_COMMON) ../../metrics/libraries/timer.c
	# 1. Compile the timer explicitly WITHOUT self-instrumentation hooks
	$(CC) $(CFLAGS) -fno-instrument-functions -c ../../metrics/libraries/timer.c -o timer.o
	
	# 2. Compile everything else WITH instrumentation and link against timer.o + FFmpeg
	$(CC) $(CFLAGS) $(SRC_COMMON) timer.o $(LDFLAGS) -o $(TARGET)

# Depth model training (NYU, 120x160). Usage: ./train_distance [epochs]
SRC_TRAIN = distance_detection_train.c pipelines.c $(SRC_CV) $(SRC_NN) $(SRC_METRICS)
train_distance: $(SRC_TRAIN) ../../metrics/libraries/timer.c
	$(CC) $(CFLAGS) -fno-instrument-functions -c ../../metrics/libraries/timer.c -o timer.o
	$(CC) $(CFLAGS) $(SRC_TRAIN) timer.o -lm -o train_distance

# Single-image depth test. Usage: ./img_run test.jpeg [heatmap.ppm]
SRC_IMG = img_testing.c pipelines.c $(SRC_CV) $(SRC_NN) $(SRC_METRICS)
img_run: $(SRC_IMG) ../../metrics/libraries/timer.c
	$(CC) $(CFLAGS) -fno-instrument-functions -c ../../metrics/libraries/timer.c -o timer.o
	$(CC) $(CFLAGS) $(SRC_IMG) timer.o -lm -o img_run

# Single-image heatmap only. Usage: ./test_run test.jpeg
SRC_TEST = test_run.c pipelines.c $(SRC_CV) $(SRC_NN) $(SRC_METRICS)
test_run: $(SRC_TEST) ../../metrics/libraries/timer.c
	$(CC) $(CFLAGS) -fno-instrument-functions -c ../../metrics/libraries/timer.c -o timer.o
	$(CC) $(CFLAGS) $(SRC_TEST) timer.o -lm -o test_run

# Test-set metrics. Usage: ./eval_depth [model.nn] [test_set.bin] [--dump DIR]
SRC_EVAL = eval_depth.c $(SRC_NN)
eval_depth: $(SRC_EVAL) ../../metrics/libraries/timer.c
	$(CC) $(CFLAGS) -fno-instrument-functions -c ../../metrics/libraries/timer.c -o timer.o
	$(CC) $(CFLAGS) $(SRC_EVAL) timer.o -lm -o eval_depth

.PHONY: all clean
clean:
	rm -f $(TARGET) train_distance img_run test_run eval_depth *.o









# this needs to be run instead of ./run_slam
# ffmpeg -i your_video.mp4 -f rawvideo -pix_fmt rgb24 -s 640x480 - | ./run_slam
