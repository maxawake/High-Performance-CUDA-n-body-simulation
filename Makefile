# Detect host
HOSTNAME ?= unknown

$(info [Make] Hostname: $(HOSTNAME))
ifeq ($(HOSTNAME), max-pc)
    $(info [Make] Using NVIDIA 4070ti configuration)
else
    $(info [Make] Using NVIDIA A100 configuration)
endif

# Directories
CUDA_ROOT     := $(or $(CUDA_HOME),/opt/cuda)
NVCC          := nvcc
CXX           := g++
BIN_DIR       := ./bin
SRC_DIR       := ./src
LIB_DIR       := ./lib
INC_DIR       := ./src/inc/cpp
HEADERS       := $(wildcard $(SRC_DIR)/inc/cuda/*.cuh $(INC_DIR)/*.h)

# Ensure output dirs exist
$(shell mkdir -p $(BIN_DIR))
$(shell mkdir -p $(LIB_DIR))

# === Default settings (A100 configuration) ===
INC  := -I$(INC_DIR) -I. -I$(CUDA_ROOT)/include
LIB  := -L$(CUDA_ROOT)/lib64 -L/opt/hlrs/non-spack/rev-009_2022-09-01/mpi/openmpi/4.1.4-gcc-10.2.0/lib -lhdf5 -lmpi -lstdc++ -lyaml-cpp
OBJS := $(LIB_DIR)/hdf5_helper.o
TARGETS := $(BIN_DIR)/nbody
ARCH := sm_80
FLAGS := -Xptxas=-v -Xptxas=-dlcm=ca -maxrregcount=128

# === Override if on max-pc (4070ti configuration) ===
ifeq ($(HOSTNAME), max-pc)
    IMGUI_DIR := ./vendor/imgui
    INC  := -I$(INC_DIR) -I. -I$(CUDA_ROOT)/include -I/usr/include/SDL2 -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends
    LIB  := -L$(CUDA_ROOT)/lib64 -lhdf5 -lGL -lGLU -lglfw -lGLEW -lcudart -lcuda -lstdc++ -lSDL2 -lyaml-cpp
    OBJS := $(LIB_DIR)/hdf5_helper.o $(LIB_DIR)/sdl_camera.o $(LIB_DIR)/imgui_panel.o \
             $(LIB_DIR)/imgui.o $(LIB_DIR)/imgui_draw.o $(LIB_DIR)/imgui_tables.o \
             $(LIB_DIR)/imgui_widgets.o $(LIB_DIR)/imgui_impl_sdl2.o $(LIB_DIR)/imgui_impl_sdlrenderer2.o
    TARGETS := $(BIN_DIR)/main# $(BIN_DIR)/sdl
    ARCH := sm_89
endif

# === Build everything ===
.PHONY: build clean rebuild

build: $(TARGETS)

# === Clean all outputs ===
clean:
	rm -f $(BIN_DIR)/* $(LIB_DIR)/*

rebuild: clean build

# === Object build rules ===
$(LIB_DIR)/hdf5_helper.o: $(INC_DIR)/hdf5_helper.cpp $(HEADERS)
	$(CXX) -c -o $@ $< $(INC) $(LIB) -Wall -Wextra

ifeq ($(HOSTNAME), max-pc)
$(LIB_DIR)/sdl_camera.o: $(INC_DIR)/sdl_camera.cpp $(HEADERS)
	$(CXX) -c -o $@ $< $(INC) $(LIB) -Wall -Wextra

$(LIB_DIR)/imgui_panel.o: $(INC_DIR)/imgui_panel.cpp $(HEADERS)
	$(CXX) -c -o $@ $< $(INC) -Wall -Wextra

$(LIB_DIR)/imgui.o: $(IMGUI_DIR)/imgui.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall

$(LIB_DIR)/imgui_draw.o: $(IMGUI_DIR)/imgui_draw.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall

$(LIB_DIR)/imgui_tables.o: $(IMGUI_DIR)/imgui_tables.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall

$(LIB_DIR)/imgui_widgets.o: $(IMGUI_DIR)/imgui_widgets.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall

$(LIB_DIR)/imgui_impl_sdl2.o: $(IMGUI_DIR)/backends/imgui_impl_sdl2.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall

$(LIB_DIR)/imgui_impl_sdlrenderer2.o: $(IMGUI_DIR)/backends/imgui_impl_sdlrenderer2.cpp
	$(CXX) -c -o $@ $< $(INC) -Wall
endif

# === Binary build rules ===
$(BIN_DIR)/main: $(SRC_DIR)/main.cu $(OBJS) $(HEADERS)
	$(NVCC) -O3 --compiler-options "-O3 -Wall -Wextra" -o $@ $(filter %.cu %.o,$^) $(INC) $(LIB) -arch=$(ARCH) $(FLAGS)

# ifeq ($(HOSTNAME), max-pc)
# $(BIN_DIR)/main: $(SRC_DIR)/main.cu $(OBJS) $(HEADERS)
# 	$(NVCC) -O3 --compiler-options "-O3 -Wall -Wextra" -o $@ $(filter %.cu %.o,$^) $(INC) $(LIB) -arch=$(ARCH) $(FLAGS)
# endif

# Standalone timing harness, independent of SDL and HDF5.
$(BIN_DIR)/scaling: $(SRC_DIR)/scaling.cu $(wildcard $(SRC_DIR)/inc/cuda/*.cuh)
	$(NVCC) -O3 -arch=$(ARCH) $(FLAGS) -o $@ $< -lyaml-cpp -L$(CUDA_ROOT)/lib64/stubs -lcuda
