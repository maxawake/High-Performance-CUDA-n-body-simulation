CXX := g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra

TARGET := ion_mcmc

IMGUI_DIR := /home/max/Repos/nbody-simulation-cuda/vendor/imgui
IMGUI_BACKENDS := $(IMGUI_DIR)/backends

SOURCES := \
	main.cpp \
	$(IMGUI_DIR)/imgui.cpp \
	$(IMGUI_DIR)/imgui_draw.cpp \
	$(IMGUI_DIR)/imgui_tables.cpp \
	$(IMGUI_DIR)/imgui_widgets.cpp \
	$(IMGUI_BACKENDS)/imgui_impl_sdl2.cpp \
	$(IMGUI_BACKENDS)/imgui_impl_sdlrenderer2.cpp

INCLUDES := \
	-I$(IMGUI_DIR) \
	-I$(IMGUI_BACKENDS) \
	$(shell sdl2-config --cflags)

LIBS := $(shell sdl2-config --libs)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(SOURCES) $(LIBS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
