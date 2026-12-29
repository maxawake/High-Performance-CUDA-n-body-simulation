#ifndef IMGUI_PANEL_H
#define IMGUI_PANEL_H

#include <SDL2/SDL.h>
#include "../cuda/parameters.cuh"
#include "sdl_camera.h"

// Initialize ImGui with SDL2 + SDL_Renderer backend
bool imgui_init(SDL_Window* window, SDL_Renderer* renderer);

// Shutdown ImGui
void imgui_shutdown();

// Begin a new ImGui frame
void imgui_new_frame();

// Renders every control
bool imgui_render_control_panel(SimulationParameters& params, int step, float time_elapsed,
                                Camera& camera, ColorMode& colorMode,
                                double force_sum, double temperature);

// Finalize and present ImGui draw data
void imgui_render(SDL_Renderer* renderer);

// Forward SDL events to ImGui. Returns true if ImGui wants to capture the event.
bool imgui_process_event(const SDL_Event* event);

#endif // IMGUI_PANEL_H
