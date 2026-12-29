#ifndef SDL_CAMERA_H
#define SDL_CAMERA_H

#include <SDL2/SDL.h>
#include <iostream>
#include "../cuda/particle.cuh"

// Slider-controlled orthographic camera (yaw/pitch rotate the view, zoom is
// the pixels-per-unit-length scale). Replaces the old WASD/mouse-drag
// perspective camera - orientation and scale are driven entirely by the
// ImGui panel (see imgui_render_camera_controls) instead of SDL input.
struct Camera {
    float yaw = 0.65f;
    float pitch = 0.45f;
    float zoom = 1e7f;
    float pointRadius = 5.0f;
};

enum class ColorMode { Uniform, EllipsoidDistance };

// `sim_width`/`sim_height` is the internal simulation render resolution
// (kept low for performance). `window_width`/`window_height` is the actual
// initial OS window size (independent, can be much larger/high-DPI so that
// ImGui renders crisp).
bool initialize_sdl(SDL_Window **window, SDL_Renderer **renderer, SDL_Texture **texture, 
                    int sim_width, int sim_height, int window_width, int window_height);

// Pumps SDL events (quit + ImGui forwarding). Camera is no longer driven by
// keyboard/mouse, so no camera state is needed here.
void handleInput(bool& running);

// Draws every particle as a filled, depth-sorted circle using the
// slider-controlled orthographic camera. Optionally colors ions by their
// distance from the trap center, normalized by the cloud's ellipsoid
// semi-axes (see computeEllipsoidAxisScale in sdl_camera.cpp) so coloring
// reflects position within the crystal's actual (anisotropic) shape.
void render_ions(SDL_Renderer* renderer, const Particle& h_particle, size_t num_particles,
                  const Camera& camera, ColorMode colorMode, int width, int height);

#endif // SDL_CAMERA_H
