#include "sdl_camera.h"
#include "imgui_panel.h"
#include "imgui.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>

static std::array<Uint8, 3> hsvToRgb(double h, double s, double v) {
    const double c = v * s;
    const double x = c * (1.0 - std::fabs(std::fmod(h / 60.0, 2.0) - 1.0));
    const double m = v - c;
    double r1 = 0.0, g1 = 0.0, b1 = 0.0;
    if (h < 60.0)       { r1 = c; g1 = x; b1 = 0.0; }
    else if (h < 120.0) { r1 = x; g1 = c; b1 = 0.0; }
    else if (h < 180.0) { r1 = 0.0; g1 = c; b1 = x; }
    else if (h < 240.0) { r1 = 0.0; g1 = x; b1 = c; }
    else if (h < 300.0) { r1 = x; g1 = 0.0; b1 = c; }
    else                { r1 = c; g1 = 0.0; b1 = x; }
    return {
        static_cast<Uint8>((r1 + m) * 255.0),
        static_cast<Uint8>((g1 + m) * 255.0),
        static_cast<Uint8>((b1 + m) * 255.0)
    };
}

// The trap potential is axis-aligned, so the ion cloud forms an ellipsoid
// whose principal axes are simply x, y, z. The RMS extent along each axis
// estimates that ellipsoid's semi-axis length.
static std::array<double, 3> computeEllipsoidAxisScale(const Particle& h_particle, size_t num_particles) {
    if (num_particles == 0) return {1.0, 1.0, 1.0};
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < num_particles; ++i) {
        sx += h_particle.x[i] * h_particle.x[i];
        sy += h_particle.y[i] * h_particle.y[i];
        sz += h_particle.z[i] * h_particle.z[i];
    }
    const double n = static_cast<double>(num_particles);
    const double eps = 1e-12; // guard against a degenerate (flat) axis
    return {
        std::max(std::sqrt(sx / n), eps),
        std::max(std::sqrt(sy / n), eps),
        std::max(std::sqrt(sz / n), eps)
    };
}

static std::array<double, 3> rotateForView(double x, double y, double z, const Camera& camera) {
    const double cy = std::cos(camera.yaw);
    const double sy = std::sin(camera.yaw);
    const double cp = std::cos(camera.pitch);
    const double sp = std::sin(camera.pitch);

    const double x1 = cy * x + sy * z;
    const double z1 = -sy * x + cy * z;
    const double y2 = cp * y - sp * z1;
    const double z2 = sp * y + cp * z1;

    return {x1, y2, z2};
}

static void drawFilledCircle(SDL_Renderer* renderer, int cx, int cy, int radius) {
    for (int dy = -radius; dy <= radius; ++dy) {
        const int dx = static_cast<int>(std::sqrt(static_cast<double>(radius * radius - dy * dy)));
        SDL_RenderDrawLine(renderer, cx - dx, cy + dy, cx + dx, cy + dy);
    }
}

void render_ions(SDL_Renderer* renderer, const Particle& h_particle, size_t num_particles,
                  const Camera& camera, ColorMode colorMode, int width, int height) {
    struct ProjectedIon {
        double depth;
        int x;
        int y;
        std::array<Uint8, 3> color;
    };

    std::vector<ProjectedIon> projected;
    projected.reserve(num_particles);

    const int centerX = width / 2;
    const int centerY = height / 2;

    // Distance is measured after dividing each axis by the cloud's ellipsoid
    // semi-axis, i.e. in the space where the ellipsoid has been mapped to a
    // sphere - so color reflects position within the crystal's actual shape
    // instead of being skewed by trap anisotropy. Ions are still plotted at
    // their real (un-transformed) positions.
    const std::array<double, 3> axisScale = computeEllipsoidAxisScale(h_particle, num_particles);
    std::vector<double> sphericalRadius(num_particles);
    double maxSphericalRadius = 0.0;
    for (size_t i = 0; i < num_particles; ++i) {
        const double nx = h_particle.x[i] / axisScale[0];
        const double ny = h_particle.y[i] / axisScale[1];
        const double nz = h_particle.z[i] / axisScale[2];
        sphericalRadius[i] = std::sqrt(nx * nx + ny * ny + nz * nz);
        maxSphericalRadius = std::max(maxSphericalRadius, sphericalRadius[i]);
    }

    const std::array<Uint8, 3> uniformColor = {55, 90, 140};

    for (size_t i = 0; i < num_particles; ++i) {
        const auto view = rotateForView(h_particle.x[i], h_particle.y[i], h_particle.z[i], camera);

        std::array<Uint8, 3> color = uniformColor;
        if (colorMode == ColorMode::EllipsoidDistance) {
            const double t = maxSphericalRadius > 0.0 ? (sphericalRadius[i] / maxSphericalRadius) : 0.0;
            color = hsvToRgb(240.0 * (1.0 - t), 0.85, 0.95);
        }

        projected.push_back({
            view[2],
            centerX + static_cast<int>(camera.zoom * view[0]),
            centerY - static_cast<int>(camera.zoom * view[1]),
            color
        });
    }

    std::sort(projected.begin(), projected.end(), [](const ProjectedIon& a, const ProjectedIon& b) {
        return a.depth < b.depth;
    });

    for (const ProjectedIon& ion : projected) {
        SDL_SetRenderDrawColor(renderer, ion.color[0], ion.color[1], ion.color[2], 255);
        drawFilledCircle(renderer, ion.x, ion.y, static_cast<int>(camera.pointRadius));
    }
}

// Initialize SDL
bool initialize_sdl(SDL_Window **window, SDL_Renderer **renderer, SDL_Texture **texture, 
                    int sim_width, int sim_height, int window_width, int window_height) {
    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        std::cerr << "Failed to initialize SDL: " << SDL_GetError() << std::endl;
        return false;
    }

    // Use linear filtering so the (low-res) simulation texture stretches
    // smoothly to the real window size instead of looking blocky.
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");

    *window = SDL_CreateWindow("Dynamic Scaling Electromagnetic Simulation", 
                               SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                               window_width, window_height, SDL_WINDOW_RESIZABLE | SDL_WINDOW_SHOWN);
    if (!*window) {
        std::cerr << "Failed to create SDL window: " << SDL_GetError() << std::endl;
        return false;
    }

    *renderer = SDL_CreateRenderer(*window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!*renderer) {
        std::cerr << "Failed to create SDL renderer: " << SDL_GetError() << std::endl;
        return false;
    }

    // Intentionally NOT using SDL_RenderSetLogicalSize here: it would scale
    // everything drawn through the renderer (including ImGui) down to the
    // low simulation resolution and then letterbox/stretch it back up,
    // which made the ImGui panel blurry and caused black-bar glitches when
    // resizing the window. Instead we keep the renderer at native window
    // resolution.

    *texture = SDL_CreateTexture(*renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, 
                                 sim_width, sim_height);
    if (!*texture) {
        std::cerr << "Failed to create SDL texture: " << SDL_GetError() << std::endl;
        return false;
    }

    return true;
}

void handleInput(bool& running) {
    // Process SDL events (keyboard, mouse, and quit). Camera is now driven
    // entirely by the ImGui panel sliders, so no keyboard/mouse handling is
    // needed here beyond forwarding events to ImGui.
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        imgui_process_event(&event);

        if (event.type == SDL_QUIT) {
            running = false;
        }
    }
}

