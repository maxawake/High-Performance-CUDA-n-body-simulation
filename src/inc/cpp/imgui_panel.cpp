#include "imgui_panel.h"
#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_sdlrenderer2.h"
#include <cmath>

bool imgui_init(SDL_Window* window, SDL_Renderer* renderer) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImFontConfig font_cfg;
    font_cfg.SizePixels = 18.0f;
    io.Fonts->AddFontDefault(&font_cfg);

    ImGui::StyleColorsDark();
    ImGui::GetStyle().ScaleAllSizes(1.3f);

    if (!ImGui_ImplSDL2_InitForSDLRenderer(window, renderer)) return false;
    if (!ImGui_ImplSDLRenderer2_Init(renderer)) return false;

    return true;
}

void imgui_shutdown() {
    ImGui_ImplSDLRenderer2_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();
}

void imgui_new_frame() {
    ImGui_ImplSDLRenderer2_NewFrame();
    ImGui_ImplSDL2_NewFrame();
    ImGui::NewFrame();
}

bool imgui_render_control_panel(SimulationParameters& params, int step, float time_elapsed,
                                Camera& camera, ColorMode& colorMode,
                                double force_sum, double temperature) {
    bool modified = false;

    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 440, 0), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430, ImGui::GetIO().DisplaySize.y), ImGuiCond_FirstUseEver);

    ImGui::Begin("Simulation Control");

    // Status info
    if (ImGui::CollapsingHeader("Status", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Step: %d / %d", step, params.STEPS);
        ImGui::Text("Sim Time: %.3e s", step * params.DT);
        ImGui::Text("Real Time: %.1f s", time_elapsed);
        ImGui::Text("Particles: %zu", params.NUM_PARTICLES);
        ImGui::Text("Force Sum: %.3e N", force_sum);
        ImGui::Text("Temperature: %.3e K", temperature);
        ImGui::Separator();
    }

    // Simulation parameters
    if (ImGui::CollapsingHeader("Time Integration", ImGuiTreeNodeFlags_DefaultOpen)) {
        float dt_ns = (float)(params.DT * 1e9);
        if (ImGui::SliderFloat("dt [ns]", &dt_ns, 0.001f, 100.0f, "%.3f")) {
            params.DT = (double)dt_ns * 1e-9;
            modified = true;
        }
        int steps = params.STEPS;
        if (ImGui::InputInt("Total Steps", &steps)) {
            if (steps > 0) { params.STEPS = steps; modified = true; }
        }
    }

    // Damping / cooling
    if (ImGui::CollapsingHeader("Damping / Cooling", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (params.FIRE_ENABLED) {
            ImGui::TextWrapped("FIRE is enabled; exponential damping is ignored.");
        }
        // Displayed and edited on a log scale since useful damping rates
        // span many orders of magnitude (0 = no damping).
        float damping = (float)params.DAMPING;
        bool damping_changed = false;
        damping_changed |= ImGui::InputFloat("Rate [1/s]", &damping, 0.0f, 0.0f, "%.4e");
        float log_damping = damping > 0.0f ? log10f(damping) : -1.0f;
        if (ImGui::SliderFloat("Rate (log10)", &log_damping, -1.0f, 15.0f, "1e%.2f 1/s")) {
            damping = powf(10.0f, log_damping);
            damping_changed = true;
        }
        if (damping_changed && damping >= 0.0f) {
            params.DAMPING = (double)damping;
            modified = true;
        }
    }

    // Output parameters
    if (ImGui::CollapsingHeader("Output")) {
        bool output = params.OUTPUT_PARTICLES;
        if (ImGui::Checkbox("Output Particles", &output)) {
            params.OUTPUT_PARTICLES = output;
            modified = true;
        }
        float every = (float)params.OUTPUT_EVERY;
        if (ImGui::InputFloat("Output Every [s]", &every, 0.0f, 0.0f, "%.3e")) {
            if (every > 0.0f) { params.OUTPUT_EVERY = (double)every; modified = true; }
        }
        float start = (float)params.OUTPUT_START;
        if (ImGui::InputFloat("Output Start [s]", &start, 0.0f, 0.0f, "%.3e")) {
            if (start >= 0.0f) { params.OUTPUT_START = (double)start; modified = true; }
        }
    }

    // Visualization / camera
    if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        modified |= ImGui::SliderFloat("Yaw", &camera.yaw, -3.14159f, 3.14159f);
        modified |= ImGui::SliderFloat("Pitch", &camera.pitch, -1.55f, 1.55f);

        // Zoom (pixels per meter) spans many orders of magnitude depending on
        // trap scale, so it's edited on a log scale like the damping rate above.
        float log_zoom = log10f(camera.zoom);
        if (ImGui::SliderFloat("Zoom (log10)", &log_zoom, 3.0f, 10.0f, "1e%.2f px/m")) {
            camera.zoom = powf(10.0f, log_zoom);
            modified = true;
        }
        modified |= ImGui::SliderFloat("Ion radius", &camera.pointRadius, 1.0f, 20.0f);

        const char* colorModeNames[] = {"Uniform", "Ellipsoid-normalized distance"};
        int colorModeIndex = static_cast<int>(colorMode);
        if (ImGui::Combo("Color by", &colorModeIndex, colorModeNames, IM_ARRAYSIZE(colorModeNames))) {
            colorMode = static_cast<ColorMode>(colorModeIndex);
            modified = true;
        }
    }

    if (modified) {
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.2f, 1.0f), "Parameters updated (live)");
    }

    ImGui::End();
    return modified;
}

void imgui_render(SDL_Renderer* renderer) {
    ImGui::Render();
    ImGui_ImplSDLRenderer2_RenderDrawData(ImGui::GetDrawData(), renderer);
}

bool imgui_process_event(const SDL_Event* event) {
    ImGui_ImplSDL2_ProcessEvent(event);
    ImGuiIO& io = ImGui::GetIO();
    // Return true if ImGui wants keyboard or mouse
    return io.WantCaptureMouse || io.WantCaptureKeyboard;
}
