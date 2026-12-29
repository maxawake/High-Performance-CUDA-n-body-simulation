#include <SDL.h>

#include "imgui.h"
#include "backends/imgui_impl_sdl2.h"
#include "backends/imgui_impl_sdlrenderer2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Parameters {
    int n = 32;
    double temperature = 0.05;
    double stepSize = 0.15;
    double kx = 1.0;
    double ky = 1.0;
    double kz = 0.25;
    double coulomb = 1.0;
    int movesPerFrame = 2000;
    double forceConvergenceThreshold = 1.0e-3; // sum|F_i| below which the crystal is considered at equilibrium
};

class IonMCMC {
public:
    explicit IonMCMC(std::uint64_t seed = std::random_device{}())
        : rng_(seed), uniform01_(0.0, 1.0) {}

    void reset(const Parameters& p) {
        ions_.assign(static_cast<std::size_t>(p.n), {});

        std::normal_distribution<double> normal(0.0, 1.0);
        const double scale = std::cbrt(std::max(1, p.n)) * 0.45;

        for (Vec3& r : ions_) {
            r = {scale * normal(rng_), scale * normal(rng_), scale * normal(rng_)};
        }

        energy_ = totalEnergy(p);
        attempts_ = 0;
        accepted_ = 0;
        archive_.clear(); // positions/force scale are only comparable within one run
    }

    void sweep(const Parameters& p, int moves) {
        if (ions_.empty()) {
            return;
        }

        std::uniform_int_distribution<int> ionIndex(0, static_cast<int>(ions_.size()) - 1);
        std::uniform_real_distribution<double> displacement(-p.stepSize, p.stepSize);

        for (int move = 0; move < moves; ++move) {
            const int i = ionIndex(rng_);
            const Vec3 oldPos = ions_[static_cast<std::size_t>(i)];
            const Vec3 newPos = {
                oldPos.x + displacement(rng_),
                oldPos.y + displacement(rng_),
                oldPos.z + displacement(rng_)
            };

            const double dE = localEnergy(i, newPos, p) - localEnergy(i, oldPos, p);

            bool accept = dE <= 0.0;
            if (!accept && p.temperature > 0.0) {
                accept = uniform01_(rng_) < std::exp(-dE / p.temperature);
            }

            ++attempts_;
            if (accept) {
                ions_[static_cast<std::size_t>(i)] = newPos;
                energy_ += dE;
                ++accepted_;
            }
        }
    }

    double totalEnergy(const Parameters& p) const {
        double e = 0.0;

        for (std::size_t i = 0; i < ions_.size(); ++i) {
            e += trapEnergy(ions_[i], p);

            for (std::size_t j = i + 1; j < ions_.size(); ++j) {
                e += pairEnergy(ions_[i], ions_[j], p);
            }
        }

        return e;
    }

    double energy() const {
        return energy_;
    }

    double acceptanceRate() const {
        return attempts_ == 0 ? 0.0 : static_cast<double>(accepted_) / static_cast<double>(attempts_);
    }

    const std::vector<Vec3>& ions() const {
        return ions_;
    }

    // Net force (trap + pairwise Coulomb) on every ion at the current positions.
    std::vector<Vec3> computeForces(const Parameters& p) const {
        std::vector<Vec3> forces(ions_.size(), Vec3{});

        for (std::size_t i = 0; i < ions_.size(); ++i) {
            forces[i].x -= p.kx * ions_[i].x;
            forces[i].y -= p.ky * ions_[i].y;
            forces[i].z -= p.kz * ions_[i].z;
        }

        constexpr double softening2 = 1.0e-16;
        for (std::size_t i = 0; i < ions_.size(); ++i) {
            for (std::size_t j = i + 1; j < ions_.size(); ++j) {
                const double dx = ions_[i].x - ions_[j].x;
                const double dy = ions_[i].y - ions_[j].y;
                const double dz = ions_[i].z - ions_[j].z;
                const double r2 = dx * dx + dy * dy + dz * dz + softening2;
                const double invR3 = p.coulomb / (r2 * std::sqrt(r2));

                const double fx = dx * invR3;
                const double fy = dy * invR3;
                const double fz = dz * invR3;

                forces[i].x += fx; forces[i].y += fy; forces[i].z += fz;
                forces[j].x -= fx; forces[j].y -= fy; forces[j].z -= fz;
            }
        }

        return forces;
    }

    double forceSum(const Parameters& p) const {
        double sum = 0.0;
        for (const Vec3& f : computeForces(p)) {
            sum += std::sqrt(f.x * f.x + f.y * f.y + f.z * f.z);
        }
        return sum;
    }

    bool isConverged(const Parameters& p, double currentForceSum) const {
        return p.forceConvergenceThreshold > 0.0 && currentForceSum < p.forceConvergenceThreshold;
    }

    // Smallest eigenvalue of the 3N x 3N energy Hessian at the current
    // configuration. Negative (or near-zero) means the crystal sits at a
    // saddle point / soft mode rather than a true local minimum - i.e. it is
    // structurally unstable or close to a structural transition (e.g.
    // linear-to-zigzag). Found via shifted power iteration on (shift*I - H)
    // so only matrix-vector products are needed, never the full 3N x 3N matrix.
    double lowestHessianEigenvalue(const Parameters& p, int iterations = 100) const {
        const std::size_t n = ions_.size();
        if (n == 0) {
            return 0.0;
        }

        const double shift = hessianEigenvalueUpperBound(p);

        std::mt19937_64 seedRng(1234567);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<Vec3> v(n);
        for (Vec3& e : v) {
            e = {normal(seedRng), normal(seedRng), normal(seedRng)};
        }
        normalizeInPlace(v);

        double shiftedEigenvalue = shift;
        for (int it = 0; it < iterations; ++it) {
            const std::vector<Vec3> hv = hessianVectorProduct(v, p);

            std::vector<Vec3> shiftedHv(n);
            for (std::size_t i = 0; i < n; ++i) {
                shiftedHv[i] = {shift * v[i].x - hv[i].x, shift * v[i].y - hv[i].y, shift * v[i].z - hv[i].z};
            }

            shiftedEigenvalue = dot(v, shiftedHv); // Rayleigh quotient, v is unit-norm
            normalizeInPlace(shiftedHv);
            v = shiftedHv;
        }

        return shift - shiftedEigenvalue;
    }

    // Keeps the 100 lowest-sum|F_i| configurations seen so far, via a
    // capacity-bounded max-heap keyed on forceSum (front = worst-of-the-kept).
    void recordArchive(double currentForceSum, const std::vector<Vec3>& positions) {
        auto worseFirst = [](const ArchivedConfig& a, const ArchivedConfig& b) {
            return a.forceSum < b.forceSum;
        };

        if (archive_.size() < kArchiveCapacity) {
            archive_.push_back({currentForceSum, positions});
            std::push_heap(archive_.begin(), archive_.end(), worseFirst);
        } else if (currentForceSum < archive_.front().forceSum) {
            std::pop_heap(archive_.begin(), archive_.end(), worseFirst);
            archive_.back() = {currentForceSum, positions};
            std::push_heap(archive_.begin(), archive_.end(), worseFirst);
        }
    }

    std::size_t archiveSize() const {
        return archive_.size();
    }

    double bestArchivedForceSum() const {
        double best = std::numeric_limits<double>::infinity();
        for (const ArchivedConfig& entry : archive_) {
            best = std::min(best, entry.forceSum);
        }
        return best;
    }

    bool saveArchive(const std::string& path) const {
        std::vector<ArchivedConfig> sorted = archive_;
        std::sort(sorted.begin(), sorted.end(), [](const ArchivedConfig& a, const ArchivedConfig& b) {
            return a.forceSum < b.forceSum;
        });

        std::ofstream out(path);
        if (!out) {
            return false;
        }

        out << "force_sum,n,positions(x,y,z,...)\n";
        for (const ArchivedConfig& entry : sorted) {
            out << entry.forceSum << ',' << entry.positions.size();
            for (const Vec3& r : entry.positions) {
                out << ',' << r.x << ',' << r.y << ',' << r.z;
            }
            out << '\n';
        }

        return true;
    }

private:
    struct ArchivedConfig {
        double forceSum;
        std::vector<Vec3> positions;
    };

    static constexpr std::size_t kArchiveCapacity = 100;
    static double trapEnergy(const Vec3& r, const Parameters& p) {
        return 0.5 * (p.kx * r.x * r.x + p.ky * r.y * r.y + p.kz * r.z * r.z);
    }

    static double dot(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            s += a[i].x * b[i].x + a[i].y * b[i].y + a[i].z * b[i].z;
        }
        return s;
    }

    static void normalizeInPlace(std::vector<Vec3>& v) {
        double normSq = 0.0;
        for (const Vec3& e : v) {
            normSq += e.x * e.x + e.y * e.y + e.z * e.z;
        }
        const double norm = std::sqrt(normSq);
        if (norm <= 0.0) {
            return;
        }
        for (Vec3& e : v) {
            e.x /= norm; e.y /= norm; e.z /= norm;
        }
    }

    // Action of the energy Hessian on `v`, without ever forming the 3N x 3N
    // matrix. Trap part is diagonal (kx, ky, kz per particle). Each Coulomb
    // pair contributes a 3x3 block T_ij = coulomb/r^3 * (3 n n^T - I) (n = unit
    // separation vector) to both diagonal blocks and -T_ij to the off-diagonal
    // blocks, i.e. (Hv)_i += T_ij*(v_i - v_j), (Hv)_j += T_ij*(v_j - v_i).
    std::vector<Vec3> hessianVectorProduct(const std::vector<Vec3>& v, const Parameters& p) const {
        std::vector<Vec3> hv(ions_.size(), Vec3{});

        for (std::size_t i = 0; i < ions_.size(); ++i) {
            hv[i].x += p.kx * v[i].x;
            hv[i].y += p.ky * v[i].y;
            hv[i].z += p.kz * v[i].z;
        }

        constexpr double softening2 = 1.0e-16;
        for (std::size_t i = 0; i < ions_.size(); ++i) {
            for (std::size_t j = i + 1; j < ions_.size(); ++j) {
                const double dx = ions_[i].x - ions_[j].x;
                const double dy = ions_[i].y - ions_[j].y;
                const double dz = ions_[i].z - ions_[j].z;
                const double r2 = dx * dx + dy * dy + dz * dz + softening2;
                const double r = std::sqrt(r2);
                const double nx = dx / r, ny = dy / r, nz = dz / r;
                const double coeff = p.coulomb / (r2 * r);

                const double ddx = v[i].x - v[j].x;
                const double ddy = v[i].y - v[j].y;
                const double ddz = v[i].z - v[j].z;
                const double nDotD = nx * ddx + ny * ddy + nz * ddz;

                const double wx = coeff * (3.0 * nx * nDotD - ddx);
                const double wy = coeff * (3.0 * ny * nDotD - ddy);
                const double wz = coeff * (3.0 * nz * nDotD - ddz);

                hv[i].x += wx; hv[i].y += wy; hv[i].z += wz;
                hv[j].x -= wx; hv[j].y -= wy; hv[j].z -= wz;
            }
        }

        return hv;
    }

    // Loose but valid (block Gershgorin) upper bound on the Hessian's largest
    // eigenvalue, used only as the shift for lowestHessianEigenvalue's power
    // iteration - it does not need to be tight, only >= the true max eigenvalue.
    double hessianEigenvalueUpperBound(const Parameters& p) const {
        const std::size_t n = ions_.size();
        if (n == 0) {
            return 1.0;
        }

        constexpr double softening2 = 1.0e-16;
        const double maxTrap = std::max({p.kx, p.ky, p.kz});

        double bound = maxTrap;
        for (std::size_t i = 0; i < n; ++i) {
            double rowNormSum = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                const double dx = ions_[i].x - ions_[j].x;
                const double dy = ions_[i].y - ions_[j].y;
                const double dz = ions_[i].z - ions_[j].z;
                const double r2 = dx * dx + dy * dy + dz * dz + softening2;
                rowNormSum += 2.0 * p.coulomb / (r2 * std::sqrt(r2)); // ||T_ij||_op
            }
            bound = std::max(bound, maxTrap + 2.0 * rowNormSum);
        }
        return bound;
    }

    static double pairEnergy(const Vec3& a, const Vec3& b, const Parameters& p) {
        const double dx = a.x - b.x;
        const double dy = a.y - b.y;
        const double dz = a.z - b.z;
        const double r2 = dx * dx + dy * dy + dz * dz;

        constexpr double softening2 = 1.0e-16;
        return p.coulomb / std::sqrt(r2 + softening2);
    }

    double localEnergy(int i, const Vec3& position, const Parameters& p) const {
        double e = trapEnergy(position, p);

        for (std::size_t j = 0; j < ions_.size(); ++j) {
            if (static_cast<int>(j) == i) {
                continue;
            }
            e += pairEnergy(position, ions_[j], p);
        }

        return e;
    }

    std::vector<Vec3> ions_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uniform01_;
    double energy_ = 0.0;
    std::uint64_t attempts_ = 0;
    std::uint64_t accepted_ = 0;
    std::vector<ArchivedConfig> archive_;
};

struct Camera {
    float yaw = 0.65f;
    float pitch = 0.45f;
    float zoom = 75.0f;
    float pointRadius = 5.0f;
};

enum class ColorMode { Uniform, EllipsoidDistance };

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

// The trap potential (kx*x^2 + ky*y^2 + kz*z^2) is axis-aligned, so the ion
// cloud forms an ellipsoid whose principal axes are simply x, y, z. The RMS
// extent along each axis estimates that ellipsoid's semi-axis length.
static std::array<double, 3> computeEllipsoidAxisScale(const std::vector<Vec3>& ions) {
    if (ions.empty()) return {1.0, 1.0, 1.0};
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (const Vec3& r : ions) {
        sx += r.x * r.x;
        sy += r.y * r.y;
        sz += r.z * r.z;
    }
    const double n = static_cast<double>(ions.size());
    const double eps = 1e-9; // guard against a degenerate (flat) axis
    return {
        std::max(std::sqrt(sx / n), eps),
        std::max(std::sqrt(sy / n), eps),
        std::max(std::sqrt(sz / n), eps)
    };
}

static std::array<double, 3> rotateForView(const Vec3& r, const Camera& camera) {
    const double cy = std::cos(camera.yaw);
    const double sy = std::sin(camera.yaw);
    const double cp = std::cos(camera.pitch);
    const double sp = std::sin(camera.pitch);

    const double x1 = cy * r.x + sy * r.z;
    const double z1 = -sy * r.x + cy * r.z;
    const double y2 = cp * r.y - sp * z1;
    const double z2 = sp * r.y + cp * z1;

    return {x1, y2, z2};
}

static void drawFilledCircle(SDL_Renderer* renderer, int cx, int cy, int radius) {
    for (int dy = -radius; dy <= radius; ++dy) {
        const int dx = static_cast<int>(std::sqrt(static_cast<double>(radius * radius - dy * dy)));
        SDL_RenderDrawLine(renderer, cx - dx, cy + dy, cx + dx, cy + dy);
    }
}

static void drawIons(SDL_Renderer* renderer, const std::vector<Vec3>& ions, const Camera& camera, int width, int height,
                      ColorMode colorMode) {
    struct ProjectedIon {
        double depth;
        int x;
        int y;
        std::array<Uint8, 3> color;
    };

    std::vector<ProjectedIon> projected;
    projected.reserve(ions.size());

    const int centerX = width / 2;
    const int centerY = height / 2;

    // Distance is measured after dividing each axis by the cloud's ellipsoid
    // semi-axis, i.e. in the space where the ellipsoid has been mapped to a
    // sphere - so color reflects position within the crystal's actual shape
    // instead of being skewed by trap anisotropy. Ions are still plotted at
    // their real (un-transformed) positions.
    const std::array<double, 3> axisScale = computeEllipsoidAxisScale(ions);
    std::vector<double> sphericalRadius(ions.size());
    double maxSphericalRadius = 0.0;
    for (std::size_t i = 0; i < ions.size(); ++i) {
        const Vec3& r = ions[i];
        const double nx = r.x / axisScale[0];
        const double ny = r.y / axisScale[1];
        const double nz = r.z / axisScale[2];
        sphericalRadius[i] = std::sqrt(nx * nx + ny * ny + nz * nz);
        maxSphericalRadius = std::max(maxSphericalRadius, sphericalRadius[i]);
    }

    const std::array<Uint8, 3> uniformColor = {55, 90, 140};

    for (std::size_t i = 0; i < ions.size(); ++i) {
        const auto view = rotateForView(ions[i], camera);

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

int main(int, char**) {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow(
        "3D Coulomb crystal MCMC",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        1280,
        800,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
    );

    if (!window) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(
        window,
        -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC
    );

    if (!renderer) {
        std::fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    (void)io;
    ImGui::StyleColorsDark();

    ImGui_ImplSDL2_InitForSDLRenderer(window, renderer);
    ImGui_ImplSDLRenderer2_Init(renderer);

    Parameters params;
    Camera camera;
    IonMCMC simulation;
    simulation.reset(params);

    bool running = true;
    bool paused = false;
    std::string saveStatusMessage;
    double lowestEigenvalue = 0.0;
    bool haveLowestEigenvalue = false;
    ColorMode colorMode = ColorMode::Uniform;

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            ImGui_ImplSDL2_ProcessEvent(&event);

            if (event.type == SDL_QUIT) {
                running = false;
            }

            if (event.type == SDL_WINDOWEVENT && event.window.event == SDL_WINDOWEVENT_CLOSE &&
                event.window.windowID == SDL_GetWindowID(window)) {
                running = false;
            }
        }

        ImGui_ImplSDLRenderer2_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        bool resetRequested = false;

        ImGui::Begin("MCMC controls");

        int newN = params.n;
        if (ImGui::SliderInt("N ions", &newN, 2, 2000)) {
            params.n = newN;
            resetRequested = true;
        }

        // Logarithmic bounds must be > 0 (log scale can't span zero)
        const double minTemperature = 1e-4;
        const double maxTemperature = 2.0;
        const double minStep = 0.001;
        const double maxStep = 1.0;
        const double minStrength = 0.01;
        const double maxStrength = 5.0;

        ImGui::SliderScalar("Temperature T", ImGuiDataType_Double, &params.temperature,
                            &minTemperature, &maxTemperature, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderScalar("Step size s", ImGuiDataType_Double, &params.stepSize,
                            &minStep, &maxStep, "%.4f", ImGuiSliderFlags_Logarithmic);

        ImGui::SeparatorText("Trap");
        ImGui::SliderScalar("kx", ImGuiDataType_Double, &params.kx,
                            &minStrength, &maxStrength, "%.3f");
        ImGui::SliderScalar("ky", ImGuiDataType_Double, &params.ky,
                            &minStrength, &maxStrength, "%.3f");
        ImGui::SliderScalar("kz", ImGuiDataType_Double, &params.kz,
                            &minStrength, &maxStrength, "%.3f");
        ImGui::SliderScalar("Coulomb strength", ImGuiDataType_Double, &params.coulomb,
                            &minStrength, &maxStrength, "%.3f");

        ImGui::SliderInt("Moves / frame", &params.movesPerFrame, 1, 50000);

        const double minThreshold = 0.0;
        const double maxThreshold = 1.0;
        ImGui::SeparatorText("Convergence");
        ImGui::SliderScalar("Force threshold", ImGuiDataType_Double, &params.forceConvergenceThreshold,
                            &minThreshold, &maxThreshold, "%.5f");

        if (ImGui::Button(paused ? "Resume" : "Pause")) {
            paused = !paused;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            resetRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Single sweep")) {
            simulation.sweep(params, params.n);
        }

        ImGui::SeparatorText("View");
        ImGui::SliderFloat("Yaw", &camera.yaw, -3.14159f, 3.14159f);
        ImGui::SliderFloat("Pitch", &camera.pitch, -1.55f, 1.55f);
        ImGui::SliderFloat("Zoom", &camera.zoom, 10.0f, 250.0f);
        ImGui::SliderFloat("Ion radius", &camera.pointRadius, 2.0f, 12.0f);

        const char* colorModeNames[] = {"Uniform", "Ellipsoid-normalized distance"};
        int colorModeIndex = static_cast<int>(colorMode);
        if (ImGui::Combo("Color by", &colorModeIndex, colorModeNames, IM_ARRAYSIZE(colorModeNames))) {
            colorMode = static_cast<ColorMode>(colorModeIndex);
        }

        ImGui::SeparatorText("State");
        ImGui::Text("Energy: %.8f", simulation.energy());
        ImGui::Text("Energy / ion: %.8f", simulation.energy() / static_cast<double>(params.n));
        ImGui::Text("Acceptance: %.2f %%", 100.0 * simulation.acceptanceRate());
        ImGui::Text("Target acceptance ~20-60%% is often convenient.");

        const double currentForceSum = simulation.forceSum(params);
        const bool converged = simulation.isConverged(params, currentForceSum);
        ImGui::Text("sum|F_i|: %.6e", currentForceSum);
        ImGui::TextColored(converged ? ImVec4(0.3f, 0.9f, 0.3f, 1.0f) : ImVec4(0.9f, 0.6f, 0.3f, 1.0f),
                           converged ? "Converged (force equilibrium)" : "Not converged");
        ImGui::Text("Best archived sum|F_i|: %.6e (kept %zu / 100)",
                   simulation.bestArchivedForceSum(), simulation.archiveSize());

        ImGui::SeparatorText("Structural stability");
        if (ImGui::Button("Check lowest Hessian eigenvalue")) {
            lowestEigenvalue = simulation.lowestHessianEigenvalue(params);
            haveLowestEigenvalue = true;
        }
        if (haveLowestEigenvalue) {
            ImGui::SameLine();
            ImGui::Text("lambda_min: %.6e", lowestEigenvalue);

            const double maxTrap = std::max({params.kx, params.ky, params.kz});
            const double softModeThreshold = 0.05 * maxTrap;
            if (lowestEigenvalue <= 0.0) {
                ImGui::TextColored(ImVec4(0.9f, 0.3f, 0.3f, 1.0f),
                                   "Unstable: non-positive curvature (saddle point / structural transition)");
            } else if (lowestEigenvalue < softModeThreshold) {
                ImGui::TextColored(ImVec4(0.9f, 0.8f, 0.3f, 1.0f),
                                   "Near a structural transition (soft mode)");
            } else {
                ImGui::TextColored(ImVec4(0.3f, 0.9f, 0.3f, 1.0f), "Structurally stable");
            }
        }

        if (ImGui::Button("Save best 100 (lowest force)")) {
            const bool ok = simulation.saveArchive("best_configurations.csv");
            saveStatusMessage = ok ? "Saved best_configurations.csv" : "Failed to save best_configurations.csv";
        }
        if (!saveStatusMessage.empty()) {
            ImGui::SameLine();
            ImGui::TextUnformatted(saveStatusMessage.c_str());
        }

        ImGui::End();

        if (resetRequested) {
            simulation.reset(params);
            saveStatusMessage.clear();
            haveLowestEigenvalue = false;
        }

        if (!paused) {
            simulation.sweep(params, params.movesPerFrame);
        }

        // Recompute after the sweep so the recorded force matches the recorded positions.
        simulation.recordArchive(simulation.forceSum(params), simulation.ions());

        int outputWidth = 0;
        int outputHeight = 0;
        SDL_GetRendererOutputSize(renderer, &outputWidth, &outputHeight);

        SDL_SetRenderDrawColor(renderer, 18, 18, 22, 255);
        SDL_RenderClear(renderer);

        drawIons(renderer, simulation.ions(), camera, outputWidth, outputHeight, colorMode);

        ImGui::Render();
        ImGui_ImplSDLRenderer2_RenderDrawData(ImGui::GetDrawData(), renderer);
        SDL_RenderPresent(renderer);
    }

    ImGui_ImplSDLRenderer2_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();

    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
