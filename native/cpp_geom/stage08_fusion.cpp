#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct Point { double x, y, z; int r = 200, g = 200, b = 200; };
struct VoxelAccum { double x = 0, y = 0, z = 0, r = 0, g = 0, b = 0; int count = 0; };

struct VoxelKey {
    int64_t ix, iy, iz;
    bool operator==(const VoxelKey& o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
};
struct VoxelHash {
    size_t operator()(const VoxelKey& k) const {
        return std::hash<int64_t>()(k.ix * 73856093LL ^ k.iy * 19349663LL ^ k.iz * 83492791LL);
    }
};

std::vector<Point> load_ascii_ply(const fs::path& path) {
    std::ifstream in(path);
    std::string line;
    size_t vertex_count = 0;
    bool has_color = false;
    while (std::getline(in, line)) {
        if (line.rfind("element vertex ", 0) == 0) vertex_count = std::stoull(line.substr(15));
        if (line.find("property uchar red") != std::string::npos) has_color = true;
        if (line == "end_header") break;
    }
    std::vector<Point> pts;
    pts.reserve(vertex_count);
    for (size_t i = 0; i < vertex_count && std::getline(in, line); ++i) {
        std::istringstream ss(line);
        Point p;
        if (!(ss >> p.x >> p.y >> p.z)) continue;
        if (has_color) ss >> p.r >> p.g >> p.b;
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) pts.push_back(p);
    }
    return pts;
}

void save_ascii_ply(const fs::path& path, const std::vector<Point>& pts) {
    std::ofstream out(path);
    out << "ply\nformat ascii 1.0\nelement vertex " << pts.size()
        << "\nproperty float x\nproperty float y\nproperty float z"
        << "\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    for (const auto& p : pts) {
        out << p.x << " " << p.y << " " << p.z << " " << p.r << " " << p.g << " " << p.b << "\n";
    }
}

int main(int argc, char** argv) {
    fs::path job_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--job-dir") job_dir = argv[i + 1];
    }
    if (job_dir.empty()) { std::cerr << "Missing --job-dir\n"; return 1; }

    auto raw_pts = load_ascii_ply(job_dir / "07_point_cloud" / "cloud.ply");
    if (raw_pts.empty()) { std::cerr << "Empty input point cloud\n"; return 1; }

    const double voxel = 0.005;
    std::unordered_map<VoxelKey, VoxelAccum, VoxelHash> grid;
    for (const auto& p : raw_pts) {
        VoxelKey k{ (int64_t)std::floor(p.x / voxel), (int64_t)std::floor(p.y / voxel), (int64_t)std::floor(p.z / voxel) };
        auto& a = grid[k];
        a.x += p.x; a.y += p.y; a.z += p.z;
        a.r += p.r; a.g += p.g; a.b += p.b;
        a.count++;
    }

    std::vector<Point> down;
    down.reserve(grid.size());
    double cx = 0, cy = 0, cz = 0;
    for (const auto& [_, a] : grid) {
        Point p{ a.x / a.count, a.y / a.count, a.z / a.count,
                 (int)(a.r / a.count), (int)(a.g / a.count), (int)(a.b / a.count) };
        cx += p.x; cy += p.y; cz += p.z;
        down.push_back(p);
    }
    cx /= down.size(); cy /= down.size(); cz /= down.size();

    std::vector<double> dists(down.size());
    double mean = 0;
    for (size_t i = 0; i < down.size(); ++i) {
        double dx = down[i].x - cx, dy = down[i].y - cy, dz = down[i].z - cz;
        dists[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
        mean += dists[i];
    }
    mean /= down.size();
    double var = 0;
    for (double d : dists) var += (d - mean) * (d - mean);
    double limit = mean + 2.5 * std::sqrt(var / down.size());

    std::vector<Point> clean;
    for (size_t i = 0; i < down.size(); ++i) {
        if (dists[i] <= limit) {
            Point p = down[i];
            p.x -= cx; p.y -= cy; p.z -= cz;
            clean.push_back(p);
        }
    }

    fs::path out_dir = job_dir / "08_fused";
    fs::create_directories(out_dir);
    save_ascii_ply(out_dir / "fused.ply", clean);

    std::ofstream meta(out_dir / "meta.json");
    meta << "{\n  \"input_points\": " << raw_pts.size()
         << ",\n  \"output_points\": " << clean.size()
         << ",\n  \"outliers_removed\": " << (down.size() - clean.size()) << "\n}\n";
    return 0;
}
