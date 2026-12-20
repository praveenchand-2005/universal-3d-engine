#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 { double x = 0, y = 0, z = 0; };
struct VKey {
    int64_t x, y, z;
    bool operator==(const VKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct VHash {
    size_t operator()(const VKey& k) const {
        return std::hash<int64_t>()(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL);
    }
};

Vec3 cross(const Vec3& a, const Vec3& b) {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
double norm(const Vec3& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

int main(int argc, char** argv) {
    fs::path job_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--job-dir") job_dir = argv[i + 1];
    }
    if (job_dir.empty()) { std::cerr << "Missing --job-dir\n"; return 1; }

    std::ifstream in(job_dir / "09_mesh" / "raw_mesh.ply");
    std::string line;
    size_t n_verts = 0, n_faces = 0;
    while (std::getline(in, line)) {
        if (line.rfind("element vertex ", 0) == 0) n_verts = std::stoull(line.substr(15));
        if (line.rfind("element face ", 0) == 0)   n_faces = std::stoull(line.substr(13));
        if (line == "end_header") break;
    }

    const double eps = 1e-4;
    std::unordered_map<VKey, int, VHash> weld_map;
    std::vector<int> remap(n_verts, -1);
    std::vector<Vec3> verts;

    for (size_t i = 0; i < n_verts && std::getline(in, line); ++i) {
        std::istringstream ss(line);
        Vec3 v;
        if (!(ss >> v.x >> v.y >> v.z)) continue;
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) continue;
        VKey k{ (int64_t)std::llround(v.x / eps), (int64_t)std::llround(v.y / eps), (int64_t)std::llround(v.z / eps) };
        auto it = weld_map.find(k);
        if (it == weld_map.end()) {
            int idx = (int)verts.size();
            weld_map[k] = idx;
            verts.push_back(v);
            remap[i] = idx;
        } else {
            remap[i] = it->second;
        }
    }

    std::vector<std::array<int, 3>> faces;
    std::vector<Vec3> normals(verts.size(), {0, 0, 0});
    size_t dropped = 0;

    for (size_t i = 0; i < n_faces && std::getline(in, line); ++i) {
        std::istringstream ss(line);
        int cnt, a, b, c;
        if (!(ss >> cnt >> a >> b >> c) || cnt < 3) continue;
        int ra = remap[a], rb = remap[b], rc = remap[c];
        if (ra < 0 || rb < 0 || rc < 0 || ra == rb || rb == rc || rc == ra) { dropped++; continue; }

        Vec3 e1{ verts[rb].x - verts[ra].x, verts[rb].y - verts[ra].y, verts[rb].z - verts[ra].z };
        Vec3 e2{ verts[rc].x - verts[ra].x, verts[rc].y - verts[ra].y, verts[rc].z - verts[ra].z };
        Vec3 fn = cross(e1, e2);
        if (norm(fn) < 1e-10) { dropped++; continue; }

        faces.push_back({ra, rb, rc});
        for (int idx : {ra, rb, rc}) {
            normals[idx].x += fn.x; normals[idx].y += fn.y; normals[idx].z += fn.z;
        }
    }

    for (auto& n : normals) {
        double l = norm(n);
        if (l > 1e-12) { n.x /= l; n.y /= l; n.z /= l; }
    }

    fs::path out_dir = job_dir / "11_optimized";
    fs::create_directories(out_dir);
    std::ofstream out(out_dir / "clean.ply");
    out << "ply\nformat ascii 1.0\nelement vertex " << verts.size()
        << "\nproperty float x\nproperty float y\nproperty float z"
        << "\nproperty float nx\nproperty float ny\nproperty float nz"
        << "\nelement face " << faces.size() << "\nproperty list uchar int vertex_indices\nend_header\n";
    for (size_t i = 0; i < verts.size(); ++i) {
        out << verts[i].x << " " << verts[i].y << " " << verts[i].z << " "
            << normals[i].x << " " << normals[i].y << " " << normals[i].z << "\n";
    }
    for (const auto& f : faces) {
        out << "3 " << f[0] << " " << f[1] << " " << f[2] << "\n";
    }

    std::ofstream stats(out_dir / "stats.json");
    stats << "{\n  \"vertices_before\": " << n_verts
          << ",\n  \"vertices_after\": " << verts.size()
          << ",\n  \"triangles_after\": " << faces.size()
          << ",\n  \"degenerate_dropped\": " << dropped << "\n}\n";
    return 0;
}
