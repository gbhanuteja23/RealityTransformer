#include "TestHarness.h"
#include "scene/Material.h"
#include "scene/Mesh.h"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <cmath>

using namespace RealityTransformer;

RT_TEST_CASE(Material_DefaultsAndEmissiveDetection) {
    Material mat;
    RT_EXPECT_EQ(mat.ior, 1.5f);
    RT_EXPECT_EQ(mat.metallic, 0.0f);
    RT_EXPECT_EQ(mat.transmission, 0.0f);
    RT_EXPECT_EQ(mat.emissionStrength, 0.0f);
    RT_EXPECT_FALSE(mat.IsEmissive());

    mat.emissionStrength = 5.0f;
    RT_EXPECT_FALSE(mat.IsEmissive()); // emissionColor is still (0,0,0)

    mat.emissionColor = glm::vec3(1.0f, 0.8f, 0.5f);
    RT_EXPECT_TRUE(mat.IsEmissive());
}

RT_TEST_CASE(Mesh_BoundsNormalsAndWindingValidation) {
    Mesh empty;
    empty.ComputeBounds();
    RT_EXPECT_FALSE(empty.localBounds.IsValid());
    RT_EXPECT_FALSE(empty.UploadToGPU()); // safe return without GL context

    Mesh sphere = Mesh::CreateUVSphere(0.5f, 16u, 24u, "TestSphere");
    RT_EXPECT_TRUE(sphere.localBounds.IsValid());
    RT_EXPECT_TRUE(sphere.vertices.size() > 10u);
    RT_EXPECT_TRUE(sphere.indices.size() >= 3u);
    RT_EXPECT_EQ(sphere.indices.size() % 3u, size_t{ 0 });

    RT_EXPECT_TRUE(std::abs(sphere.localBounds.min.x + 0.5f) < 1e-3f);
    RT_EXPECT_TRUE(std::abs(sphere.localBounds.max.x - 0.5f) < 1e-3f);
    RT_EXPECT_TRUE(std::abs(sphere.localBounds.min.y + 0.5f) < 1e-3f);
    RT_EXPECT_TRUE(std::abs(sphere.localBounds.max.y - 0.5f) < 1e-3f);

    // Every triangle must be non-degenerate and CCW outward
    for (size_t i = 0; i < sphere.indices.size(); i += 3u) {
        const Vertex& v0 = sphere.vertices[sphere.indices[i]];
        const Vertex& v1 = sphere.vertices[sphere.indices[i + 1u]];
        const Vertex& v2 = sphere.vertices[sphere.indices[i + 2u]];
        const glm::vec3 crossN = glm::cross(v1.position - v0.position, v2.position - v0.position);
        const float area = 0.5f * glm::length(crossN);
        RT_EXPECT_TRUE(area > 1e-7f);

        const glm::vec3 centroid = (v0.position + v1.position + v2.position) / 3.0f;
        RT_EXPECT_TRUE(glm::dot(crossN, centroid) > 0.0f);
    }

    // Copy constructor/assignment copies CPU geometry cleanly without touching GPU
    Mesh copySphere = sphere;
    RT_EXPECT_EQ(copySphere.vertices.size(), sphere.vertices.size());
    RT_EXPECT_EQ(copySphere.indices.size(), sphere.indices.size());
    RT_EXPECT_FALSE(copySphere.IsUploaded());
}
