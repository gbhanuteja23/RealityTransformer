#include "rt_usd/frame_transform.hpp"
#include "rt_usd/state_bridge.hpp"
#include "rt_usd/usda_io.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <thread>
#include <chrono>

using namespace rt::usd;

namespace {

int g_Failures = 0;

bool Near(float a, float b, float eps = 1e-4f) {
    return std::abs(a - b) <= eps;
}

#define EXPECT_TRUE(cond, msg) \
    do { if (!(cond)) { std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; ++g_Failures; } } while (0)

void TestFrameTransformAsymmetricOffAxis() {
    // Guardrail 2: asymmetric, non-uniformly scaled, off-axis rotated prim in Z-up -> Y-up.
    // An asymmetric local vertex pZ scaled by sZ, rotated by qZ, translated by tZ must map to
    // the exact same world point after converting (pZ, sZ, qZ, tZ) to Y-up via:
    //   pY_local = PosZToY(pZ), sY = ScaleZToY(sZ) = (sx, sz, sy),
    //   qY = QuatZToY(qZ) = q_Z2Y * qZ * conj(q_Z2Y), tY = PosZToY(tZ).
    const std::array<float, 3> sZ{ 1.7f, 0.45f, 2.8f };
    const std::array<float, 3> tZ{ 1.25f, -2.4f, 0.85f };
    const auto qZ = FrameTransform::EulerXYZDegreesToQuatXYZW({ 33.0f, -47.0f, 71.0f });

    const auto sY = FrameTransform::ScaleZToY(sZ, 1.0f);
    const auto tY = FrameTransform::PosZToY(tZ, 1.0f);
    const auto qY = FrameTransform::QuatZToY(qZ);

    // Verify scale strictly permutes positive magnitudes (no signed flip!)
    EXPECT_TRUE(Near(sY[0], 1.7f) && Near(sY[1], 2.8f) && Near(sY[2], 0.45f),
        "ScaleZToY must strictly permute positive magnitudes (sx, sy, sz) -> (sx, sz, sy)");

    // Check several asymmetric local vertices
    const std::array<std::array<float, 3>, 4> testVertsZ = {{
        {  0.9f, -0.3f,  0.6f },
        { -0.4f,  0.8f, -0.2f },
        {  0.2f,  0.5f,  1.1f },
        { -0.7f, -0.6f,  0.4f }
    }};

    for (const auto& vZ : testVertsZ) {
        // Compute world vertex in Z-up, then convert world point to Y-up
        const std::array<float, 3> scaledZ{ vZ[0] * sZ[0], vZ[1] * sZ[1], vZ[2] * sZ[2] };
        const auto rotZ = FrameTransform::RotateVec3(qZ, scaledZ);
        const std::array<float, 3> worldZ{ rotZ[0] + tZ[0], rotZ[1] + tZ[1], rotZ[2] + tZ[2] };
        const auto expectedWorldY = FrameTransform::PosZToY(worldZ, 1.0f);

        // Compute world vertex directly in Y-up from converted local vertex, scale, conjugated quat, and pos
        const auto vY_local = FrameTransform::PosZToY(vZ, 1.0f);
        const std::array<float, 3> scaledY{ vY_local[0] * sY[0], vY_local[1] * sY[1], vY_local[2] * sY[2] };
        const auto rotY = FrameTransform::RotateVec3(qY, scaledY);
        const std::array<float, 3> actualWorldY{ rotY[0] + tY[0], rotY[1] + tY[1], rotY[2] + tY[2] };

        EXPECT_TRUE(Near(actualWorldY[0], expectedWorldY[0], 1e-4f) &&
                    Near(actualWorldY[1], expectedWorldY[1], 1e-4f) &&
                    Near(actualWorldY[2], expectedWorldY[2], 1e-4f),
            "Asymmetric off-axis Z-up -> Y-up world vertex equivalence mismatch");
    }

    // Round-trip Z -> Y -> Z on pos, scale, quat (w >= 0 canonical)
    const auto tZ_rt = FrameTransform::PosYToZ(tY, 1.0f);
    const auto sZ_rt = FrameTransform::ScaleYToZ(sY, 1.0f);
    const auto qZ_rt = FrameTransform::QuatYToZ(qY);
    EXPECT_TRUE(Near(tZ_rt[0], tZ[0]) && Near(tZ_rt[1], tZ[1]) && Near(tZ_rt[2], tZ[2]), "Pos round-trip");
    EXPECT_TRUE(Near(sZ_rt[0], sZ[0]) && Near(sZ_rt[1], sZ[1]) && Near(sZ_rt[2], sZ[2]), "Scale round-trip");
    EXPECT_TRUE(Near(qZ_rt[0], qZ[0]) && Near(qZ_rt[1], qZ[1]) && Near(qZ_rt[2], qZ[2]) && Near(qZ_rt[3], qZ[3]),
        "Quat conjugation round-trip");

    // Matrix4d compose/decompose round-trip (row-vector USD convention)
    const auto mat = FrameTransform::ComposeUsdRowMajorMatrix4d(tZ, qZ, sZ);
    std::array<float, 3> decT{}, decS{};
    std::array<float, 4> decQ{};
    FrameTransform::DecomposeUsdRowMajorMatrix4d(mat, decT, decQ, decS);
    EXPECT_TRUE(Near(decT[0], tZ[0]) && Near(decT[1], tZ[1]) && Near(decT[2], tZ[2]), "Matrix4d translate round-trip");
    EXPECT_TRUE(Near(decS[0], sZ[0]) && Near(decS[1], sZ[1]) && Near(decS[2], sZ[2]), "Matrix4d scale round-trip");
    EXPECT_TRUE(Near(decQ[0], qZ[0]) && Near(decQ[1], qZ[1]) && Near(decQ[2], qZ[2]) && Near(decQ[3], qZ[3]),
        "Matrix4d orient round-trip");
}

void TestUsdaComplianceAndRoundTrip() {
    // Guardrails 1 & 3: MaterialBindingAPI, PhysicsMaterialAPI via material:binding:physics,
    // UsdPreviewSurface info:id & outputs:surface.connect, matrix4d xformOp:transform,
    // faceVarying normals, composition-arc warnings, and binary PXR-USDC rejection.
    UsdStage badBinary;
    const auto binRes = ParseUsdaString("PXR-USDC\x00\x08\x00", badBinary);
    EXPECT_TRUE(!binRes.success && binRes.error.find("flatten_usd_stage.py") != std::string::npos,
        "Binary PXR-USDC should fail cleanly with flattener guidance");

    const char* sampleUsda = R"usda(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
    subLayers = [@./sub.usda@]
)

def Xform "World"
{
    def Scope "Materials"
    {
        def Material "RubberMat" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
            float physics:staticFriction = 0.85
            float physics:dynamicFriction = 0.72
            float physics:restitution = 0.12
            token outputs:surface.connect = </World/Materials/RubberMat/PreviewSurface.outputs:surface>

            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.15, 0.55, 0.85)
                float inputs:roughness = 0.35
                float inputs:metallic = 0.1
                float inputs:ior = 1.5
                float inputs:opacity = 1.0
                token outputs:surface
            }
        }
    }

    def Cube "MatrixBox" (
        prepend apiSchemas = ["MaterialBindingAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    )
    {
        double size = 2.0
        rel material:binding = </World/Materials/RubberMat>
        rel material:binding:physics = </World/Materials/RubberMat>
        bool physics:rigidBodyEnabled = true
        bool physics:collisionEnabled = true
        float physics:mass = 4.5
        matrix4d xformOp:transform = ( (2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 4, 0), (5, 6, 7, 1) )
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }

    def Mesh "QuadMesh"
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "faceVarying"
        )
    }

    over "UnsupportedOverride"
    {
    }
}
)usda";

    UsdStage parsed;
    const auto res = ParseUsdaString(sampleUsda, parsed);
    EXPECT_TRUE(res.success, "Sample USDA parse failed: " + res.error);
    EXPECT_TRUE(parsed.up_axis == UpAxis::Z, "Expected upAxis Z");
    EXPECT_TRUE(parsed.warnings.size() >= 2, "Expected warnings for subLayers and over composition arcs");

    const UsdPrim* box = parsed.FindPrim("/World/MatrixBox");
    EXPECT_TRUE(box != nullptr, "MatrixBox prim missing");
    if (box) {
        EXPECT_TRUE(Near(box->translate[0], 5.0f) && Near(box->translate[1], 6.0f) && Near(box->translate[2], 7.0f),
            "matrix4d translation mismatch");
        EXPECT_TRUE(Near(box->scale[0], 2.0f) && Near(box->scale[1], 3.0f) && Near(box->scale[2], 4.0f),
            "matrix4d scale mismatch");
        EXPECT_TRUE(box->physics.has_rigid_body && box->physics.has_collider && Near(box->physics.mass, 4.5f),
            "UsdPhysics body/mass parse mismatch");
        EXPECT_TRUE(box->physics.physics_material_binding == "/World/Materials/RubberMat",
            "material:binding:physics parse mismatch");
        const auto pm = parsed.ResolvePhysicsMaterial(*box);
        EXPECT_TRUE(pm.has_physics_material && Near(pm.static_friction, 0.85f) &&
                    Near(pm.dynamic_friction, 0.72f) && Near(pm.restitution, 0.12f),
            "Resolved PhysicsMaterialAPI mismatch");
    }

    const UsdPrim* mesh = parsed.FindPrim("/World/QuadMesh");
    EXPECT_TRUE(mesh != nullptr && mesh->mesh.normal_interpolation == UsdNormalInterpolation::FaceVarying,
        "Mesh faceVarying normal interpolation mismatch");

    // Serialize back to #usda 1.0 and verify required OpenUSD boilerplate + round-trip parse
    const std::string serialized = SerializeUsdaString(parsed);
    EXPECT_TRUE(serialized.find("MaterialBindingAPI") != std::string::npos, "Missing MaterialBindingAPI in export");
    EXPECT_TRUE(serialized.find("PhysicsMaterialAPI") != std::string::npos, "Missing PhysicsMaterialAPI in export");
    EXPECT_TRUE(serialized.find("rel material:binding:physics") != std::string::npos, "Missing material:binding:physics");
    EXPECT_TRUE(serialized.find("uniform token info:id = \"UsdPreviewSurface\"") != std::string::npos,
        "Missing UsdPreviewSurface info:id");
    EXPECT_TRUE(serialized.find("token outputs:surface.connect = ") != std::string::npos,
        "Missing outputs:surface.connect");
    EXPECT_TRUE(serialized.find("interpolation = \"faceVarying\"") != std::string::npos,
        "Missing faceVarying interpolation in export");

    UsdStage reparsed;
    const auto res2 = ParseUsdaString(serialized, reparsed);
    EXPECT_TRUE(res2.success, "Reparse failed: " + res2.error);
    const UsdPrim* box2 = reparsed.FindPrim("/World/MatrixBox");
    EXPECT_TRUE(box2 != nullptr && Near(box2->translate[0], 5.0f) && Near(box2->scale[2], 4.0f),
        "Round-trip MatrixBox transform mismatch");
}

void TestStateBridgeUdpAndSizeGuard() {
    // 1. Guardrail 4: Oversized >65 KB datagram must fail loudly
    StateBridgeFrame oversized;
    oversized.source_name = "OversizeTest";
    for (int i = 0; i < 1500; ++i) {
        BridgePrimPose p;
        p.prim_path = "/World/ReallyLongPrimHierarchyNameForSizeGuardTest/Item_" + std::to_string(i);
        oversized.prims.push_back(std::move(p));
    }
    const auto encBig = EncodeStateBridgeFrame(oversized);
    EXPECT_TRUE(!encBig.success && encBig.error.find("65,000") != std::string::npos,
        "Oversized UDP datagram must fail loudly");

    // 2. Real loopback UDP round-trip with Z-up + wxyz quaternion conjugation
    StateBridgeServer server;
    std::string err;
    constexpr uint16_t kTestPort = 15557;
    EXPECT_TRUE(server.Start("127.0.0.1", kTestPort, &err), "StateBridgeServer start failed: " + err);

    StateBridgeClient client;
    EXPECT_TRUE(client.Connect("127.0.0.1", kTestPort, &err), "StateBridgeClient connect failed: " + err);

    StateBridgeFrame tx;
    tx.step_index = 42;
    tx.sim_time_sec = 0.7;
    tx.source_up_axis = UpAxis::Z;
    tx.source_quat_wxyz = true;
    tx.source_name = "MuJoCo";

    const auto qZ_xyzw = FrameTransform::EulerXYZDegreesToQuatXYZW({ 15.0f, -25.0f, 60.0f });
    const auto qZ_wxyz = FrameTransform::QuatXYZWToWXYZ(qZ_xyzw);
    BridgePrimPose p;
    p.prim_path = "/World/Arm/Link1";
    p.pos = { 1.0f, 2.0f, 3.0f };
    p.quat = qZ_wxyz;
    p.scale = { 0.5f, 1.5f, 2.5f };
    p.visible = true;
    tx.prims.push_back(p);

    BridgeGhostPose g;
    g.prim_path = "/World/Arm/Link1";
    g.pred_pos = { 1.1f, 2.0f, 3.0f };
    g.pred_quat = qZ_wxyz;
    g.epistemic_std = 0.27f;
    tx.ghosts.push_back(g);

    EXPECT_TRUE(client.SendFrame(tx, &err), "StateBridgeClient send failed: " + err);

    StateBridgeFrame rx;
    bool received = false;
    for (int i = 0; i < 40 && !received; ++i) {
        received = server.PollLatest(rx);
        if (!received) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    EXPECT_TRUE(received, "StateBridgeServer did not receive loopback UDP frame");
    if (received) {
        EXPECT_TRUE(rx.step_index == 42 && rx.source_name == "MuJoCo", "Header mismatch");
        EXPECT_TRUE(rx.prims.size() == 1 && rx.ghosts.size() == 1, "Prim/Ghost count mismatch");
        const auto expPos = FrameTransform::PosZToY({ 1.0f, 2.0f, 3.0f }, 1.0f);
        const auto expScale = FrameTransform::ScaleZToY({ 0.5f, 1.5f, 2.5f }, 1.0f);
        const auto expQuat = FrameTransform::QuatZToY(qZ_xyzw);
        EXPECT_TRUE(Near(rx.prims[0].pos[0], expPos[0]) && Near(rx.prims[0].pos[1], expPos[1]) && Near(rx.prims[0].pos[2], expPos[2]),
            "Decoded Z-up pos mismatch");
        EXPECT_TRUE(Near(rx.prims[0].scale[0], expScale[0]) && Near(rx.prims[0].scale[1], expScale[1]) && Near(rx.prims[0].scale[2], expScale[2]),
            "Decoded Z-up scale permutation mismatch");
        EXPECT_TRUE(Near(rx.prims[0].quat[0], expQuat[0]) && Near(rx.prims[0].quat[1], expQuat[1]) &&
                    Near(rx.prims[0].quat[2], expQuat[2]) && Near(rx.prims[0].quat[3], expQuat[3]),
            "Decoded Z-up conjugated quat mismatch");
        EXPECT_TRUE(Near(rx.ghosts[0].epistemic_std, 0.27f), "Decoded ghost epistemic_std mismatch");
    }

    client.Close();
    server.Stop();
}

} // namespace

int main() {
    TestFrameTransformAsymmetricOffAxis();
    TestUsdaComplianceAndRoundTrip();
    TestStateBridgeUdpAndSizeGuard();
    if (g_Failures == 0) {
        std::cout << "[PASS] All rt_usd tests passed (FrameTransform, USDA Compliance, StateBridge UDP).\n";
        return 0;
    }
    std::cerr << "[FAIL] rt_usd tests had " << g_Failures << " failure(s).\n";
    return 1;
}
