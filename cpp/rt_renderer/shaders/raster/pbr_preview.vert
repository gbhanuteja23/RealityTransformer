#version 460 core

#define RT_USE_CAMERA_UBO
#define RT_USE_RASTER_OBJECT_UBO
#include "../common/gpu_structs.glsl"

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexUV;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vTexUV;

void main() {
    vec4 worldPos = u_Object.model * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(u_Object.normalMatrix) * aNormal);
    vTexUV = aTexUV;
    gl_Position = u_Camera.projection * u_Camera.view * worldPos;
}
