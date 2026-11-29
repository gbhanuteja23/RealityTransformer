#version 460 core

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vTexUV;

uniform vec4 u_WireColor;

layout(location = 0) out vec4 FragColor;

void main() {
    FragColor = vec4(u_WireColor.rgb, 1.0);
}
