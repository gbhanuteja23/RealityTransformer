#version 460 core

out vec2 vUV;

void main() {
    // Fullscreen triangle covering [-1, 1] without any VBO
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.9999, 1.0);
}
