/* Physis cinematic renderer — WebGL2 / GLSL ES 3.00, offline, no dependencies.
 * Embedded by examples/simulation/cinematic.py after the packed-data JSON block.
 * Scenes: rigid PBR (instanced GGX + env cubemap IBL + PCF shadows + ACES),
 * splash (screen-space fluid surface), gas (volumetric combustion/Schlieren),
 * weather (volumetric cloud/rain/smoke). All lighting and transfer gains are
 * illustrative; scalar ranges and times come from the packed CSVs.
 */
(function () {
  'use strict';

  var DEG = Math.PI / 180;
  var TAU = Math.PI * 2;

  // ------------------------------------------------------------------ math --
  function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function fract(x) { return x - Math.floor(x); }
  function v3add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function v3sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function v3scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function v3dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function v3cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function v3norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function v3lerp(a, b, t) { return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]; }

  function mat4Identity() { return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; }
  function mat4Mul(a, b) {
    var out = new Array(16);
    for (var c = 0; c < 4; c++) {
      for (var r = 0; r < 4; r++) {
        out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }
  function mat4Perspective(fovY, aspect, near, far) {
    var f = 1 / Math.tan(fovY / 2);
    var nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function mat4Ortho(l, r, b, t, n, f) {
    return [2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -2 / (f - n), 0,
      -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1];
  }
  function mat4LookAt(eye, target, up) {
    var z = v3norm(v3sub(eye, target));
    var x = v3norm(v3cross(up, z));
    var y = v3cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -v3dot(x, eye), -v3dot(y, eye), -v3dot(z, eye), 1];
  }
  function quatNormalize(q) {
    var l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  }
  function quatNlerp(a, b, t) {
    var d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    var s = d < 0 ? -1 : 1;
    return quatNormalize([lerp(a[0], b[0] * s, t), lerp(a[1], b[1] * s, t), lerp(a[2], b[2] * s, t), lerp(a[3], b[3] * s, t)]);
  }
  function lerpArray(arr, fpos) {
    var n = arr.length;
    if (!n) return 0;
    var i = Math.floor(clamp(fpos, 0, n - 1));
    var j = Math.min(n - 1, i + 1);
    var a = clamp(fpos - i, 0, 1);
    return lerp(arr[i], arr[j], a);
  }

  // ------------------------------------------------------------- GLSL ------
  var FS_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  var ENV_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform int uFace;
uniform vec3 uZenith, uHorizon, uGround, uSunDir, uSunColor;
uniform float uStudio;
vec3 envColor(vec3 d) {
  d = normalize(d);
  float h = d.z;
  vec3 c;
  if (uStudio > 0.001) {
    c = mix(uHorizon, uZenith, smoothstep(0.0, 0.8, h));
    c = mix(uGround, c, smoothstep(-0.18, 0.02, h));
    float a = smoothstep(0.80, 0.985, d.z) * smoothstep(0.55, 0.10, abs(d.x + 0.20)) * smoothstep(0.95, 0.25, abs(d.y - 0.35));
    c += vec3(3.2, 3.2, 3.3) * a * uStudio;
    float b = smoothstep(0.66, 0.95, -d.x) * smoothstep(0.42, 0.10, abs(d.z - 0.25)) * smoothstep(0.85, 0.20, abs(d.y + 0.15));
    c += vec3(0.9, 1.2, 1.7) * b * uStudio;
    float rim = smoothstep(0.62, 0.94, d.y) * smoothstep(0.42, 0.08, abs(d.z - 0.32)) * smoothstep(0.9, 0.2, abs(d.x - 0.1));
    c += vec3(1.6, 1.35, 1.05) * rim * uStudio;
  } else {
    c = mix(uHorizon, uZenith, pow(clamp(h, 0.0, 1.0), 0.55));
    c = mix(uGround, c, smoothstep(-0.14, 0.02, h));
    vec3 hd = normalize(vec3(d.x, d.y, 0.06));
    vec3 hs = normalize(vec3(uSunDir.x, uSunDir.y, 0.06));
    c += uSunColor * pow(max(dot(hd, hs), 0.0), 7.0) * 0.11 * smoothstep(-0.02, 0.10, h);
  }
  float sd = max(dot(d, uSunDir), 0.0);
  c += uSunColor * (pow(sd, 900.0) * 1.8 + pow(sd, 24.0) * 0.055 + pow(sd, 4.0) * 0.015);
  return c;
}
void main() {
  vec2 p = vUv * 2.0 - 1.0;
  vec3 d;
  if (uFace == 0) d = vec3(1.0, -p.y, -p.x);
  else if (uFace == 1) d = vec3(-1.0, -p.y, p.x);
  else if (uFace == 2) d = vec3(p.x, 1.0, p.y);
  else if (uFace == 3) d = vec3(p.x, -1.0, -p.y);
  else if (uFace == 4) d = vec3(p.x, -p.y, 1.0);
  else d = vec3(-p.x, -p.y, -1.0);
  fragColor = vec4(envColor(d), 1.0);
}`;

  var SKY_FS = `#version 300 es
precision highp float;
precision highp samplerCube;
in vec2 vUv;
out vec4 fragColor;
uniform samplerCube uEnvMap;
uniform vec3 uCamFwd, uCamRight, uCamUp;
uniform float uTanHalf, uAspect;
void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 dir = normalize(uCamFwd + uCamRight * (ndc.x * uTanHalf * uAspect) + uCamUp * (ndc.y * uTanHalf));
  fragColor = vec4(textureLod(uEnvMap, dir, 0.0).rgb, 1.0);
}`;

  var PBR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aCenter;
layout(location = 3) in vec4 aQuat;
layout(location = 4) in vec3 aScale;
layout(location = 5) in float aMat;
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vNormal;
out vec3 vLocal;
out float vMat;
vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
void main() {
  vec3 local = aPos * aScale;
  vec3 world = aCenter + qrot(aQuat, local);
  vWorld = world;
  vNormal = normalize(qrot(aQuat, aNormal / max(abs(aScale), vec3(0.0001))));
  vLocal = aPos;
  vMat = aMat;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

  var PBR_FS = `#version 300 es
precision highp float;
precision highp samplerCube;
precision highp sampler2DShadow;
in vec3 vWorld;
in vec3 vNormal;
in vec3 vLocal;
in float vMat;
out vec4 fragColor;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec4 uAlbedo[8];
uniform vec4 uParams[8];
uniform samplerCube uEnvMap;
uniform float uEnvMaxLod;
uniform sampler2DShadow uShadowMap;
uniform mat4 uLightViewProj;
uniform vec2 uShadowTexel;
uniform vec3 uFogColor;
uniform float uFogDensity;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    s += a * noise2(p);
    p = p * 2.03 + vec2(7.1, 3.3);
    a *= 0.5;
  }
  return s;
}
vec3 applyPattern(vec3 base, int pattern, float scale, float seed, vec3 local, vec3 world, vec3 N) {
  if (pattern == 1) {
    vec2 uv;
    if (abs(N.z) > 0.55) uv = local.xy;
    else if (abs(N.x) > 0.55) uv = vec2(local.y, local.z);
    else uv = vec2(local.x, local.z);
    uv = uv * 0.5 + 0.5;
    float n = 5.0 * max(1.0, floor(scale));
    float along = uv.x * n + seed * 3.1;
    float plank = floor(along);
    float seam = smoothstep(0.0, 0.06, fract(along)) * (1.0 - smoothstep(0.94, 1.0, fract(along)));
    float grain = fbm(vec2(along * 7.0 + seed, uv.y * 24.0 + seed * 2.0));
    float rings = 0.5 + 0.5 * sin(uv.y * 34.0 + grain * 8.0 + plank * 4.1 + seed);
    float shade = 0.72 + 0.28 * rings + 0.22 * (grain - 0.5);
    shade *= 0.86 + 0.24 * hash21(vec2(plank * 7.0 + seed, seed * 3.1));
    shade *= mix(0.35, 1.0, seam);
    return base * shade * 1.15;
  }
  if (pattern == 2) {
    vec2 w = world.xy;
    float mott = fbm(w * 0.55 + vec2(seed, 1.7));
    float fine = noise2(w * 7.0 + 13.0);
    float speck = hash21(floor(w * 55.0));
    vec2 f = abs(fract(w / 2.4 + 0.5) - 0.5);
    float seam = 1.0 - smoothstep(0.0, 0.012, min(f.x, f.y));
    float shade = 0.78 + 0.34 * mott + 0.10 * fine + 0.06 * (speck - 0.5);
    shade *= 1.0 - 0.38 * seam;
    return base * shade;
  }
  return base;
}
float shadowFactor(vec3 world, vec3 N) {
  vec4 lp = uLightViewProj * vec4(world + N * 0.045, 1.0);
  vec3 p = lp.xyz * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
  float bias = 0.0024;
  float sum = 0.0;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      sum += texture(uShadowMap, vec3(p.xy + vec2(float(i), float(j)) * uShadowTexel * 1.15, p.z - bias));
    }
  }
  return sum / 25.0;
}
float NDF(float NdotH, float a) {
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * d * d);
}
float V_SmithGGX(float NdotV, float NdotL, float a) {
  float a2 = a * a;
  float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
  float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
  return 0.5 / (gv + gl + 0.00001);
}
void main() {
  int mi = int(vMat + 0.5);
  vec3 base = uAlbedo[mi].rgb;
  float metallic = uAlbedo[mi].a;
  float rough = clamp(uParams[mi].x, 0.045, 1.0);
  int pattern = int(uParams[mi].y + 0.5);
  vec3 N = normalize(vNormal);
  base = applyPattern(base, pattern, uParams[mi].z, uParams[mi].w, vLocal, vWorld, N);
  vec3 V = normalize(uCamPos - vWorld);
  vec3 L = normalize(uSunDir);
  vec3 H = normalize(V + L);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.0001);
  float NdotH = max(dot(N, H), 0.0);
  float VdotH = max(dot(V, H), 0.0);
  vec3 F0 = mix(vec3(0.04), base, metallic);
  float a = rough * rough;
  float D = NDF(NdotH, a);
  float Vis = V_SmithGGX(NdotV, NdotL, a);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
  float shadow = shadowFactor(vWorld, N);
  vec3 direct = (base * (1.0 - F) * (1.0 - metallic) * 0.31830989 + D * Vis * F) * uSunColor * NdotL * shadow;

  vec3 R = reflect(-V, N);
  vec3 envSpec = textureLod(uEnvMap, R, rough * uEnvMaxLod).rgb;
  vec3 envDiff = textureLod(uEnvMap, N, max(uEnvMaxLod - 1.5, 0.0)).rgb;
  vec3 Fenv = F0 + (max(vec3(1.0 - rough) * 0.60, F0) - F0) * pow(1.0 - NdotV, 5.0);
  vec3 ibl = envDiff * base * (1.0 - metallic) * 0.35 + envSpec * Fenv * (1.0 - 0.55 * rough);
  vec3 color = direct + ibl;

  float dist = length(vWorld - uCamPos);
  float fog = 1.0 - exp(-uFogDensity * dist);
  color = mix(color, uFogColor, clamp(fog, 0.0, 0.85));
  fragColor = vec4(color, 1.0);
}`;

  var SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 2) in vec3 aCenter;
layout(location = 3) in vec4 aQuat;
layout(location = 4) in vec3 aScale;
uniform mat4 uLightViewProj;
vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
void main() {
  vec3 world = aCenter + qrot(aQuat, aPos * aScale);
  gl_Position = uLightViewProj * vec4(world, 1.0);
}`;

  var SHADOW_FS = `#version 300 es
precision highp float;
void main() {}`;

  var FLUID_VS = `#version 300 es
precision highp float;
precision highp sampler2D;
layout(location = 0) in vec2 aQuad;
uniform sampler2D uPosTex;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uFrame;
uniform float uRadius;
out vec2 vQuad;
out vec3 vCenterView;
out float vRadius;
out float vSpeed;
void main() {
  int id = gl_InstanceID;
  ivec2 size = textureSize(uPosTex, 0);
  int f0 = int(floor(uFrame));
  int f1 = min(f0 + 1, size.y - 1);
  float a = fract(uFrame);
  vec4 p0 = texelFetch(uPosTex, ivec2(id, f0), 0);
  vec4 p1 = texelFetch(uPosTex, ivec2(id, f1), 0);
  vec3 world = mix(p0.xyz, p1.xyz, a);
  vSpeed = mix(p0.w, p1.w, a);
  vec3 vc = (uView * vec4(world, 1.0)).xyz;
  vc.xy += aQuad * uRadius;
  vCenterView = vc;
  vQuad = aQuad;
  vRadius = uRadius;
  gl_Position = uProj * vec4(vc, 1.0);
}`;

  var FLUID_DEPTH_FS = `#version 300 es
precision highp float;
in vec2 vQuad;
in vec3 vCenterView;
in float vRadius;
uniform mat4 uProj;
void main() {
  float r2 = dot(vQuad, vQuad);
  if (r2 > 1.0) discard;
  float z = sqrt(1.0 - r2) * vRadius;
  vec4 clip = uProj * vec4(vCenterView + vec3(0.0, 0.0, z), 1.0);
  gl_FragDepth = 0.5 + 0.5 * clip.z / clip.w;
}`;

  var FLUID_THICK_FS = `#version 300 es
precision highp float;
in vec2 vQuad;
in float vRadius;
in float vSpeed;
uniform vec2 uFoamRange;
out vec4 fragColor;
void main() {
  float r2 = dot(vQuad, vQuad);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);
  float edge = smoothstep(1.0, 0.72, r);
  float chord = 2.0 * sqrt(1.0 - r2) * vRadius;
  float foam = smoothstep(uFoamRange.x, uFoamRange.y, vSpeed);
  fragColor = vec4(chord * edge, chord * edge * foam, 0.0, 1.0);
}`;

  var FLUID_SMOOTH_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSource;
uniform vec2 uTexel;
uniform vec2 uDir;
uniform float uNear, uFar, uRangeSigma, uSourceLinear;
float linearFromDepth(float d) {
  float z = d * 2.0 - 1.0;
  return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear));
}
float readDepth(vec2 uv, out float valid) {
  vec4 s = texture(uSource, uv);
  if (uSourceLinear > 0.5) {
    valid = s.g;
    return s.r;
  }
  valid = s.r < 0.99999 ? 1.0 : 0.0;
  return valid > 0.5 ? linearFromDepth(s.r) : 0.0;
}
void main() {
  float vc;
  float zc = readDepth(vUv, vc);
  if (vc < 0.5) { fragColor = vec4(0.0); return; }
  float sum = 0.0;
  float wsum = 0.0;
  for (int i = -4; i <= 4; i++) {
    float fi = float(i);
    float v;
    float z = readDepth(vUv + uDir * uTexel * fi * 3.0, v);
    if (v < 0.5) continue;
    float w = exp(-(fi * fi) / 8.0) * exp(-((z - zc) * (z - zc)) / (2.0 * uRangeSigma * uRangeSigma));
    sum += z * w;
    wsum += w;
  }
  float zout = wsum > 0.0001 ? sum / wsum : zc;
  fragColor = vec4(zout, 1.0, 0.0, 1.0);
}`;

  var FLUID_COMPOSITE_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
precision highp samplerCube;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uOpaque, uOpaqueDepth, uSmooth, uThick;
uniform samplerCube uEnvMap;
uniform vec3 uCamPos, uCamRight, uCamUp, uCamFwd;
uniform float uTanHalf, uAspect, uNear, uFar;
uniform vec3 uSunDir, uSunColor;
uniform vec3 uWaterSigma, uDeepColor;
uniform float uFoamGain, uRefrStrength;
float linearFromDepth(float d) {
  float z = d * 2.0 - 1.0;
  return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear));
}
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
void main() {
  vec3 opaque = texture(uOpaque, vUv).rgb;
  float dOraw = texture(uOpaqueDepth, vUv).r;
  float dO = dOraw < 0.99999 ? linearFromDepth(dOraw) : 100000.0;
  vec4 sm = texture(uSmooth, vUv);
  if (sm.g < 0.5) { fragColor = vec4(opaque, 1.0); return; }
  float dF = sm.r;
  if (dF > dO) { fragColor = vec4(opaque, 1.0); return; }

  vec2 ndc = vUv * 2.0 - 1.0;
  vec2 texel = 1.0 / vec2(textureSize(uSmooth, 0));
  vec2 o = texel * 2.0;
  vec4 sL = texture(uSmooth, vUv - vec2(o.x, 0.0));
  vec4 sR = texture(uSmooth, vUv + vec2(o.x, 0.0));
  vec4 sD = texture(uSmooth, vUv - vec2(0.0, o.y));
  vec4 sU = texture(uSmooth, vUv + vec2(0.0, o.y));
  float dL = sL.g > 0.5 ? sL.r : dF;
  float dR = sR.g > 0.5 ? sR.r : dF;
  float dD = sD.g > 0.5 ? sD.r : dF;
  float dU = sU.g > 0.5 ? sU.r : dF;
  float kx = uTanHalf * uAspect;
  vec3 pC = vec3(ndc.x * dF * kx, ndc.y * dF * uTanHalf, -dF);
  vec3 pL = vec3((ndc.x - 2.0 * o.x) * dL * kx, ndc.y * dL * uTanHalf, -dL);
  vec3 pR = vec3((ndc.x + 2.0 * o.x) * dR * kx, ndc.y * dR * uTanHalf, -dR);
  vec3 pD = vec3(ndc.x * dD * kx, (ndc.y - 2.0 * o.y) * dD * uTanHalf, -dD);
  vec3 pU = vec3(ndc.x * dU * kx, (ndc.y + 2.0 * o.y) * dU * uTanHalf, -dU);
  vec3 Nv = normalize(cross(pR - pL, pU - pD));
  if (Nv.z < 0.0) Nv = -Nv;
  vec3 Nw = normalize(uCamRight * Nv.x + uCamUp * Nv.y - uCamFwd * Nv.z);
  vec3 Pw = uCamPos + uCamFwd * dF + uCamRight * (ndc.x * dF * kx) + uCamUp * (ndc.y * dF * uTanHalf);
  vec3 Vw = normalize(uCamPos - Pw);
  vec3 L = normalize(uSunDir);
  float NdotL = max(dot(Nw, L), 0.0);
  float NdotV = max(dot(Nw, Vw), 0.0);

  vec4 thickS = texture(uThick, vUv);
  float thick = max(thickS.r, 0.0);
  vec3 trans = exp(-uWaterSigma * thick);
  vec2 offs = vec2(Nv.x / uAspect, Nv.y) * (uRefrStrength / max(dF, 0.35));
  vec2 uvR = clamp(vUv + offs, vec2(0.002), vec2(0.998));
  vec3 refr = texture(uOpaque, uvR).rgb;
  vec3 body = refr * trans + uDeepColor * (1.0 - exp(-thick * 1.4));

  vec3 R = reflect(-Vw, Nw);
  vec3 refl = textureLod(uEnvMap, R, 0.45).rgb;
  float F = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);
  vec3 H = normalize(L + Vw);
  float NdotH = max(dot(Nw, H), 0.0);
  float a = 0.012;
  float a2 = a * a;
  float dd = NdotH * NdotH * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159265 * dd * dd);
  vec3 glint = uSunColor * (D * 0.02 * NdotL * 0.085);
  vec3 water = mix(body, refl, F) + glint;

  float ratio = thickS.g / max(thickS.r, 0.0001);
  float foamNoise = noise2(Pw.xy * 38.0 + Pw.z * 17.0);
  float foam = smoothstep(0.34, 0.92, ratio * uFoamGain + (foamNoise - 0.5) * 0.55);
  vec3 foamLight = uSunColor * (0.10 + 0.26 * NdotL) + vec3(0.10, 0.12, 0.16);
  vec3 foamCol = vec3(0.90, 0.94, 0.98) * foamLight;
  water = mix(water, foamCol, foam * 0.85);

  float edge = 1.0;
  if (dO < 100000.0) edge = smoothstep(0.0, 0.035, dO - dF);
  edge *= smoothstep(0.05, 0.22, dF);
  fragColor = vec4(mix(opaque, water, edge), 1.0);
}`;


  var GAS_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp samplerCube;
in vec2 vUv;
out vec4 fragColor;
uniform sampler3D uFieldA;
uniform sampler3D uFieldB;
uniform samplerCube uEnvMap;
uniform vec3 uCamPos, uCamRight, uCamUp, uCamFwd;
uniform float uTanHalf, uAspect;
uniform vec3 uExtentMin, uExtentMax, uGrid;
uniform vec2 uDensityRange, uPressureRange, uTempRange, uFuelRange, uProductsRange, uSchliRange;
uniform float uFrame, uFrameCount, uBgWeight, uFireBounce, uPressureRef;
uniform int uMode, uSteps;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float frameZ(float f, float z) {
  return (f * (uGrid.z + 2.0) + 1.0 + z * uGrid.z) / (uFrameCount * (uGrid.z + 2.0));
}
struct Fields {
  float density;
  float pressure;
  float temperature;
  float fuel;
  float products;
};
Fields readFields(vec3 p, float f) {
  float f0 = floor(f);
  float f1 = min(f0 + 1.0, uFrameCount - 1.0);
  float a = fract(f);
  vec4 a0 = texture(uFieldA, vec3(p.x, p.y, frameZ(f0, p.z)));
  vec4 a1 = texture(uFieldA, vec3(p.x, p.y, frameZ(f1, p.z)));
  vec4 A = mix(a0, a1, a);
  float b0 = texture(uFieldB, vec3(p.x, p.y, frameZ(f0, p.z))).r;
  float b1 = texture(uFieldB, vec3(p.x, p.y, frameZ(f1, p.z))).r;
  Fields F;
  F.density = mix(uDensityRange.x, uDensityRange.y, A.r);
  F.pressure = mix(uPressureRange.x, uPressureRange.y, A.g);
  F.temperature = mix(uTempRange.x, uTempRange.y, A.b);
  F.fuel = mix(uFuelRange.x, uFuelRange.y, A.a);
  F.products = mix(uProductsRange.x, uProductsRange.y, mix(b0, b1, a));
  return F;
}
float readDensity(vec3 p, float f) {
  float f0 = floor(f);
  float f1 = min(f0 + 1.0, uFrameCount - 1.0);
  float a = fract(f);
  float d0 = texture(uFieldA, vec3(p.x, p.y, frameZ(f0, p.z))).r;
  float d1 = texture(uFieldA, vec3(p.x, p.y, frameZ(f1, p.z))).r;
  return mix(d0, d1, a);
}
float planck(float nm, float T) {
  float l = nm * 1e-9;
  return 1.0 / (pow(l, 5.0) * (exp(0.01438777 / (l * max(T, 200.0))) - 1.0));
}
vec3 blackbody(float T) {
  vec3 b = vec3(planck(610.0, T), planck(550.0, T), planck(465.0, T));
  return b / max(b.r, max(b.g, b.b));
}
vec3 rampIce(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.015, 0.035, 0.065), vec3(0.15, 0.29, 0.44), smoothstep(0.0, 0.35, t));
  c = mix(c, vec3(0.56, 0.74, 0.86), smoothstep(0.35, 0.70, t));
  c = mix(c, vec3(1.0, 0.95, 0.82), smoothstep(0.70, 1.0, t));
  return c;
}
vec3 rampInferno(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.02, 0.01, 0.05), vec3(0.22, 0.05, 0.32), smoothstep(0.0, 0.25, t));
  c = mix(c, vec3(0.63, 0.13, 0.35), smoothstep(0.25, 0.50, t));
  c = mix(c, vec3(0.92, 0.40, 0.10), smoothstep(0.50, 0.75, t));
  c = mix(c, vec3(0.98, 0.92, 0.55), smoothstep(0.75, 1.0, t));
  return c;
}
vec3 background(vec3 ro, vec3 rd) {
  vec3 bg = textureLod(uEnvMap, rd, 0.0).rgb;
  if (rd.z < -0.001) {
    float t = -ro.z / rd.z;
    if (t > 0.0) {
      vec3 p = ro + rd * t;
      float r = length(p.xy - vec2(0.5, 0.5));
      float fade = exp(-r * r * 0.075);
      vec2 q = abs(fract(p.xy * 2.0 + 0.5) - 0.5);
      float line = 1.0 - smoothstep(0.0, 0.014, min(q.x, q.y));
      vec3 floorCol = vec3(0.030, 0.029, 0.034) * (0.55 + 0.45 * fade);
      floorCol += vec3(0.34, 0.27, 0.20) * line * fade * 0.32;
      floorCol += vec3(0.40, 0.14, 0.04) * exp(-r * r * 0.22) * 0.35 * uFireBounce;
      float fog = 1.0 - exp(-t * 0.45);
      bg = mix(floorCol, bg, fog);
    }
  }
  return bg;
}
void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uCamFwd + uCamRight * (ndc.x * uTanHalf * uAspect) + uCamUp * (ndc.y * uTanHalf));
  vec3 ro = uCamPos;
  vec3 bg = background(ro, rd);
  vec3 inv = 1.0 / rd;
  vec3 t0 = (uExtentMin - ro) * inv;
  vec3 t1 = (uExtentMax - ro) * inv;
  vec3 tmn = min(t0, t1);
  vec3 tmx = max(t0, t1);
  float tn = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
  float tf = min(min(tmx.x, tmx.y), tmx.z);
  if (tf <= tn) { fragColor = vec4(bg * uBgWeight, 1.0); return; }
  vec3 ext = uExtentMax - uExtentMin;
  vec3 cell = ext / uGrid;
  float span = tf - tn;
  float ds = span / float(max(uSteps, 1));
  float t = tn + hash12(gl_FragCoord.xy) * ds;
  vec3 L = vec3(0.0);
  vec3 T = vec3(1.0);
  for (int i = 0; i < 128; i++) {
    if (i >= uSteps) break;
    vec3 p = ro + rd * t;
    vec3 uvw = clamp((p - uExtentMin) / ext, 0.0, 1.0);
    if (uMode == 0) {
      Fields F = readFields(uvw, uFrame);
      float dn = clamp((F.density - uDensityRange.x) / max(uDensityRange.y - uDensityRange.x, 1e-6), 0.0, 1.0);
      float fn = clamp((F.fuel - uFuelRange.x) / max(uFuelRange.y - uFuelRange.x, 1e-6), 0.0, 1.0);
      float pdn = clamp((F.products - uProductsRange.x) / max(uProductsRange.y - uProductsRange.x, 1e-6), 0.0, 1.0);
      float Tk = F.temperature;
      vec3 bb = blackbody(Tk);
      float em = pow(clamp((Tk - 300.0) / 1800.0, 0.0, 1.6), 2.2) * 55.0 * (0.25 + 0.75 * max(pdn, 0.45 * fn));
      float soot = clamp(pdn * 1.5 + fn * 0.25, 0.0, 1.8);
      float sigma = 2.2 * soot + 0.25 * dn + 0.0001;
      L += T * bb * em * ds;
      T *= exp(-sigma * vec3(1.0, 0.95, 0.86) * ds);
    } else if (uMode == 1) {
      vec3 hx = vec3(1.0 / uGrid.x, 0.0, 0.0);
      vec3 hy = vec3(0.0, 1.0 / uGrid.y, 0.0);
      vec3 hz = vec3(0.0, 0.0, 1.0 / uGrid.z);
      float dxp = readDensity(clamp(uvw + hx, 0.0, 1.0), uFrame);
      float dxm = readDensity(clamp(uvw - hx, 0.0, 1.0), uFrame);
      float dyp = readDensity(clamp(uvw + hy, 0.0, 1.0), uFrame);
      float dym = readDensity(clamp(uvw - hy, 0.0, 1.0), uFrame);
      float dzp = readDensity(clamp(uvw + hz, 0.0, 1.0), uFrame);
      float dzm = readDensity(clamp(uvw - hz, 0.0, 1.0), uFrame);
      vec3 grad = vec3((dxp - dxm) / (2.0 * cell.x), (dyp - dym) / (2.0 * cell.y), (dzp - dzm) / (2.0 * cell.z));
      float mag = length(grad);
      float q = clamp(mag / max(uSchliRange.y, 1e-7), 0.0, 1.0);
      L += rampIce(q) * (0.03 + 2.2 * pow(q, 1.55)) * ds * 30.0;
      T *= exp(-0.30 * q * ds * 30.0);
    } else {
      Fields F = readFields(uvw, uFrame);
      float dn = clamp((F.density - uDensityRange.x) / max(uDensityRange.y - uDensityRange.x, 1e-6), 0.0, 1.0);
      float q = clamp((log(max(F.pressure, 1.0)) - log(uPressureRange.x)) / max(log(uPressureRange.y) - log(uPressureRange.x), 1e-6), 0.0, 1.0);
      float over = clamp((F.pressure - uPressureRef) / max(0.22 * uPressureRange.y - uPressureRef, 1.0), 0.0, 1.0);
      vec3 col = rampInferno(q);
      float em = 0.015 + 2.6 * pow(over, 0.85);
      L += T * col * em * ds * (0.35 + 0.65 * dn) * 3.0;
      T *= exp(-vec3(0.22 * dn + 0.7 * over) * ds * 1.2);
    }
    if (max(T.r, max(T.g, T.b)) < 0.012) break;
    t += ds;
  }
  fragColor = vec4(bg * uBgWeight * T + L, 1.0);
}`;

  var WEATHER_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp samplerCube;
in vec2 vUv;
out vec4 fragColor;
uniform sampler3D uFields;
uniform samplerCube uEnvMap;
uniform vec3 uCamPos, uCamRight, uCamUp, uCamFwd;
uniform float uTanHalf, uAspect;
uniform vec3 uExtentMin, uExtentMax, uGrid;
uniform vec2 uSmokeRange, uCloudRange, uRainRange;
uniform float uFrame, uFrameCount, uBgWeight, uAmbient;
uniform int uMode, uSteps;
uniform vec3 uSunDir, uSunColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec4 sampleFields(vec3 p, float f) {
  float f0 = floor(f);
  float f1 = min(f0 + 1.0, uFrameCount - 1.0);
  float a = fract(f);
  float D = uFrameCount * (uGrid.z + 2.0);
  vec4 v0 = texture(uFields, vec3(p.x, p.y, (f0 * (uGrid.z + 2.0) + 1.0 + p.z * uGrid.z) / D));
  vec4 v1 = texture(uFields, vec3(p.x, p.y, (f1 * (uGrid.z + 2.0) + 1.0 + p.z * uGrid.z) / D));
  return mix(v0, v1, a);
}
vec3 speciesExt(vec4 f, int mode) {
  float smoke = mix(uSmokeRange.x, uSmokeRange.y, f.r);
  float cloud = mix(uCloudRange.x, uCloudRange.y, f.g);
  float rain = mix(uRainRange.x, uRainRange.y, f.b);
  float eS = (mode == 0 || mode == 3) ? smoke * 0.04 : 0.0;
  float eC = (mode == 0 || mode == 1) ? cloud * 110.0 : 0.0;
  float eR = (mode == 0 || mode == 2) ? rain * 2500.0 : 0.0;
  return vec3(eS, eC, eR);
}
float hg(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (12.5663706 * pow(max(1.0 + g2 - 2.0 * g * c, 0.0001), 1.5));
}
void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uCamFwd + uCamRight * (ndc.x * uTanHalf * uAspect) + uCamUp * (ndc.y * uTanHalf));
  vec3 ro = uCamPos;
  vec3 bg = textureLod(uEnvMap, rd, 0.0).rgb;
  vec3 inv = 1.0 / rd;
  vec3 t0 = (uExtentMin - ro) * inv;
  vec3 t1 = (uExtentMax - ro) * inv;
  vec3 tmn = min(t0, t1);
  vec3 tmx = max(t0, t1);
  float tn = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
  float tf = min(min(tmx.x, tmx.y), tmx.z);
  if (tf <= tn) { fragColor = vec4(bg * uBgWeight, 1.0); return; }
  vec3 ext = uExtentMax - uExtentMin;
  float span = tf - tn;
  float ds = span / float(max(uSteps, 1));
  float t = tn + hash12(gl_FragCoord.xy) * ds;
  vec3 L = vec3(0.0);
  vec3 T = vec3(1.0);
  float lstep = length(ext) * 0.085;
  vec3 skyAmb = textureLod(uEnvMap, vec3(0.0, 0.0, 1.0), 6.0).rgb * 0.75 + vec3(uAmbient + 0.06, uAmbient + 0.085, uAmbient + 0.12);
  for (int i = 0; i < 128; i++) {
    if (i >= uSteps) break;
    vec3 p = ro + rd * t;
    vec3 uvw = clamp((p - uExtentMin) / ext, 0.0, 1.0);
    vec4 f = sampleFields(uvw, uFrame);
    vec3 e = speciesExt(f, uMode);
    float ex = e.x + e.y + e.z;
    if (ex > 0.0000001) {
      vec3 scat = e.x * vec3(0.42, 0.38, 0.33) + e.y * vec3(0.97, 0.98, 1.0) + e.z * vec3(0.58, 0.70, 0.88);
      float g = (e.x * 0.35 + e.y * 0.70 + e.z * 0.82) / ex;
      float od = 0.0;
      for (int j = 0; j < 4; j++) {
        vec3 lp = p + uSunDir * (lstep * (float(j) + 0.5));
        vec3 lu = (lp - uExtentMin) / ext;
        if (lu.x < 0.0 || lu.x > 1.0 || lu.y < 0.0 || lu.y > 1.0 || lu.z < 0.0 || lu.z > 1.0) break;
        vec3 le = speciesExt(sampleFields(clamp(lu, 0.0, 1.0), uFrame), uMode);
        od += (le.x + le.y + le.z) * lstep;
      }
      float lightT = exp(-od);
      float phase = hg(dot(rd, uSunDir), g);
      vec3 sun = uSunColor * phase * lightT * 2.4;
      vec3 scatter = (scat / ex) * (sun + skyAmb) * 1.08;
      float a = 1.0 - exp(-ex * ds);
      L += T * a * scatter;
      T *= exp(-ex * ds);
    }
    if (max(T.r, max(T.g, T.b)) < 0.012) break;
    t += ds;
  }
  fragColor = vec4(bg * uBgWeight * T + L, 1.0);
}`;

  var BLOOM_EXTRACT_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform float uThreshold;
void main() {
  vec3 c = texture(uSrc, vUv).rgb;
  float br = max(c.r, max(c.g, c.b));
  float w = max(br - uThreshold, 0.0) / max(br, 1e-5);
  c = min(c * w, vec3(24.0));
  fragColor = vec4(c, 1.0);
}`;

  var BLUR_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform vec2 uDir;
void main() {
  float w[5];
  w[0] = 0.227027;
  w[1] = 0.1945946;
  w[2] = 0.1216216;
  w[3] = 0.054054;
  w[4] = 0.016216;
  vec3 c = texture(uSrc, vUv).rgb * w[0];
  for (int i = 1; i < 5; i++) {
    c += texture(uSrc, vUv + uDir * float(i)).rgb * w[i];
    c += texture(uSrc, vUv - uDir * float(i)).rgb * w[i];
  }
  fragColor = vec4(c, 1.0);
}`;

  var TONEMAP_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uHdr;
uniform sampler2D uBloom;
uniform float uExposure, uBloomStrength, uVignette;
vec3 aces(vec3 x) {
  const mat3 m1 = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 m2 = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  vec3 v = m1 * x;
  vec3 a = v * (v + 0.0245786) - 0.000090537;
  vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return clamp(m2 * (a / b), 0.0, 1.0);
}
vec3 srgb(vec3 c) {
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(0.41666667)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
void main() {
  vec3 c = texture(uHdr, vUv).rgb;
  vec3 b = texture(uBloom, vUv).rgb;
  c += b * uBloomStrength;
  c *= uExposure;
  c = aces(c);
  vec2 q = vUv - 0.5;
  float vig = 1.0 - uVignette * smoothstep(0.28, 0.95, dot(q, q) * 2.0);
  c *= vig;
  c = srgb(clamp(c, 0.0, 1.0));
  c += (hash12(gl_FragCoord.xy) - 0.5) * (1.0 / 255.0);
  fragColor = vec4(c, 1.0);
}`;

  var FXAA_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform vec2 uTexel;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
  vec3 rgbM = texture(uSrc, vUv).rgb;
  float lumaM = luma(rgbM);
  float lumaNW = luma(texture(uSrc, vUv + vec2(-1.0, -1.0) * uTexel).rgb);
  float lumaNE = luma(texture(uSrc, vUv + vec2(1.0, -1.0) * uTexel).rgb);
  float lumaSW = luma(texture(uSrc, vUv + vec2(-1.0, 1.0) * uTexel).rgb);
  float lumaSE = luma(texture(uSrc, vUv + vec2(1.0, 1.0) * uTexel).rgb);
  float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  float range = lumaMax - lumaMin;
  if (range < max(0.0312, lumaMax * 0.125)) { fragColor = vec4(rgbM, 1.0); return; }
  vec2 dir;
  dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
  dir.y = ((lumaNW + lumaSW) - (lumaNE + lumaSE));
  float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
  float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
  dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * uTexel;
  vec3 rgbA = 0.5 * (texture(uSrc, vUv + dir * (1.0 / 3.0 - 0.5)).rgb + texture(uSrc, vUv + dir * (2.0 / 3.0 - 0.5)).rgb);
  vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(uSrc, vUv + dir * -0.5).rgb + texture(uSrc, vUv + dir * 0.5).rgb);
  float lumaB = luma(rgbB);
  fragColor = vec4((lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB, 1.0);
}`;


  // ------------------------------------------------------------- WebGL -----
  var SHADERS = {
    env: [FS_VS, ENV_FS],
    sky: [FS_VS, SKY_FS],
    pbr: [PBR_VS, PBR_FS],
    shadow: [SHADOW_VS, SHADOW_FS],
    fluid: [FLUID_VS, FLUID_DEPTH_FS],
    fluidThick: [FLUID_VS, FLUID_THICK_FS],
    fluidSmooth: [FS_VS, FLUID_SMOOTH_FS],
    fluidComposite: [FS_VS, FLUID_COMPOSITE_FS],
    gas: [FS_VS, GAS_FS],
    weather: [FS_VS, WEATHER_FS],
    bloomExtract: [FS_VS, BLOOM_EXTRACT_FS],
    blur: [FS_VS, BLUR_FS],
    tonemap: [FS_VS, TONEMAP_FS],
    fxaa: [FS_VS, FXAA_FS]
  };

  var QUALITY = {
    low: { scale: 0.7, steps: 48, shadow: 1024 },
    medium: { scale: 1.0, steps: 80, shadow: 2048 },
    high: { scale: 1.25, steps: 112, shadow: 2048 }
  };

  function compileShader(gl, type, source, label) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      var log = gl.getShaderInfoLog(sh) || 'unknown compile error';
      gl.deleteShader(sh);
      throw new Error('Shader compile failed [' + label + ']: ' + log);
    }
    return sh;
  }

  function createProgram(gl, name, vsSource, fsSource) {
    var vs = compileShader(gl, gl.VERTEX_SHADER, vsSource, name + '.vert');
    var fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource, name + '.frag');
    var prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      var log = gl.getProgramInfoLog(prog) || 'unknown link error';
      gl.deleteProgram(prog);
      throw new Error('Program link failed [' + name + ']: ' + log);
    }
    var cache = {};
    var u = new Proxy({}, {
      get: function (target, prop) {
        if (typeof prop !== 'string') return undefined;
        if (!(prop in cache)) cache[prop] = gl.getUniformLocation(prog, prop);
        return cache[prop];
      }
    });
    return { name: name, prog: prog, u: u };
  }

  function makeTexture2D(gl, w, h, internal, format, type, filter) {
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  function makeDepthTexture(gl, w, h, compare) {
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, w, h, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, compare ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, compare ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (compare) {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  function makeFramebuffer(gl, colorTex, depthTex, label) {
    var fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    if (colorTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);
    if (depthTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex, 0);
    if (!colorTex) {
      gl.drawBuffers([gl.NONE]);
      gl.readBuffer(gl.NONE);
    }
    var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error('Framebuffer incomplete [' + label + ']: 0x' + status.toString(16));
    }
    return fb;
  }

  function makeColorTarget(gl, w, h, filter, withDepth, label) {
    var color = makeTexture2D(gl, w, h, gl.RGBA16F, gl.RGBA, gl.FLOAT, filter);
    var depth = withDepth ? makeDepthTexture(gl, w, h, false) : null;
    var fb = makeFramebuffer(gl, color, depth, label || 'color');
    return { fb: fb, color: color, depth: depth, w: w, h: h };
  }

  function makeLdrTarget(gl, w, h) {
    var color = makeTexture2D(gl, w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
    var fb = makeFramebuffer(gl, color, null, 'ldr');
    return { fb: fb, color: color, depth: null, w: w, h: h };
  }

  function bindTarget(gl, target) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.viewport(0, 0, target.w, target.h);
  }

  function b64Bytes(b64) {
    var bin = atob(b64);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function decodeU16(blob) {
    var bytes = b64Bytes(blob.data);
    if (bytes.byteLength !== blob.count * 2) throw new Error('packed u16 buffer has the wrong size');
    return new Uint16Array(bytes.buffer, bytes.byteOffset, blob.count);
  }

  function decodeU8(blob) {
    var bytes = b64Bytes(blob.data);
    if (bytes.byteLength !== blob.count) throw new Error('packed u8 buffer has the wrong size');
    return bytes;
  }

  function decodeF32(blob) {
    var bytes = b64Bytes(blob.data);
    if (bytes.byteLength !== blob.count * 4) throw new Error('packed f32 buffer has the wrong size');
    return new Float32Array(bytes.buffer, bytes.byteOffset, blob.count);
  }

  function aspectAdjust(aspect) {
    return aspect < 1.25 ? Math.min(2.3, 1.25 / Math.max(0.35, aspect)) : 1.0;
  }

  function computeLightVP(sunDir, center, radius) {
    var d = v3norm(sunDir);
    var eye = [center[0] + d[0] * radius * 2.6, center[1] + d[1] * radius * 2.6, center[2] + d[2] * radius * 2.6];
    var view = mat4LookAt(eye, center, [0, 0, 1]);
    var proj = mat4Ortho(-radius, radius, -radius, radius, radius * 0.9, radius * 5.0);
    return mat4Mul(proj, view);
  }

  function phaseToTime(scene, phase) {
    var F = scene.times.length;
    var f = clamp(phase, 0, 1) * (F - 1);
    var i = Math.min(F - 2, Math.floor(f));
    return lerp(scene.times[i], scene.times[i + 1], f - i);
  }

  function createVolumeTexture(gl, blob, sourceChannels, singleChannel) {
    var shape = blob.shape;
    var F = shape[0], nz = shape[1], ny = shape[2], nx = shape[3], C = shape[4];
    if (C !== sourceChannels) throw new Error('volume channel count mismatch');
    var q = decodeU16(blob);
    var cells = nx * ny;
    if (q.length !== F * nz * cells * C) throw new Error('volume buffer length mismatch');
    var depth = F * (nz + 2);
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, tex);
    if (singleChannel) {
      var data1 = new Float32Array(cells * depth);
      for (var f = 0; f < F; f++) {
        for (var zz = 0; zz < nz + 2; zz++) {
          var zs = clamp(zz - 1, 0, nz - 1);
          var dst1 = (f * (nz + 2) + zz) * cells;
          var src1 = (f * nz + zs) * cells;
          for (var i = 0; i < cells; i++) data1[dst1 + i] = q[src1 + i] / 65535;
        }
      }
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.R16F, nx, ny, depth, 0, gl.RED, gl.FLOAT, data1);
    } else {
      var data4 = new Float32Array(cells * depth * 4);
      for (var f2 = 0; f2 < F; f2++) {
        for (var zz2 = 0; zz2 < nz + 2; zz2++) {
          var zs2 = clamp(zz2 - 1, 0, nz - 1);
          var dst4 = (f2 * (nz + 2) + zz2) * cells;
          var src4 = (f2 * nz + zs2) * cells;
          for (var i2 = 0; i2 < cells; i2++) {
            var o = (dst4 + i2) * 4;
            var s = (src4 + i2) * C;
            data4[o] = q[s] / 65535;
            data4[o + 1] = C > 1 ? q[s + 1] / 65535 : 0;
            data4[o + 2] = C > 2 ? q[s + 2] / 65535 : 0;
            data4[o + 3] = 1.0;
          }
        }
      }
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, nx, ny, depth, 0, gl.RGBA, gl.FLOAT, data4);
    }
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_3D, null);
    return tex;
  }

  function drawSky(renderer, ctx, width, height) {
    var gl = renderer.gl;
    var sky = renderer.programs.sky;
    gl.useProgram(sky.prog);
    gl.bindVertexArray(renderer.emptyVAO);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.depthMask(false);
    gl.viewport(0, 0, width, height);
    renderer.bindTex(0, gl.TEXTURE_CUBE_MAP, ctx.envMap);
    gl.uniform1i(sky.u.uEnvMap, 0);
    gl.uniform3fv(sky.u.uCamFwd, ctx.camera.fwd);
    gl.uniform3fv(sky.u.uCamRight, ctx.camera.right);
    gl.uniform3fv(sky.u.uCamUp, ctx.camera.up);
    gl.uniform1f(sky.u.uTanHalf, ctx.camera.tanHalf);
    gl.uniform1f(sky.u.uAspect, ctx.camera.aspect);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);
  }

  // ------------------------------------------------------------- Renderer --
  function Renderer(canvas, payload) {
    this.canvas = canvas;
    this.payload = payload;
    this.scenes = payload.scenes;
    this.sceneIndex = 0;
    var gl = canvas.getContext('webgl2', {
      antialias: false, alpha: false, depth: false, stencil: false,
      preserveDrawingBuffer: false, powerPreference: 'high-performance'
    });
    if (!gl) throw new Error('WebGL2 is not available in this browser or is disabled.');
    this.gl = gl;
    if (!gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) {
      throw new Error('Floating-point render targets (EXT_color_buffer_float) are not available on this GPU/driver.');
    }
    this.qualityName = 'medium';
    this.quality = QUALITY.medium;
    this.width = 0;
    this.height = 0;
    this.cssW = 0;
    this.cssH = 0;
    this.dpr = 1;
    this.envSize = 128;
    this.envMaxLod = Math.log2(this.envSize);
    this.shadowSize = this.quality.shadow;
    this.hdr = null;
    this.bloomA = null;
    this.bloomB = null;
    this.ldr = null;
    this.sceneObjs = [];
    this.envMaps = [];
    this.cameras = [];
    this.programs = {};
    for (var name in SHADERS) {
      this.programs[name] = createProgram(gl, name, SHADERS[name][0], SHADERS[name][1]);
    }
    this.emptyVAO = gl.createVertexArray();
    this.shadowTarget = this.buildShadowTarget();
  }

  Renderer.prototype.bindTex = function (unit, target, tex) {
    var gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(target, tex);
  };

  Renderer.prototype.buildShadowTarget = function () {
    var gl = this.gl;
    var size = this.shadowSize;
    var depth = makeDepthTexture(gl, size, size, true);
    var fb = makeFramebuffer(gl, null, depth, 'shadow');
    return { fb: fb, depth: depth, size: size };
  };

  Renderer.prototype.bakeEnv = function (env) {
    var gl = this.gl;
    var size = this.envSize;
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, tex);
    for (var f = 0; f < 6; f++) {
      gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA16F, size, size, 0, gl.RGBA, gl.FLOAT, null);
    }
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    var fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    var prog = this.programs.env;
    gl.useProgram(prog.prog);
    gl.uniform3fv(prog.u.uZenith, env.zenith);
    gl.uniform3fv(prog.u.uHorizon, env.horizon);
    gl.uniform3fv(prog.u.uGround, env.ground);
    gl.uniform3fv(prog.u.uSunDir, env.sunDir);
    gl.uniform3fv(prog.u.uSunColor, env.sunColor);
    gl.uniform1f(prog.u.uStudio, env.studio || 0);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.viewport(0, 0, size, size);
    gl.bindVertexArray(this.emptyVAO);
    for (var face = 0; face < 6; face++) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, tex, 0);
      var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Environment cubemap framebuffer incomplete: 0x' + status.toString(16));
      gl.uniform1i(prog.u.uFace, face);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, tex);
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
    gl.deleteFramebuffer(fb);
    gl.depthMask(true);
    return tex;
  };

  Renderer.prototype.resize = function (cssW, cssH, qualityName) {
    var gl = this.gl;
    this.qualityName = QUALITY[qualityName] ? qualityName : 'medium';
    this.quality = QUALITY[this.qualityName];
    if (this.quality.shadow !== this.shadowSize) {
      this.shadowSize = this.quality.shadow;
      this.shadowTarget = this.buildShadowTarget();
    }
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var scale = Math.min(dpr * this.quality.scale, 2560 / Math.max(1, cssW), 2560 / Math.max(1, cssH));
    var W = Math.max(2, Math.round(cssW * scale));
    var H = Math.max(2, Math.round(cssH * scale));
    this.cssW = cssW;
    this.cssH = cssH;
    this.dpr = dpr;
    if (W === this.width && H === this.height) {
      this.ensureCameras();
      return;
    }
    this.width = W;
    this.height = H;
    this.canvas.width = W;
    this.canvas.height = H;
    this.createTargets();
    for (var i = 0; i < this.sceneObjs.length; i++) {
      if (this.sceneObjs[i] && this.sceneObjs[i].resize) this.sceneObjs[i].resize(W, H);
    }
    this.ensureCameras();
  };

  Renderer.prototype.createTargets = function () {
    var gl = this.gl;
    var W = this.width, H = this.height;
    this.hdr = makeColorTarget(gl, W, H, gl.LINEAR, true, 'hdr');
    this.ldr = makeLdrTarget(gl, W, H);
    var bw = Math.max(1, W >> 2);
    var bh = Math.max(1, H >> 2);
    this.bloomA = makeColorTarget(gl, bw, bh, gl.LINEAR, false, 'bloomA');
    this.bloomB = makeColorTarget(gl, bw, bh, gl.LINEAR, false, 'bloomB');
  };

  Renderer.prototype.ensureCameras = function () {
    var aspect = this.width / Math.max(1, this.height);
    for (var i = 0; i < this.scenes.length; i++) {
      if (this.cameras[i]) continue;
      var c = this.scenes[i].camera;
      var cam = {
        target: c.target.slice(),
        yaw: c.yawDeg * DEG,
        pitch: c.pitchDeg * DEG,
        distance: c.distance,
        fov: c.fovDeg * DEG,
        baseDistance: c.distance,
        homeTarget: c.target.slice(),
        homeYaw: c.yawDeg * DEG,
        homePitch: c.pitchDeg * DEG,
        minDistance: c.minDistance,
        maxDistance: c.maxDistance
      };
      cam.distance = clamp(cam.baseDistance * aspectAdjust(aspect), cam.minDistance, cam.maxDistance);
      this.cameras[i] = cam;
    }
  };

  Renderer.prototype.resetCamera = function () {
    var c = this.cameras[this.sceneIndex];
    if (!c) return;
    var aspect = this.width / Math.max(1, this.height);
    c.target = c.homeTarget.slice();
    c.yaw = c.homeYaw;
    c.pitch = c.homePitch;
    c.distance = clamp(c.baseDistance * aspectAdjust(aspect), c.minDistance, c.maxDistance);
  };

  Renderer.prototype.orbit = function (dx, dy) {
    var c = this.cameras[this.sceneIndex];
    if (!c) return;
    c.yaw -= dx * 0.0052;
    c.pitch = clamp(c.pitch + dy * 0.0042, 0.035, 1.45);
  };

  Renderer.prototype.zoom = function (deltaY) {
    var c = this.cameras[this.sceneIndex];
    if (!c) return;
    c.distance = clamp(c.distance * Math.exp(deltaY * 0.0011), c.minDistance, c.maxDistance);
  };

  Renderer.prototype.pan = function (dx, dy) {
    var c = this.cameras[this.sceneIndex];
    if (!c) return;
    var cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
    var eye = [c.target[0] + c.distance * cp * Math.cos(c.yaw), c.target[1] + c.distance * cp * Math.sin(c.yaw), c.target[2] + c.distance * sp];
    var fwd = v3norm(v3sub(c.target, eye));
    var right = v3norm(v3cross(fwd, [0, 0, 1]));
    var up = v3cross(right, fwd);
    var s = c.distance * 0.00155;
    for (var i = 0; i < 3; i++) {
      var lim = c.baseDistance * 2.5;
      c.target[i] = clamp(c.target[i] - right[i] * dx * s + up[i] * dy * s, c.homeTarget[i] - lim, c.homeTarget[i] + lim);
    }
    c.target[2] = Math.max(c.target[2], 0.05);
  };

  Renderer.prototype.computeCamera = function () {
    var cam = this.cameras[this.sceneIndex];
    var aspect = this.width / Math.max(1, this.height);
    var cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    var eye = [
      cam.target[0] + cam.distance * cp * Math.cos(cam.yaw),
      cam.target[1] + cam.distance * cp * Math.sin(cam.yaw),
      cam.target[2] + cam.distance * sp
    ];
    var fwd = v3norm(v3sub(cam.target, eye));
    var right = v3norm(v3cross(fwd, [0, 0, 1]));
    var up = v3cross(right, fwd);
    var near = Math.max(0.02, cam.distance * 0.012);
    var far = cam.distance * 40 + 120;
    var view = mat4LookAt(eye, cam.target, [0, 0, 1]);
    var proj = mat4Perspective(cam.fov, aspect, near, far);
    return {
      eye: eye, target: cam.target, fwd: fwd, right: right, up: up,
      view: view, proj: proj, viewProj: mat4Mul(proj, view),
      tanHalf: Math.tan(cam.fov / 2), aspect: aspect, near: near, far: far, distance: cam.distance
    };
  };

  Renderer.prototype.ensureScene = function (idx) {
    if (!this.envMaps[idx]) this.envMaps[idx] = this.bakeEnv(this.scenes[idx].env);
    if (!this.sceneObjs[idx]) {
      this.sceneObjs[idx] = createSceneObject(this, this.scenes[idx]);
      this.sceneObjs[idx].resize(this.width, this.height);
    }
    return this.sceneObjs[idx];
  };

  Renderer.prototype.draw = function (phase, opts) {
    var gl = this.gl;
    var scene = this.scenes[this.sceneIndex];
    var obj = this.ensureScene(this.sceneIndex);
    if (obj.width !== this.width || obj.height !== this.height) obj.resize(this.width, this.height);
    var camera = this.computeCamera();
    var ctx = {
      scene: scene,
      data: scene,
      camera: camera,
      framePos: clamp(phase, 0, 1) * (scene.times.length - 1),
      phase: clamp(phase, 0, 1),
      mode: opts.mode,
      env: scene.env,
      envMap: this.envMaps[this.sceneIndex],
      envMaxLod: this.envMaxLod,
      hdr: this.hdr,
      quality: this.quality,
      shadowTarget: this.shadowTarget,
      shadowSize: this.shadowSize,
      time: phaseToTime(scene, clamp(phase, 0, 1))
    };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdr.fb);
    gl.viewport(0, 0, this.width, this.height);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    obj.render(ctx);
    this.postProcess(scene, opts, ctx);
  };

  Renderer.prototype.postProcess = function (scene, opts, ctx) {
    var gl = this.gl;
    var W = this.width, H = this.height;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.bindVertexArray(this.emptyVAO);
    var bw = this.bloomA.w, bh = this.bloomA.h;

    bindTarget(gl, this.bloomA);
    var ex = this.programs.bloomExtract;
    gl.useProgram(ex.prog);
    this.bindTex(0, gl.TEXTURE_2D, this.hdr.color);
    gl.uniform1i(ex.u.uSrc, 0);
    gl.uniform1f(ex.u.uThreshold, scene.bloomThreshold != null ? scene.bloomThreshold : 0.82);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    var blur = this.programs.blur;
    gl.useProgram(blur.prog);
    gl.uniform1i(blur.u.uSrc, 0);
    var src = this.bloomA, dst = this.bloomB;
    var passes = [[1, 0, 1.0], [0, 1, 1.0], [1, 0, 1.7], [0, 1, 1.7]];
    for (var p = 0; p < passes.length; p++) {
      var pass = passes[p];
      bindTarget(gl, dst);
      this.bindTex(0, gl.TEXTURE_2D, src.color);
      gl.uniform2f(blur.u.uDir, pass[0] * pass[2] / bw, pass[1] * pass[2] / bh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      var tmp = src;
      src = dst;
      dst = tmp;
    }
    var bloomTex = src.color;

    bindTarget(gl, this.ldr);
    var tm = this.programs.tonemap;
    gl.useProgram(tm.prog);
    this.bindTex(0, gl.TEXTURE_2D, this.hdr.color);
    this.bindTex(1, gl.TEXTURE_2D, bloomTex);
    gl.uniform1i(tm.u.uHdr, 0);
    gl.uniform1i(tm.u.uBloom, 1);
    gl.uniform1f(tm.u.uExposure, scene.exposure != null ? scene.exposure : 1.0);
    gl.uniform1f(tm.u.uBloomStrength, opts.bloom ? (scene.bloom != null ? scene.bloom : 0.4) : 0.0);
    gl.uniform1f(tm.u.uVignette, 0.30);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    var fx = this.programs.fxaa;
    gl.useProgram(fx.prog);
    this.bindTex(0, gl.TEXTURE_2D, this.ldr.color);
    gl.uniform1i(fx.u.uSrc, 0);
    gl.uniform2f(fx.u.uTexel, 1 / W, 1 / H);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);
  };

  // ------------------------------------------------------- PBR pipeline ----
  function sphereGeometry() {
    var lat = 18, lon = 32;
    var positions = [], normals = [], indices = [];
    for (var i = 0; i <= lat; i++) {
      var phi = (i / lat) * Math.PI;
      var sp = Math.sin(phi), cp = Math.cos(phi);
      for (var j = 0; j <= lon; j++) {
        var theta = (j / lon) * TAU;
        var x = sp * Math.cos(theta), y = sp * Math.sin(theta), z = cp;
        positions.push(x, y, z);
        normals.push(x, y, z);
      }
    }
    for (var i2 = 0; i2 < lat; i2++) {
      for (var j2 = 0; j2 < lon; j2++) {
        var a = i2 * (lon + 1) + j2;
        var b = a + lon + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
    return { positions: positions, normals: normals, indices: indices };
  }

  function boxGeometry() {
    var px = [1, 0, 0], nx = [-1, 0, 0], py = [0, 1, 0], ny = [0, -1, 0], pz = [0, 0, 1], nz = [0, 0, -1];
    var faces = [
      { n: px, v: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]] },
      { n: nx, v: [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]] },
      { n: py, v: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]] },
      { n: ny, v: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]] },
      { n: pz, v: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
      { n: nz, v: [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]] }
    ];
    var positions = [], normals = [], indices = [];
    for (var f = 0; f < faces.length; f++) {
      var base = positions.length / 3;
      for (var k = 0; k < 4; k++) {
        var v = faces[f].v[k];
        positions.push(v[0], v[1], v[2]);
        normals.push(faces[f].n[0], faces[f].n[1], faces[f].n[2]);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { positions: positions, normals: normals, indices: indices };
  }

  function planeGeometry() {
    return {
      positions: [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0],
      normals: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
      indices: [0, 1, 2, 0, 2, 3]
    };
  }

  var GEOMETRY_BUILDERS = {
    sphere: sphereGeometry,
    box: boxGeometry,
    plane: planeGeometry
  };

  function createPbrPipeline(renderer) {
    var gl = renderer.gl;
    var staticCache = {};
    var pipeline = { groups: {}, albedo: new Float32Array(32), params: new Float32Array(32) };

    function staticGeometry(name) {
      if (staticCache[name]) return staticCache[name];
      var builder = GEOMETRY_BUILDERS[name];
      if (!builder) throw new Error('unknown geometry ' + name);
      var geom = builder();
      var pos = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, pos);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(geom.positions), gl.STATIC_DRAW);
      var nrm = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, nrm);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(geom.normals), gl.STATIC_DRAW);
      var idx = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idx);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(geom.indices), gl.STATIC_DRAW);
      staticCache[name] = { pos: pos, nrm: nrm, idx: idx, count: geom.indices.length };
      return staticCache[name];
    }

    function ensureGroup(groupName, geometryName) {
      if (pipeline.groups[groupName]) return pipeline.groups[groupName];
      var st = staticGeometry(geometryName);
      var vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, st.pos);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, st.nrm);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, st.idx);
      var inst = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, inst);
      gl.bufferData(gl.ARRAY_BUFFER, 44, gl.DYNAMIC_DRAW);
      var stride = 44;
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 12);
      gl.vertexAttribDivisor(3, 1);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 3, gl.FLOAT, false, stride, 28);
      gl.vertexAttribDivisor(4, 1);
      gl.enableVertexAttribArray(5);
      gl.vertexAttribPointer(5, 1, gl.FLOAT, false, stride, 40);
      gl.vertexAttribDivisor(5, 1);
      gl.bindVertexArray(null);
      var g = { vao: vao, inst: inst, count: 0, indexCount: st.count, geometry: geometryName };
      pipeline.groups[groupName] = g;
      return g;
    }

    pipeline.setInstances = function (groupName, geometryName, instances) {
      var g = ensureGroup(groupName, geometryName);
      var data = new Float32Array(instances.length * 11);
      for (var i = 0; i < instances.length; i++) {
        var it = instances[i];
        var q = it.q || [1, 0, 0, 0];
        var o = i * 11;
        data[o] = it.c[0];
        data[o + 1] = it.c[1];
        data[o + 2] = it.c[2];
        data[o + 3] = q[0];
        data[o + 4] = q[1];
        data[o + 5] = q[2];
        data[o + 6] = q[3];
        data[o + 7] = it.s[0];
        data[o + 8] = it.s[1];
        data[o + 9] = it.s[2];
        data[o + 10] = it.m || 0;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, g.inst);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      g.count = instances.length;
    };

    pipeline.setMaterials = function (materials) {
      pipeline.albedo.fill(0);
      pipeline.params.fill(0);
      for (var i = 0; i < materials.length && i < 8; i++) {
        var m = materials[i];
        var a = m.albedo;
        pipeline.albedo[i * 4] = a[0];
        pipeline.albedo[i * 4 + 1] = a[1];
        pipeline.albedo[i * 4 + 2] = a[2];
        pipeline.albedo[i * 4 + 3] = m.metallic;
        pipeline.params[i * 4] = m.roughness;
        pipeline.params[i * 4 + 1] = m.pattern || 0;
        pipeline.params[i * 4 + 2] = m.patternScale || 1;
        pipeline.params[i * 4 + 3] = m.patternSeed || 0;
      }
    };

    pipeline.renderShadow = function (lightVP) {
      var st = renderer.shadowTarget;
      var sh = renderer.programs.shadow;
      gl.bindFramebuffer(gl.FRAMEBUFFER, st.fb);
      gl.viewport(0, 0, renderer.shadowSize, renderer.shadowSize);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.clearDepth(1.0);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.useProgram(sh.prog);
      gl.uniformMatrix4fv(sh.u.uLightViewProj, false, lightVP);
      for (var name in pipeline.groups) {
        var g = pipeline.groups[name];
        if (!g.count) continue;
        gl.bindVertexArray(g.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, g.indexCount, gl.UNSIGNED_SHORT, 0, g.count);
      }
      gl.bindVertexArray(null);
    };

    pipeline.renderColor = function (ctx, target, env, lightVP, opts) {
      var p = renderer.programs.pbr;
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
      gl.viewport(0, 0, target.w, target.h);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(p.prog);
      gl.uniformMatrix4fv(p.u.uViewProj, false, ctx.camera.viewProj);
      gl.uniform3fv(p.u.uCamPos, ctx.camera.eye);
      gl.uniform3fv(p.u.uSunDir, env.sunDir);
      gl.uniform3fv(p.u.uSunColor, env.sunColor);
      gl.uniform4fv(p.u.uAlbedo, pipeline.albedo);
      gl.uniform4fv(p.u.uParams, pipeline.params);
      gl.uniform1f(p.u.uEnvMaxLod, ctx.envMaxLod);
      gl.uniformMatrix4fv(p.u.uLightViewProj, false, lightVP);
      gl.uniform2f(p.u.uShadowTexel, 1 / renderer.shadowSize, 1 / renderer.shadowSize);
      var fog = opts && opts.fogDensity != null ? opts.fogDensity : 0.005;
      gl.uniform1f(p.u.uFogDensity, fog);
      gl.uniform3f(p.u.uFogColor, env.horizon[0] * 0.72, env.horizon[1] * 0.72, env.horizon[2] * 0.72);
      renderer.bindTex(0, gl.TEXTURE_CUBE_MAP, ctx.envMap);
      renderer.bindTex(1, gl.TEXTURE_2D, renderer.shadowTarget.depth);
      gl.uniform1i(p.u.uEnvMap, 0);
      gl.uniform1i(p.u.uShadowMap, 1);
      for (var name in pipeline.groups) {
        var g = pipeline.groups[name];
        if (!g.count) continue;
        gl.bindVertexArray(g.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, g.indexCount, gl.UNSIGNED_SHORT, 0, g.count);
      }
      gl.bindVertexArray(null);
    };

    return pipeline;
  }


  // ------------------------------------------------------------- scenes ----
  function findMode(scene, id) {
    var modes = scene.modes || [];
    for (var i = 0; i < modes.length; i++) if (modes[i].id === id) return modes[i];
    return modes.length ? modes[0] : null;
  }

  function RigidScene(renderer, scene) {
    this.r = renderer;
    this.scene = scene;
    this.kind = 'rigid';
    this.width = 0;
    this.height = 0;
    this.data = scene.rigid;
    this.bodies = scene.rigid.bodies;
    this.bodyCount = this.bodies.length;
    this.positions = decodeF32(scene.rigid.buffers.transforms);
    this.rotations = scene.rigid.buffers.rotations ? decodeF32(scene.rigid.buffers.rotations) : null;
    var frames = scene.times.length;
    if (this.positions.length !== frames * this.bodyCount * 3) throw new Error('rigid transform buffer has the wrong shape');
    if (this.rotations && this.rotations.length !== frames * this.bodyCount * 4) throw new Error('rigid rotation buffer has the wrong shape');
    this.pbr = createPbrPipeline(renderer);
    this.pbr.setMaterials(scene.rigid.materials);
    var floorBody = null;
    for (var i = 0; i < this.bodies.length; i++) if (this.bodies[i].fixed) floorBody = this.bodies[i];
    var floorMat = floorBody ? floorBody.material : 0;
    this.pbr.setInstances('floor', 'plane', [{ c: [0, 0, scene.rigid.floorZ], q: [1, 0, 0, 0], s: [scene.rigid.floorExtent, scene.rigid.floorExtent, 1], m: floorMat }]);
    var cam = scene.camera;
    this.shadowCenter = [cam.target[0], cam.target[1], 1.3];
    this.shadowRadius = Math.max(4.2, cam.distance * 0.52);
    this.lightVP = computeLightVP(scene.env.sunDir, this.shadowCenter, this.shadowRadius);
  }

  RigidScene.prototype.resize = function (w, h) {
    this.width = w;
    this.height = h;
  };

  RigidScene.prototype.render = function (ctx) {
    var r = this.r, gl = r.gl;
    var F = this.scene.times.length;
    var fp = ctx.framePos;
    var f0 = Math.floor(fp);
    var f1 = Math.min(f0 + 1, F - 1);
    var a = fp - f0;
    var spheres = [], boxes = [];
    var B = this.bodyCount;
    for (var i = 0; i < B; i++) {
      var body = this.bodies[i];
      if (body.fixed) continue;
      var o0 = (f0 * B + i) * 3;
      var o1 = (f1 * B + i) * 3;
      var pos = [lerp(this.positions[o0], this.positions[o1], a), lerp(this.positions[o0 + 1], this.positions[o1 + 1], a), lerp(this.positions[o0 + 2], this.positions[o1 + 2], a)];
      var q = [1, 0, 0, 0];
      if (this.rotations) {
        var q0 = (f0 * B + i) * 4, q1 = (f1 * B + i) * 4;
        q = quatNlerp([this.rotations[q0], this.rotations[q0 + 1], this.rotations[q0 + 2], this.rotations[q0 + 3]],
          [this.rotations[q1], this.rotations[q1 + 1], this.rotations[q1 + 2], this.rotations[q1 + 3]], a);
      }
      if (body.kind === 'sphere') {
        var rr = body.radius;
        spheres.push({ c: pos, q: [1, 0, 0, 0], s: [rr, rr, rr], m: body.material });
      } else if (body.kind === 'box') {
        boxes.push({ c: pos, q: q, s: body.half, m: body.material });
      }
    }
    this.pbr.setInstances('spheres', 'sphere', spheres);
    this.pbr.setInstances('boxes', 'box', boxes);
    this.pbr.renderShadow(this.lightVP);
    gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.hdr.fb);
    gl.viewport(0, 0, ctx.hdr.w, ctx.hdr.h);
    drawSky(r, ctx, ctx.hdr.w, ctx.hdr.h);
    this.pbr.renderColor(ctx, ctx.hdr, ctx.env, this.lightVP, { fogDensity: 0.006 });
  };

  function SplashScene(renderer, scene) {
    this.r = renderer;
    this.scene = scene;
    this.kind = 'splash';
    this.data = scene.splash;
    this.width = 0;
    this.height = 0;
    this.targets = null;
    this.shadowRenderedFor = 0;
    var gl = renderer.gl;
    var splash = scene.splash;
    var F = scene.times.length;
    var N = splash.count;
    var posQ = decodeU16(splash.buffers.positions);
    var speedQ = decodeU8(splash.buffers.speed);
    if (posQ.length !== F * N * 3 || speedQ.length !== F * N) throw new Error('splash buffers have the wrong shape');
    this.count = N;
    var bounds = splash.bounds;
    var min = bounds.min, max = bounds.max;
    var texData = new Float32Array(F * N * 4);
    for (var f = 0; f < F; f++) {
      for (var i = 0; i < N; i++) {
        var q = (f * N + i) * 3;
        var o = (f * N + i) * 4;
        texData[o] = min[0] + (posQ[q] / 65535) * (max[0] - min[0]);
        texData[o + 1] = min[1] + (posQ[q + 1] / 65535) * (max[1] - min[1]);
        texData[o + 2] = min[2] + (posQ[q + 2] / 65535) * (max[2] - min[2]);
        texData[o + 3] = speedQ[f * N + i] / 255;
      }
    }
    this.posTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.posTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, F, 0, gl.RGBA, gl.FLOAT, texData);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.quadVAO = gl.createVertexArray();
    gl.bindVertexArray(this.quadVAO);
    var quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.pbr = createPbrPipeline(renderer);
    this.pbr.setMaterials([
      { name: 'Slate floor', albedo: [0.14, 0.15, 0.165], metallic: 0.0, roughness: 0.36, pattern: 2, patternScale: 1, patternSeed: 0 },
      { name: 'Graphite plinth', albedo: [0.045, 0.047, 0.055], metallic: 0.25, roughness: 0.30, pattern: 0, patternScale: 1, patternSeed: 0 },
      { name: 'Dark bronze', albedo: [0.28, 0.19, 0.09], metallic: 1.0, roughness: 0.22, pattern: 0, patternScale: 1, patternSeed: 0 }
    ]);
    this.pbr.setInstances('floor', 'plane', [{ c: [0.6, 0.4, -0.085], q: [1, 0, 0, 0], s: [9, 9, 1], m: 0 }]);
    var boxes = [];
    boxes.push({ c: [0.6, 0.4, -0.035], q: [1, 0, 0, 0], s: [0.72, 0.52, 0.045], m: 1 });
    var corners = [[0, 0], [1.2, 0], [0, 0.8], [1.2, 0.8]];
    for (var c = 0; c < corners.length; c++) {
      boxes.push({ c: [corners[c][0], corners[c][1], 0.5], q: [1, 0, 0, 0], s: [0.018, 0.018, 0.54], m: 2 });
    }
    boxes.push({ c: [0.6, 0.0, 1.02], q: [1, 0, 0, 0], s: [0.63, 0.015, 0.015], m: 2 });
    boxes.push({ c: [0.6, 0.8, 1.02], q: [1, 0, 0, 0], s: [0.63, 0.015, 0.015], m: 2 });
    boxes.push({ c: [0.0, 0.4, 1.02], q: [1, 0, 0, 0], s: [0.015, 0.43, 0.015], m: 2 });
    boxes.push({ c: [1.2, 0.4, 1.02], q: [1, 0, 0, 0], s: [0.015, 0.43, 0.015], m: 2 });
    this.pbr.setInstances('tank', 'box', boxes);
    this.lightVP = computeLightVP(scene.env.sunDir, [0.6, 0.4, 0.45], 1.5);
  }

  SplashScene.prototype.resize = function (w, h) {
    this.width = w;
    this.height = h;
    var gl = this.r.gl;
    this.opaque = makeColorTarget(gl, w, h, gl.LINEAR, true, 'splash-opaque');
    var fd = makeDepthTexture(gl, w, h, false);
    this.fluidDepth = { fb: makeFramebuffer(gl, null, fd, 'fluid-depth'), depth: fd, w: w, h: h };
    this.thick = makeColorTarget(gl, w, h, gl.LINEAR, false, 'thick');
    this.smoothA = makeColorTarget(gl, w, h, gl.NEAREST, false, 'smoothA');
    this.smoothB = makeColorTarget(gl, w, h, gl.NEAREST, false, 'smoothB');
  };

  SplashScene.prototype.render = function (ctx) {
    var r = this.r, gl = r.gl, w = this.width, h = this.height;
    var splash = this.scene.splash;
    if (this.shadowRenderedFor !== ctx.shadowSize) {
      this.pbr.renderShadow(this.lightVP);
      this.shadowRenderedFor = ctx.shadowSize;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.opaque.fb);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    drawSky(r, ctx, w, h);
    this.pbr.renderColor(ctx, this.opaque, ctx.env, this.lightVP, { fogDensity: 0.016 });

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fluidDepth.fb);
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.clearDepth(1);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    var fd = r.programs.fluid;
    gl.useProgram(fd.prog);
    r.bindTex(0, gl.TEXTURE_2D, this.posTex);
    gl.uniform1i(fd.u.uPosTex, 0);
    gl.uniformMatrix4fv(fd.u.uView, false, ctx.camera.view);
    gl.uniformMatrix4fv(fd.u.uProj, false, ctx.camera.proj);
    gl.uniform1f(fd.u.uFrame, ctx.framePos);
    gl.uniform1f(fd.u.uRadius, splash.splatRadiusM);
    gl.bindVertexArray(this.quadVAO);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.thick.fb);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    var ft = r.programs.fluidThick;
    gl.useProgram(ft.prog);
    r.bindTex(0, gl.TEXTURE_2D, this.posTex);
    gl.uniform1i(ft.u.uPosTex, 0);
    gl.uniformMatrix4fv(ft.u.uView, false, ctx.camera.view);
    gl.uniformMatrix4fv(ft.u.uProj, false, ctx.camera.proj);
    gl.uniform1f(ft.u.uFrame, ctx.framePos);
    gl.uniform1f(ft.u.uRadius, splash.splatRadiusM);
    gl.uniform2f(ft.u.uFoamRange, splash.foamRange[0], splash.foamRange[1]);
    gl.bindVertexArray(this.quadVAO);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.disable(gl.BLEND);
    gl.depthMask(true);

    gl.bindVertexArray(r.emptyVAO);
    var sm = r.programs.fluidSmooth;
    gl.useProgram(sm.prog);
    gl.uniform1i(sm.u.uSource, 0);
    gl.uniform2f(sm.u.uTexel, 1 / w, 1 / h);
    gl.uniform1f(sm.u.uNear, ctx.camera.near);
    gl.uniform1f(sm.u.uFar, ctx.camera.far);
    gl.uniform1f(sm.u.uRangeSigma, 0.085);
    bindTarget(gl, this.smoothA);
    r.bindTex(0, gl.TEXTURE_2D, this.fluidDepth.depth);
    gl.uniform1f(sm.u.uSourceLinear, 0.0);
    gl.uniform2f(sm.u.uDir, 1, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    bindTarget(gl, this.smoothB);
    r.bindTex(0, gl.TEXTURE_2D, this.smoothA.color);
    gl.uniform1f(sm.u.uSourceLinear, 1.0);
    gl.uniform2f(sm.u.uDir, 0, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    bindTarget(gl, ctx.hdr);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.depthMask(false);
    var cp = r.programs.fluidComposite;
    gl.useProgram(cp.prog);
    r.bindTex(0, gl.TEXTURE_2D, this.opaque.color);
    r.bindTex(1, gl.TEXTURE_2D, this.opaque.depth);
    r.bindTex(2, gl.TEXTURE_2D, this.smoothB.color);
    r.bindTex(3, gl.TEXTURE_2D, this.thick.color);
    r.bindTex(4, gl.TEXTURE_CUBE_MAP, ctx.envMap);
    gl.uniform1i(cp.u.uOpaque, 0);
    gl.uniform1i(cp.u.uOpaqueDepth, 1);
    gl.uniform1i(cp.u.uSmooth, 2);
    gl.uniform1i(cp.u.uThick, 3);
    gl.uniform1i(cp.u.uEnvMap, 4);
    gl.uniform3fv(cp.u.uCamPos, ctx.camera.eye);
    gl.uniform3fv(cp.u.uCamRight, ctx.camera.right);
    gl.uniform3fv(cp.u.uCamUp, ctx.camera.up);
    gl.uniform3fv(cp.u.uCamFwd, ctx.camera.fwd);
    gl.uniform1f(cp.u.uTanHalf, ctx.camera.tanHalf);
    gl.uniform1f(cp.u.uAspect, ctx.camera.aspect);
    gl.uniform1f(cp.u.uNear, ctx.camera.near);
    gl.uniform1f(cp.u.uFar, ctx.camera.far);
    gl.uniform3fv(cp.u.uSunDir, ctx.env.sunDir);
    gl.uniform3fv(cp.u.uSunColor, ctx.env.sunColor);
    gl.uniform3f(cp.u.uWaterSigma, 1.25, 0.30, 0.16);
    gl.uniform3f(cp.u.uDeepColor, 0.012, 0.065, 0.09);
    gl.uniform1f(cp.u.uFoamGain, 1.45);
    gl.uniform1f(cp.u.uRefrStrength, 0.075);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);
  };

  function GasScene(renderer, scene) {
    this.r = renderer;
    this.scene = scene;
    this.kind = 'gas';
    this.width = 0;
    this.height = 0;
    var gl = renderer.gl;
    var gas = scene.gas;
    this.channels = gas.channels;
    this.texA = createVolumeTexture(gl, gas.buffers.fieldA, 4, false);
    this.texB = createVolumeTexture(gl, gas.buffers.fieldB, 1, true);
    this.extentMin = [gas.extent[0][0], gas.extent[1][0], gas.extent[2][0]];
    this.extentMax = [gas.extent[0][1], gas.extent[1][1], gas.extent[2][1]];
    this.grid = gas.grid;
    this.frameCount = scene.times.length;
  }

  GasScene.prototype.resize = function (w, h) {
    this.width = w;
    this.height = h;
  };

  GasScene.prototype.render = function (ctx) {
    var r = this.r, gl = r.gl;
    var mode = findMode(this.scene, ctx.mode);
    var shader = mode ? mode.shader : 0;
    var g = r.programs.gas;
    gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.hdr.fb);
    gl.viewport(0, 0, ctx.hdr.w, ctx.hdr.h);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.bindVertexArray(r.emptyVAO);
    gl.useProgram(g.prog);
    r.bindTex(0, gl.TEXTURE_3D, this.texA);
    r.bindTex(1, gl.TEXTURE_3D, this.texB);
    r.bindTex(2, gl.TEXTURE_CUBE_MAP, ctx.envMap);
    gl.uniform1i(g.u.uFieldA, 0);
    gl.uniform1i(g.u.uFieldB, 1);
    gl.uniform1i(g.u.uEnvMap, 2);
    gl.uniform3fv(g.u.uCamPos, ctx.camera.eye);
    gl.uniform3fv(g.u.uCamRight, ctx.camera.right);
    gl.uniform3fv(g.u.uCamUp, ctx.camera.up);
    gl.uniform3fv(g.u.uCamFwd, ctx.camera.fwd);
    gl.uniform1f(g.u.uTanHalf, ctx.camera.tanHalf);
    gl.uniform1f(g.u.uAspect, ctx.camera.aspect);
    gl.uniform3fv(g.u.uExtentMin, this.extentMin);
    gl.uniform3fv(g.u.uExtentMax, this.extentMax);
    gl.uniform3fv(g.u.uGrid, this.grid);
    gl.uniform2fv(g.u.uDensityRange, this.channels.density.range);
    gl.uniform2fv(g.u.uPressureRange, this.channels.pressure.range);
    gl.uniform2fv(g.u.uTempRange, this.channels.temperature.range);
    gl.uniform2fv(g.u.uFuelRange, this.channels.fuel.range);
    gl.uniform2fv(g.u.uProductsRange, this.channels.products.range);
    gl.uniform2fv(g.u.uSchliRange, this.scene.gas.schliRange);
    gl.uniform1f(g.u.uFrame, ctx.framePos);
    gl.uniform1f(g.u.uFrameCount, this.frameCount);
    gl.uniform1i(g.u.uMode, shader);
    gl.uniform1i(g.u.uSteps, ctx.quality.steps);
    gl.uniform1f(g.u.uBgWeight, shader === 1 ? 0.40 : (shader === 2 ? 0.62 : 1.0));
    gl.uniform1f(g.u.uFireBounce, shader === 0 ? 1.0 : 0.0);
    gl.uniform1f(g.u.uPressureRef, this.scene.gas.pressureRef || 100000.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);
  };

  function WeatherScene(renderer, scene) {
    this.r = renderer;
    this.scene = scene;
    this.kind = 'weather';
    this.width = 0;
    this.height = 0;
    var gl = renderer.gl;
    var w = scene.weather;
    this.tex = createVolumeTexture(gl, w.buffers.fields, 3, false);
    this.extentMin = [w.extent[0][0], w.extent[1][0], w.extent[2][0]];
    this.extentMax = [w.extent[0][1], w.extent[1][1], w.extent[2][1]];
    this.grid = w.grid;
    this.ranges = w.ranges;
    this.frameCount = scene.times.length;
  }

  WeatherScene.prototype.resize = function (w, h) {
    this.width = w;
    this.height = h;
  };

  WeatherScene.prototype.render = function (ctx) {
    var r = this.r, gl = r.gl;
    var mode = findMode(this.scene, ctx.mode);
    var shader = mode ? mode.shader : 0;
    var p = r.programs.weather;
    gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.hdr.fb);
    gl.viewport(0, 0, ctx.hdr.w, ctx.hdr.h);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.bindVertexArray(r.emptyVAO);
    gl.useProgram(p.prog);
    r.bindTex(0, gl.TEXTURE_3D, this.tex);
    r.bindTex(1, gl.TEXTURE_CUBE_MAP, ctx.envMap);
    gl.uniform1i(p.u.uFields, 0);
    gl.uniform1i(p.u.uEnvMap, 1);
    gl.uniform3fv(p.u.uCamPos, ctx.camera.eye);
    gl.uniform3fv(p.u.uCamRight, ctx.camera.right);
    gl.uniform3fv(p.u.uCamUp, ctx.camera.up);
    gl.uniform3fv(p.u.uCamFwd, ctx.camera.fwd);
    gl.uniform1f(p.u.uTanHalf, ctx.camera.tanHalf);
    gl.uniform1f(p.u.uAspect, ctx.camera.aspect);
    gl.uniform3fv(p.u.uExtentMin, this.extentMin);
    gl.uniform3fv(p.u.uExtentMax, this.extentMax);
    gl.uniform3fv(p.u.uGrid, this.grid);
    gl.uniform2fv(p.u.uSmokeRange, this.ranges.smoke);
    gl.uniform2fv(p.u.uCloudRange, this.ranges.cloud);
    gl.uniform2fv(p.u.uRainRange, this.ranges.rain);
    gl.uniform1f(p.u.uFrame, ctx.framePos);
    gl.uniform1f(p.u.uFrameCount, this.frameCount);
    gl.uniform1f(p.u.uBgWeight, 1.0);
    gl.uniform1f(p.u.uAmbient, 0.035);
    gl.uniform1i(p.u.uMode, shader);
    gl.uniform1i(p.u.uSteps, ctx.quality.steps);
    gl.uniform3fv(p.u.uSunDir, ctx.env.sunDir);
    gl.uniform3fv(p.u.uSunColor, ctx.env.sunColor);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);
  };

  function createSceneObject(renderer, scene) {
    if (scene.kind === 'rigid') return new RigidScene(renderer, scene);
    if (scene.kind === 'splash') return new SplashScene(renderer, scene);
    if (scene.kind === 'gas') return new GasScene(renderer, scene);
    if (scene.kind === 'weather') return new WeatherScene(renderer, scene);
    throw new Error('unknown scene kind ' + scene.kind);
  }


  // ------------------------------------------------------------- UI --------
  var RAMPS = {
    ice: [[10, 18, 32], [38, 75, 112], [143, 189, 219], [255, 244, 214]],
    inferno: [[10, 6, 24], [62, 16, 88], [160, 42, 96], [240, 110, 28], [252, 231, 140]],
    cloud: [[26, 40, 72], [122, 145, 176], [216, 228, 242], [255, 255, 255]],
    rain: [[12, 22, 44], [36, 82, 140], [110, 168, 224], [216, 242, 255]],
    smoke: [[16, 13, 11], [66, 56, 48], [140, 122, 104], [220, 208, 190]],
    foam: [[8, 33, 40], [30, 92, 108], [140, 199, 210], [250, 252, 255]]
  };

  var SHORT_NAMES = { rigid: 'Impact', splash: 'Splash', gas: 'Blast', weather: 'Weather' };

  var TECHNIQUE = {
    rigid: 'Instanced GGX metallic-roughness PBR with a procedural studio environment cubemap for image-based lighting and a 25-tap PCF shadow map, rendered to an HDR buffer and tone-mapped with ACES.',
    splash: 'Opaque tank/floor use GGX PBR. The water splats particle-sphere depth, smooths it with a separable bilateral filter, reconstructs normals from the smoothed depth, then composites Fresnel env reflection, screen-space refraction, Beer-Lambert tint and speed-driven foam.',
    gas: 'The gas volume is ray-marched in HDR: blackbody emission with soot-like extinction, a Schlieren-style density-gradient line integral, or false-colour pressure, all sampled trilinearly from the packed 3D fields.',
    weather: 'The cloud/rain/smoke volume is ray-marched in HDR with Beer-Lambert extinction, Henyey-Greenstein single scattering and a short sun-march for self-shadowing.'
  };

  var HUD_NOTES = {
    rigid: 'Cinematic controls. GGX PBR, procedural studio IBL and 25-tap PCF shadows; no SSAO or motion blur.',
    splash: 'Cinematic controls. The water surface is reconstructed from 2,099 particles; absorption is exaggerated for readability.',
    gas: 'Cinematic controls. Emission, extinction and colour ramps are illustrative; fields are real solver samples.',
    weather: 'Cinematic controls. Single scattering; smoke and rain extinction are visually boosted on the 16-cubed grid.'
  };

  function readParams() {
    var out = {};
    function absorb(text) {
      if (!text) return;
      var s = text.charAt(0) === '?' || text.charAt(0) === '#' ? text.slice(1) : text;
      if (!s) return;
      var p = new URLSearchParams(s);
      p.forEach(function (v, k) { out[k] = v; });
    }
    absorb(window.location.search);
    absorb(window.location.hash);
    return out;
  }

  function setText(el, text) { if (el) el.textContent = text; }

  function timeParts(scene, time) {
    if (scene.kind === 'gas') return { value: (time * 1000).toFixed(3), unit: 'ms' };
    if (scene.id === 'weather') return { value: time.toFixed(1), unit: 's' };
    return { value: time.toFixed(3), unit: 's' };
  }

  function phaseForTime(scene, t) {
    var times = scene.times, F = times.length;
    if (F < 2) return 0;
    t = clamp(t, times[0], times[F - 1]);
    for (var i = 0; i < F - 1; i++) {
      if (t <= times[i + 1] || i === F - 2) {
        var span = times[i + 1] - times[i] || 1;
        return clamp((i + (t - times[i]) / span) / (F - 1), 0, 1);
      }
    }
    return 0;
  }

  function formatBig(v) {
    var a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString('en-US');
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    if (a >= 0.001) return v.toFixed(3);
    if (a === 0) return '0';
    return v.toExponential(1);
  }

  function planck(nm, T) {
    var l = nm * 1e-9;
    return 1 / (Math.pow(l, 5) * (Math.exp(0.01438777 / (l * T)) - 1));
  }

  function srgbByte(v) {
    v = clamp(v, 0, 1);
    return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  }

  function rampColor(name, t, meta) {
    t = clamp(t, 0, 1);
    if (name === 'blackbody') {
      var minT = meta && meta.min != null ? meta.min : 550;
      var maxT = meta && meta.max != null ? meta.max : 2400;
      var T = minT + (maxT - minT) * t;
      var pr = planck(610, T), pg = planck(550, T), pb = planck(465, T);
      var m = Math.max(pr, pg, pb);
      var bright = 0.05 + 0.95 * Math.pow(Math.max(0, T / maxT), 1.6);
      return [
        Math.round(255 * srgbByte(pr / m * bright)),
        Math.round(255 * srgbByte(pg / m * bright)),
        Math.round(255 * srgbByte(pb / m * bright))
      ];
    }
    var stops = RAMPS[name] || RAMPS.inferno;
    var x = t * (stops.length - 1);
    var i = Math.min(stops.length - 2, Math.floor(x));
    var f = x - i;
    var a = stops[i], b = stops[i + 1];
    return [Math.round(lerp(a[0], b[0], f)), Math.round(lerp(a[1], b[1], f)), Math.round(lerp(a[2], b[2], f))];
  }

  function drawColorbar(canvas, ramp, meta) {
    var ctx = canvas.getContext('2d');
    if (!ctx) return;
    var w = canvas.width, h = canvas.height;
    var img = ctx.createImageData(w, h);
    for (var x = 0; x < w; x++) {
      var c = rampColor(ramp, x / (w - 1), meta);
      for (var y = 0; y < h; y++) {
        var o = (y * w + x) * 4;
        img.data[o] = c[0];
        img.data[o + 1] = c[1];
        img.data[o + 2] = c[2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function statRows(scene, fpos, time) {
    var rows = [];
    if (scene.kind === 'rigid') {
      var r = scene.rigid, st = r.frameStats;
      rows.push({ label: 'SIM TIME', value: time.toFixed(3), unit: 's' });
      rows.push({ label: 'PEAK SPEED', value: lerpArray(st.maxSpeedMps, fpos).toFixed(2), unit: 'm/s' });
      rows.push({ label: 'APEX HEIGHT', value: lerpArray(st.maxHeightM, fpos).toFixed(2), unit: 'm' });
      rows.push({ label: 'GRAVITY', value: r.gravity.toFixed(5), unit: 'm/s²' });
      rows.push({ label: 'RESTITUTION', value: r.restitution.toFixed(2), unit: '' });
      rows.push({ label: 'FRICTION', value: r.friction.toFixed(2), unit: '' });
    } else if (scene.kind === 'splash') {
      var s = scene.splash, ss = s.frameStats;
      rows.push({ label: 'SIM TIME', value: time.toFixed(3), unit: 's' });
      rows.push({ label: 'PEAK SPEED', value: lerpArray(ss.maxSpeedMps, fpos).toFixed(2), unit: 'm/s' });
      rows.push({ label: 'MEAN HEIGHT', value: lerpArray(ss.meanHeightM, fpos).toFixed(3), unit: 'm' });
      rows.push({ label: 'MAX HEIGHT', value: lerpArray(ss.maxHeightM, fpos).toFixed(3), unit: 'm' });
      rows.push({ label: 'PARTICLES', value: String(s.count), unit: '' });
      rows.push({ label: 'SPACING', value: s.spacingM.toFixed(2), unit: 'm' });
    } else if (scene.kind === 'gas') {
      var g = scene.gas, gs = g.frameStats;
      rows.push({ label: 'SIM TIME', value: (time * 1000).toFixed(3), unit: 'ms' });
      rows.push({ label: 'PEAK TEMP', value: lerpArray(gs.maxTemperatureK, fpos).toFixed(0), unit: 'K' });
      rows.push({ label: 'PEAK PRESSURE', value: (lerpArray(gs.maxPressurePa, fpos) / 1000).toFixed(1), unit: 'kPa' });
      rows.push({ label: 'MAX PRODUCTS', value: (lerpArray(gs.maxProductsKgM3, fpos) * 1000).toFixed(1), unit: 'g/m³' });
      rows.push({ label: 'GRID', value: g.grid.join('×'), unit: '' });
      rows.push({ label: 'HEAT RELEASED', value: g.sim.heatReleasedJ != null ? Math.round(g.sim.heatReleasedJ).toString() : '—', unit: g.sim.heatReleasedJ != null ? 'J' : '' });
    } else if (scene.kind === 'weather') {
      var w = scene.weather, ws = w.frameStats;
      rows.push({ label: 'SIM TIME', value: time.toFixed(1), unit: 's' });
      rows.push({ label: 'PEAK CLOUD', value: (lerpArray(ws.maxCloud, fpos) * 1000).toFixed(3), unit: 'g/kg' });
      rows.push({ label: 'PEAK RAIN', value: (lerpArray(ws.maxRain, fpos) * 1000000).toFixed(2), unit: 'mg/kg' });
      rows.push({ label: 'PEAK SMOKE', value: lerpArray(ws.maxSmoke, fpos).toFixed(3), unit: '1' });
      rows.push({ label: 'MEAN SMOKE HEIGHT', value: lerpArray(ws.meanSmokeHeightM, fpos).toFixed(0), unit: 'm' });
      rows.push({ label: 'GRID', value: w.grid.join('×'), unit: '' });
    }
    return rows;
  }

  function App(payload) {
    this.payload = payload;
    this.scenes = payload.scenes;
    this.el = {};
    this.params = readParams();
    this.ready = false;
    this.needsRender = true;
    this.destroyed = false;
    this.lastNow = 0;
    this.statNodes = null;
    this.statKey = '';
    this.dragging = null;
    this.idToIndex = {};
    for (var i = 0; i < this.scenes.length; i++) this.idToIndex[this.scenes[i].id] = i;
    var self = this;
    var ids = ['view', 'scene-nav', 'chk-bloom', 'btn-about', 'btn-about-close', 'about-panel', 'about-title',
      'about-text', 'about-limits', 'about-command', 'about-technique', 'eyebrow', 'scene-title', 'scene-subtitle',
      'hud', 'hud-scene', 'hud-stats', 'mode-block', 'mode-buttons', 'colorbar-block', 'colorbar', 'colorbar-label',
      'colorbar-unit', 'cb-min', 'cb-mid', 'cb-max', 'legend', 'hud-note', 'btn-play', 'time-value', 'time-unit',
      'frame-label', 'duration-label', 'seek', 'provenance', 'loading', 'loading-text', 'fallback', 'fallback-message',
      'diag', 'quality'];
    ids.forEach(function (id) { self.el[id] = document.getElementById(id); });
    this.el['colorbar-head'] = document.querySelector('.colorbar-head');
    this.el['colorbar-scale'] = document.querySelector('.colorbar-scale');
  }

  App.prototype.start = function () {
    var self = this;
    var params = this.params;
    var quality = (params.quality === 'low' || params.quality === 'medium' || params.quality === 'high') ? params.quality : 'medium';
    this.state = { sceneIndex: 0, phase: 0, playing: true, bloom: params.bloom !== '0', quality: quality, modeByScene: {}, phaseByScene: [] };
    this.scenes.forEach(function (s) {
      self.state.modeByScene[s.id] = (s.modes && s.modes.length) ? s.modes[0].id : null;
      self.state.phaseByScene.push(null);
    });
    var initialIdx = 0;
    if (params.scene != null) {
      if (this.idToIndex[params.scene] != null) initialIdx = this.idToIndex[params.scene];
      else {
        var parsed = parseInt(params.scene, 10);
        if (isFinite(parsed)) initialIdx = clamp(parsed, 0, this.scenes.length - 1);
      }
    }
    this.state.sceneIndex = initialIdx;
    if (params.mode) {
      var sc = this.scenes[initialIdx];
      if (sc.modes) {
        for (var mi = 0; mi < sc.modes.length; mi++) if (sc.modes[mi].id === params.mode) this.state.modeByScene[sc.id] = params.mode;
      }
    }
    var phase = 0;
    if (params.phase != null) phase = clamp(parseFloat(params.phase), 0, 1);
    else if (params.t != null) phase = phaseForTime(this.scenes[initialIdx], parseFloat(params.t));
    if (!isFinite(phase)) phase = 0;
    this.state.phase = phase;
    this.state.phaseByScene[initialIdx] = phase;
    if (params.play === '0') this.state.playing = false;
    else if (params.play === '1') this.state.playing = true;
    else this.state.playing = !(params.t != null || params.phase != null);
    if (params.ui === '0') document.body.classList.add('ui-off');
    if (params.exposure != null) {
      var ex = parseFloat(params.exposure);
      if (isFinite(ex) && ex > 0) this.scenes.forEach(function (s) { s.exposure = s.exposure * ex; });
    }
    var canvas = this.el.view;
    if (this.el.quality) this.el.quality.value = quality;
    if (this.el['chk-bloom']) this.el['chk-bloom'].checked = this.state.bloom;
    this.renderer = new Renderer(canvas, this.payload);
    this.renderer.sceneIndex = initialIdx;
    if (this.el.diag) this.el.diag.dataset.state = 'booting';
    this.buildNav();
    this.bindEvents();
    this.resize();
    this.updateSceneUI();
    this.renderNow();
    canvas.addEventListener('webglcontextlost', function (e) {
      e.preventDefault();
      self.state.playing = false;
      showFallback('The WebGL context was lost (GPU reset or driver issue). Reload the page to restart the viewer.');
    }, false);
    requestAnimationFrame(function (now) { self.tick(now); });
  };

  App.prototype.buildNav = function () {
    var self = this;
    var nav = this.el['scene-nav'];
    nav.innerHTML = '';
    this.scenes.forEach(function (scene, i) {
      var b = document.createElement('button');
      b.type = 'button';
      var idx = document.createElement('span');
      idx.className = 'idx';
      idx.textContent = '0' + (i + 1);
      b.appendChild(idx);
      b.appendChild(document.createTextNode(SHORT_NAMES[scene.id] || scene.title));
      b.setAttribute('aria-pressed', i === self.state.sceneIndex ? 'true' : 'false');
      b.addEventListener('click', function () { self.switchScene(i); });
      nav.appendChild(b);
    });
  };

  App.prototype.bindEvents = function () {
    var self = this;
    var el = this.el;
    if (el.seek) el.seek.addEventListener('input', function () {
      self.state.phase = clamp((parseFloat(el.seek.value) || 0) / 1000, 0, 1);
      self.state.phaseByScene[self.state.sceneIndex] = self.state.phase;
      self.needsRender = true;
    });
    if (el['btn-play']) el['btn-play'].addEventListener('click', function () { self.togglePlay(); });
    if (el['chk-bloom']) el['chk-bloom'].addEventListener('change', function () {
      self.state.bloom = !!el['chk-bloom'].checked;
      self.needsRender = true;
    });
    if (el.quality) el.quality.addEventListener('change', function () {
      self.state.quality = el.quality.value;
      self.resize();
      self.needsRender = true;
    });
    if (el['btn-about']) el['btn-about'].addEventListener('click', function () {
      var open = el['about-panel'].hidden;
      el['about-panel'].hidden = !open;
      el['btn-about'].setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    if (el['btn-about-close']) el['btn-about-close'].addEventListener('click', function () {
      el['about-panel'].hidden = true;
      el['btn-about'].setAttribute('aria-expanded', 'false');
    });
    var canvas = el.view;
    canvas.addEventListener('pointerdown', function (e) {
      if (e.button === 2 || e.shiftKey) self.dragging = { mode: 'pan', x: e.clientX, y: e.clientY, id: e.pointerId };
      else self.dragging = { mode: 'orbit', x: e.clientX, y: e.clientY, id: e.pointerId };
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      canvas.classList.add('dragging');
      e.preventDefault();
    });
    canvas.addEventListener('pointermove', function (e) {
      if (!self.dragging || self.dragging.id !== e.pointerId) return;
      var dx = e.clientX - self.dragging.x;
      var dy = e.clientY - self.dragging.y;
      self.dragging.x = e.clientX;
      self.dragging.y = e.clientY;
      if (self.dragging.mode === 'pan') self.renderer.pan(dx, dy);
      else self.renderer.orbit(dx, dy);
      self.needsRender = true;
    });
    function endDrag(e) {
      if (!self.dragging || (e && self.dragging.id !== e.pointerId)) return;
      self.dragging = null;
      canvas.classList.remove('dragging');
    }
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('lostpointercapture', endDrag);
    canvas.addEventListener('wheel', function (e) {
      e.preventDefault();
      self.renderer.zoom(e.deltaY);
      self.needsRender = true;
    }, { passive: false });
    canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    canvas.addEventListener('dblclick', function () {
      self.renderer.resetCamera();
      self.needsRender = true;
    });
    document.addEventListener('keydown', function (e) {
      var tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : '';
      if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
      if (e.code === 'Space') {
        e.preventDefault();
        self.togglePlay();
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        self.state.playing = false;
        var scene = self.scenes[self.state.sceneIndex];
        var step = 1 / Math.max(1, scene.times.length - 1);
        self.state.phase = clamp(self.state.phase + (e.key === 'ArrowRight' ? step : -step), 0, 1);
        self.state.phaseByScene[self.state.sceneIndex] = self.state.phase;
        self.needsRender = true;
      } else if (e.key === 'r' || e.key === 'R') {
        self.renderer.resetCamera();
        self.needsRender = true;
      } else if (e.key >= '1' && e.key <= '4') {
        var idx = parseInt(e.key, 10) - 1;
        if (idx < self.scenes.length) self.switchScene(idx);
      } else if (e.key === 'Escape') {
        if (self.el['about-panel'] && !self.el['about-panel'].hidden) {
          self.el['about-panel'].hidden = true;
          self.el['btn-about'].setAttribute('aria-expanded', 'false');
        }
      }
    });
    window.addEventListener('resize', function () { self.resize(); self.needsRender = true; });
    if (window.ResizeObserver) {
      this.resizeObserver = new ResizeObserver(function () { self.resize(); self.needsRender = true; });
      this.resizeObserver.observe(canvas);
    }
  };

  App.prototype.resize = function () {
    if (!this.renderer) return;
    var rect = this.el.view.getBoundingClientRect();
    var w = rect.width > 0 ? rect.width : window.innerWidth;
    var h = rect.height > 0 ? rect.height : window.innerHeight;
    this.renderer.resize(w, h, this.state.quality);
  };

  App.prototype.togglePlay = function () {
    this.state.playing = !this.state.playing;
    this.lastNow = 0;
    this.updateTimeUI();
    if (!this.state.playing) this.needsRender = true;
  };

  App.prototype.advance = function (dt) {
    var scene = this.scenes[this.state.sceneIndex];
    var duration = scene.playbackSeconds || 5;
    this.state.phase += dt / duration;
    if (this.state.phase >= 1) this.state.phase -= Math.floor(this.state.phase);
    this.state.phaseByScene[this.state.sceneIndex] = this.state.phase;
    this.needsRender = true;
  };

  App.prototype.tick = function (now) {
    if (this.destroyed) return;
    var self = this;
    var dt = this.lastNow ? Math.min(0.05, Math.max(0, (now - this.lastNow) / 1000)) : 0;
    this.lastNow = now;
    if (this.state.playing) this.advance(dt);
    if (this.needsRender) {
      this.needsRender = false;
      try {
        this.renderNow();
      } catch (err) {
        this.fail(err);
        return;
      }
    }
    requestAnimationFrame(function (t) { self.tick(t); });
  };

  App.prototype.fail = function (err) {
    this.state.playing = false;
    var message = err && err.message ? err.message : String(err);
    if (window.console && console.error) console.error(err);
    showFallback(message);
  };

  App.prototype.renderNow = function () {
    var scene = this.scenes[this.state.sceneIndex];
    var modeId = this.state.modeByScene[scene.id];
    this.renderer.sceneIndex = this.state.sceneIndex;
    this.renderer.draw(this.state.phase, { mode: modeId, bloom: this.state.bloom });
    this.updateHud();
    this.updateTimeUI();
    if (!this.ready) {
      this.ready = true;
      var diag = this.el.diag;
      if (diag) {
        diag.dataset.state = 'ready';
        diag.dataset.webgl = '2';
        diag.dataset.scene = scene.id;
        diag.dataset.scenes = this.scenes.map(function (s) { return s.id; }).join(',');
        diag.dataset.sceneCount = String(this.scenes.length);
        diag.dataset.quality = this.state.quality;
      }
      document.documentElement.setAttribute('data-cinematic', 'ready');
      if (this.el.loading) {
        this.el.loading.classList.add('done');
        var loading = this.el.loading;
        setTimeout(function () { loading.hidden = true; }, 650);
      }
    }
  };

  App.prototype.updateTimeUI = function () {
    var scene = this.scenes[this.state.sceneIndex];
    var F = scene.times.length;
    var phase = clamp(this.state.phase, 0, 1);
    var time = phaseToTime(scene, phase);
    var tp = timeParts(scene, time);
    setText(this.el['time-value'], tp.value);
    setText(this.el['time-unit'], tp.unit);
    var fpos = phase * (F - 1);
    setText(this.el['frame-label'], 'FRAME ' + fpos.toFixed(1) + ' / ' + (F - 1));
    var end = timeParts(scene, scene.times[F - 1]);
    setText(this.el['duration-label'], 'SPAN 0 – ' + end.value + ' ' + end.unit);
    if (this.el.seek) {
      this.el.seek.value = String(Math.round(phase * 1000));
      this.el.seek.style.setProperty('--fill', (phase * 100).toFixed(2) + '%');
    }
    if (this.el['btn-play']) {
      this.el['btn-play'].textContent = this.state.playing ? '❚❚' : '▶';
      this.el['btn-play'].setAttribute('aria-label', this.state.playing ? 'Pause' : 'Play');
    }
  };

  App.prototype.updateHud = function () {
    var scene = this.scenes[this.state.sceneIndex];
    var fpos = this.state.phase * (scene.times.length - 1);
    var time = phaseToTime(scene, this.state.phase);
    var rows = statRows(scene, fpos, time);
    if (!this.statNodes || this.statKey !== scene.id || this.statNodes.length !== rows.length) {
      this.statKey = scene.id;
      this.statNodes = [];
      var wrap = this.el['hud-stats'];
      wrap.innerHTML = '';
      for (var i = 0; i < rows.length; i++) {
        var cell = document.createElement('div');
        cell.className = 'stat';
        var label = document.createElement('span');
        label.className = 'label';
        var value = document.createElement('span');
        value.className = 'value';
        var val = document.createElement('span');
        var unit = document.createElement('span');
        unit.className = 'unit';
        value.appendChild(val);
        value.appendChild(unit);
        cell.appendChild(label);
        cell.appendChild(value);
        wrap.appendChild(cell);
        this.statNodes.push({ label: label, value: val, unit: unit });
        label.textContent = rows[i].label;
        val.textContent = rows[i].value;
        unit.textContent = rows[i].unit || '';
      }
    }
    for (var j = 0; j < rows.length; j++) {
      var node = this.statNodes[j];
      if (node.value.textContent !== rows[j].value) node.value.textContent = rows[j].value;
      if (node.unit.textContent !== (rows[j].unit || '')) node.unit.textContent = rows[j].unit || '';
    }
  };

  App.prototype.currentMode = function () {
    var scene = this.scenes[this.state.sceneIndex];
    if (!scene.modes || !scene.modes.length) return null;
    return findMode(scene, this.state.modeByScene[scene.id]);
  };

  App.prototype.setMode = function (id) {
    var scene = this.scenes[this.state.sceneIndex];
    if (!scene.modes) return;
    var valid = false;
    for (var i = 0; i < scene.modes.length; i++) if (scene.modes[i].id === id) valid = true;
    if (!valid) return;
    this.state.modeByScene[scene.id] = id;
    var buttons = this.el['mode-buttons'].children;
    for (var b = 0; b < buttons.length; b++) {
      buttons[b].setAttribute('aria-pressed', buttons[b].dataset.mode === id ? 'true' : 'false');
    }
    this.updateColorbar();
    this.updateHud();
    this.needsRender = true;
  };

  App.prototype.updateColorbar = function () {
    var scene = this.scenes[this.state.sceneIndex];
    var mode = this.currentMode();
    var cb = mode && mode.colorbar ? mode.colorbar : (scene.colorbar || null);
    var legend = mode && mode.legend ? mode.legend : null;
    var block = this.el['colorbar-block'];
    if (!cb && !legend) {
      block.hidden = true;
      this.setNote();
      return;
    }
    block.hidden = false;
    if (legend) {
      this.el['colorbar-head'].style.display = 'none';
      this.el.colorbar.style.display = 'none';
      this.el['colorbar-scale'].style.display = 'none';
      this.el.legend.style.display = 'flex';
      this.el.legend.innerHTML = '';
      for (var i = 0; i < legend.length; i++) {
        var item = legend[i];
        var row = document.createElement('div');
        row.className = 'legend-item';
        var chip = document.createElement('span');
        chip.className = 'chip';
        chip.style.background = item.color;
        var label = document.createElement('span');
        label.textContent = item.label;
        var value = document.createElement('span');
        value.className = 'legend-value';
        value.textContent = item.value;
        row.appendChild(chip);
        row.appendChild(label);
        row.appendChild(value);
        this.el.legend.appendChild(row);
      }
      this.setNote();
      return;
    }
    this.el['colorbar-head'].style.display = 'flex';
    this.el.colorbar.style.display = 'block';
    this.el['colorbar-scale'].style.display = 'flex';
    this.el.legend.style.display = 'none';
    setText(this.el['colorbar-label'], cb.label || 'Field');
    setText(this.el['colorbar-unit'], cb.unit || '');
    drawColorbar(this.el.colorbar, cb.ramp || 'inferno', cb);
    setText(this.el['cb-min'], formatBig(cb.min));
    setText(this.el['cb-mid'], formatBig(cb.log ? Math.sqrt(cb.min * cb.max) : (cb.min + cb.max) / 2));
    setText(this.el['cb-max'], formatBig(cb.max));
    this.setNote();
  };

  App.prototype.setNote = function () {
    var scene = this.scenes[this.state.sceneIndex];
    var mode = this.currentMode();
    var note = HUD_NOTES[scene.kind] || '';
    if (mode) {
      if (scene.kind === 'gas') {
        if (mode.id === 'fire') note = 'Fire: blackbody emission from temperature, soot-like extinction from products and unburned fuel. Gains are illustrative.';
        else if (mode.id === 'schlieren') note = 'Schlieren: line integral of |density gradient|. A visual analogue, not a knife-edge deflection solve.';
        else if (mode.id === 'pressure') note = 'Pressure: false-colour pressure on a log scale with density-weighted opacity. Mapping is illustrative.';
      } else if (scene.kind === 'weather') {
        if (mode.id === 'combined') note = 'Cloud, rain and smoke share one Beer–Lambert march; smoke/rain extinction is visually boosted on the coarse grid.';
        else if (mode.id === 'cloud') note = 'Cloud water only: white single scattering with a forward Henyey–Greenstein phase function.';
        else if (mode.id === 'rain') note = 'Rain water only: extinction boosted for visibility at 16³ resolution.';
        else if (mode.id === 'smoke') note = 'Smoke tracer only: brown-grey absorbing/scattering plume; extinction is a visual gain.';
      }
    }
    setText(this.el['hud-note'], note);
  };

  App.prototype.updateSceneUI = function () {
    var self = this;
    var scene = this.scenes[this.state.sceneIndex];
    var i = this.state.sceneIndex;
    setText(this.el.eyebrow, scene.eyebrow);
    setText(this.el['scene-title'], scene.title);
    setText(this.el['scene-subtitle'], scene.subtitle);
    setText(this.el['hud-scene'], scene.kind.toUpperCase());
    document.title = 'Physis · ' + scene.title + ' — Cinematic';
    var navButtons = this.el['scene-nav'].children;
    for (var j = 0; j < navButtons.length; j++) navButtons[j].setAttribute('aria-pressed', j === i ? 'true' : 'false');
    var modes = scene.modes || [];
    var modeBlock = this.el['mode-block'];
    modeBlock.hidden = modes.length === 0;
    var wrap = this.el['mode-buttons'];
    wrap.innerHTML = '';
    if (modes.length) {
      var active = this.state.modeByScene[scene.id] || modes[0].id;
      for (var m = 0; m < modes.length; m++) {
        (function (mode) {
          var b = document.createElement('button');
          b.type = 'button';
          b.textContent = mode.label;
          b.dataset.mode = mode.id;
          b.setAttribute('aria-pressed', mode.id === active ? 'true' : 'false');
          b.addEventListener('click', function () { self.setMode(mode.id); });
          wrap.appendChild(b);
        })(modes[m]);
      }
    }
    this.statKey = '';
    this.statNodes = null;
    this.updateColorbar();
    setText(this.el['about-title'], scene.title);
    setText(this.el['about-text'], scene.about);
    var ul = this.el['about-limits'];
    ul.innerHTML = '';
    (scene.limits || []).forEach(function (limit) {
      var li = document.createElement('li');
      li.textContent = limit;
      ul.appendChild(li);
    });
    var kindData = scene[scene.kind] || {};
    var command = kindData.sim && kindData.sim.command ? kindData.sim.command : '—';
    setText(this.el['about-command'], command);
    setText(this.el['about-technique'], TECHNIQUE[scene.kind] || '');
    var date = (this.payload.generated || '').slice(0, 10);
    setText(this.el['provenance'], 'Physis CSV data · ' + scene.eyebrow + ' · built ' + date + ' · offline WebGL2 · lighting, exposure and transfer gains are cinematic');
    this.updateHud();
    this.updateTimeUI();
  };

  App.prototype.switchScene = function (idx) {
    if (idx < 0 || idx >= this.scenes.length || idx === this.state.sceneIndex) return;
    this.state.phaseByScene[this.state.sceneIndex] = this.state.phase;
    this.state.sceneIndex = idx;
    this.renderer.sceneIndex = idx;
    var prev = this.state.phaseByScene[idx];
    this.state.phase = prev == null ? 0 : prev;
    if (this.el['about-panel'] && !this.el['about-panel'].hidden) {
      this.el['about-panel'].hidden = true;
      if (this.el['btn-about']) this.el['btn-about'].setAttribute('aria-expanded', 'false');
    }
    this.updateSceneUI();
    this.needsRender = true;
  };

  function showFallback(message) {
    var fallback = document.getElementById('fallback');
    var fallbackMessage = document.getElementById('fallback-message');
    var loading = document.getElementById('loading');
    var diag = document.getElementById('diag');
    if (fallbackMessage) fallbackMessage.textContent = message || 'Unknown WebGL error.';
    if (fallback) fallback.hidden = false;
    if (loading) loading.hidden = true;
    if (diag) {
      diag.dataset.state = 'fallback';
      diag.dataset.error = String(message || '');
    }
    document.documentElement.setAttribute('data-cinematic', 'fallback');
    if (window.PhysisCinematic) {
      window.PhysisCinematic.ready = false;
      window.PhysisCinematic.error = String(message || '');
    }
  }

  function boot() {
    window.PhysisCinematic = { ready: false, app: null, error: null };
    var dataEl = document.getElementById('physis-cinematic-data');
    if (!dataEl) {
      showFallback('The embedded data block is missing from this page.');
      return;
    }
    var payload;
    try {
      payload = JSON.parse(dataEl.textContent);
    } catch (err) {
      showFallback('The embedded simulation data could not be parsed: ' + (err && err.message ? err.message : err));
      return;
    }
    if (!payload || !payload.scenes || !payload.scenes.length) {
      showFallback('No scenes were packed into this page.');
      return;
    }
    var app;
    try {
      app = new App(payload);
    } catch (err) {
      showFallback(err && err.message ? err.message : String(err));
      return;
    }
    window.PhysisCinematic = {
      ready: false,
      app: app,
      error: null,
      setScene: function (id) {
        var idx = app.idToIndex[id];
        if (idx != null) { app.switchScene(idx); app.renderNowNow(); }
      },
      setMode: function (id) { app.setMode(id); app.renderNowNow(); },
      setPhase: function (phase) { app.state.phase = clamp(phase, 0, 1); app.state.phaseByScene[app.state.sceneIndex] = app.state.phase; app.renderNowNow(); },
      redraw: function () { app.renderNowNow(); }
    };
    try {
      app.start();
    } catch (err) {
      window.PhysisCinematic.error = String(err && err.message ? err.message : err);
      if (window.console && console.error) console.error(err);
      showFallback(err && err.message ? err.message : String(err));
    }
  }

  App.prototype.renderNowNow = function () {
    this.needsRender = false;
    this.renderNow();
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
