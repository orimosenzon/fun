// Sky dome: scattering table + sun disc and glow + two procedural cloud layers lit by the sun.
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';

export function buildSky(scene) {
  const mat = new THREE.ShaderMaterial({
    uniforms: { ...U },
    side: THREE.BackSide, depthWrite: false, depthTest: true,
    vertexShader: /* glsl */`
      varying vec3 vDir;
      void main() { vDir = position; vec4 p = projectionMatrix * viewMatrix * vec4(position * 1000.0 + cameraPosition, 1.0); gl_Position = p.xyww; }`,
    fragmentShader: /* glsl */`
      precision highp float;
      ${GLSL_COMMON}
      varying vec3 vDir; uniform sampler2D uCloudTex; uniform vec3 uCloudRes;
      float cloudN(vec2 p) { return 0.5 * vnoise(p * 16.0) + 0.27 * vnoise(p * 37.0 + 11.0) + 0.15 * vnoise(p * 83.0 + 5.0) + 0.08 * vnoise(p * 190.0); }
      void main() {
        vec3 d = normalize(vDir);
        if (uClipY > -1e8) d.y = abs(d.y);
        vec3 col = skyLUT(d);
        float mu = dot(d, uSunDir);
        // sun disc with limb darkening, and a tight glow
        float disc = smoothstep(0.99985, 0.99996, mu);
        if (uWx.w > 0.5) {                                  // the moon, with its seas, and the stars
          vec3 mx = normalize(cross(uSunDir, vec3(0.0, 1.0, 0.0))), my = cross(mx, uSunDir); vec2 mq = vec2(dot(d, mx), dot(d, my)) / 0.021; float mr = dot(mq, mq);
          if (mu > 0.0 && mr < 1.0) { float seas = vfine(mq * 2.1 + 40.0) * 0.6 + vfine(mq * 5.0 + 9.0) * 0.4; col += vec3(1.5, 1.45, 1.3) * (0.55 + 0.6 * seas) * smoothstep(1.0, 0.9, mr) * (1.0 - uWx.x); }
          col += vec3(0.22, 0.28, 0.42) * (0.10 * pow(max(mu, 0.0), 300.0) + 0.05 * pow(max(mu, 0.0), 30.0)) * (1.0 - uWx.x);
          vec3 q = d * 210.0, qi = floor(q), qf = fract(q) - 0.5; vec4 h = textureLod(uNoise, (qi.xy + qi.z * vec2(37.0, 17.0) + 0.5) / 256.0, 0.0); float mag = pow(h.b, 9.0), st = smoothstep(0.30, 0.0, length(qf - (vec3(h.rg, fract(h.r * 7.0 + h.g * 3.0)) - 0.5) * 0.6)) * step(0.955, h.a) * (0.25 + 2.4 * mag);
          float band = exp(-pow(dot(d, normalize(vec3(0.45, 0.35, -0.82))) * 3.6, 2.0)); col += (mix(vec3(0.8, 0.9, 1.2), vec3(1.2, 1.0, 0.8), h.r) * st * (0.8 + 0.2 * sin(uTime * (3.0 + 5.0 * h.g) + h.r * 60.0)) + vec3(0.030, 0.036, 0.055) * band * (0.3 + 1.1 * fbm3(d.xz * 9.0 + d.y * 5.0))) * smoothstep(0.0, 0.14, d.y) * (1.0 - uWx.x);
        } else col += uSunCol * (disc * 60.0 + pow(max(mu, 0.0), 900.0) * 3.0 + pow(max(mu, 0.0), 60.0) * 0.12) * (1.0 - uWx.x);   // no sun disc through an overcast
        if (uCloudRes.z > 0.5) {
          // the clouds of render/clouds.js, made small: five taps hide the grain of the march
          vec2 uv = gl_FragCoord.xy / uCloudRes.xy, px = 1.0 / vec2(textureSize(uCloudTex, 0));
          vec4 c = texture2D(uCloudTex, uv) * 0.28 + 0.18 * (texture2D(uCloudTex, uv + px * vec2(1.0, 0.5)) + texture2D(uCloudTex, uv + px * vec2(-0.5, 1.0)) + texture2D(uCloudTex, uv + px * vec2(-1.0, -0.5)) + texture2D(uCloudTex, uv + px * vec2(0.5, -1.0)));
          if (d.y > 0.004) {
            // cirrus, high above them: long threads combed by the wind
            float t2 = (11000.0 - cameraPosition.y) / d.y;
            vec2 q = (cameraPosition.xz + d.xz * t2) / 30000.0 + uTime * 0.0006;
            q += 0.10 * vec2(vsmooth(q * 3.0), vsmooth(q * 3.0 + 40.0)) + 0.012 * vec2(vsmooth(q * 21.0 + 9.0), vsmooth(q * 21.0 + 60.0));
            float ci = (0.46 * vsmooth(q * vec2(13.0, 4.0)) + 0.32 * vsmooth(q * vec2(41.0, 9.0) + 3.0) + 0.22 * vsmooth(q * vec2(97.0, 19.0) + 9.0)) * (0.55 + 0.75 * vsmooth(q * 5.0 + 77.0));
            col += smoothstep(0.34, 0.95, ci) * (uSunCol * (0.13 + 0.5 * pow(max(mu, 0.0), 8.0)) + uAmbSky * 0.10) * exp(-t2 / 80000.0);
          }
          col = col * c.a + c.rgb;
        } else if (d.y > 0.004) {
          // cumulus deck
          float t = (uCloud.y - cameraPosition.y) / d.y;
          vec2 xz = cameraPosition.xz + d.xz * t;
          vec2 p = xz / 9000.0 + vec2(uTime * 0.0012, uTime * 0.0005);
          float n = cloudN(p);
          float lo = 1.0 - uCloud.x - 0.1;
          float dens = smoothstep(lo, lo + 0.26, n);
          // self-shadowing: density towards the sun
          vec2 sdir = normalize(uSunDir.xz + 1e-4) * (0.012 + 0.03 * (1.0 - uSunDir.y));
          float n2 = cloudN(p + sdir), n3 = cloudN(p + sdir * 2.4);
          float shade = clamp(1.0 - 2.6 * max(n2 - lo, 0.0) - 1.6 * max(n3 - lo, 0.0), 0.0, 1.0);
          float edge = 1.0 - smoothstep(0.0, 0.5, dens);
          float fwd = pow(max(mu, 0.0), 6.0);
          vec3 lit = uSunCol * (0.5 + 0.9 * shade + 2.2 * fwd * edge) + uAmbSky * 0.9;
          vec3 dark = uAmbSky * 0.55 + uSunCol * 0.06;
          vec3 cc = mix(dark, lit, 0.25 + 0.75 * shade) * 0.52;
          cc = mix(cc, skyLUT(d) * (0.78 + 0.34 * shade), uWx.x);                 // an overcast is lit from within, evenly
          float far = exp(-t / 52000.0);
          cc = mix(skyLUT(normalize(vec3(d.x, 0.03, d.z))), cc, far);
          col = mix(col, cc, dens * smoothstep(0.004, 0.05, d.y) * (0.35 + 0.65 * far) * 0.96);
          // thin cirrus far above
          float t2 = (11000.0 - cameraPosition.y) / d.y;
          vec2 q = (cameraPosition.xz + d.xz * t2) / 30000.0 + uTime * 0.0006;
          float ci = smoothstep(0.52, 0.8, 0.6 * vnoise(q * vec2(40.0, 12.0)) + 0.4 * vnoise(q * vec2(90.0, 30.0) + 3.0));
          col += ci * (uSunCol * (0.10 + 0.5 * pow(max(mu, 0.0), 8.0)) + uAmbSky * 0.08) * exp(-t2 / 90000.0) * (1.0 - dens);
        }
        gl_FragColor = vec4(col, 1.0);
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 3), mat);
  mesh.frustumCulled = false; mesh.renderOrder = 500; mesh.matrixAutoUpdate = false;
  scene.add(mesh);
  return mesh;
}
