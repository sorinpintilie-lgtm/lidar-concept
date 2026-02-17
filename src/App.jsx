import React, { Suspense, useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { ScrollControls, Scroll, useScroll, Environment } from "@react-three/drei";
import { EffectComposer, Bloom } from "@react-three/postprocessing";

// ---------- LiDAR Point Cloud (custom shader) ----------
function LidarCloud({ count = 90_000, depth = 70 }) {
  const pointsRef = useRef();
  const matRef = useRef();
  const scroll = useScroll();

  const { positions, colors, baseY } = useMemo(() => {
    // Ground point-cloud: scan reveals terrain, not floating particles
    const width = 40;
    const rows = 420;
    const cols = Math.floor(count / rows);
    const total = rows * cols;

    const positions = new Float32Array(total * 3);
    const colors = new Float32Array(total * 3);
    const baseY = new Float32Array(total);

    const hash2 = (x, z) => {
      const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
      return s - Math.floor(s);
    };

    const noise2 = (x, z) => {
      const ix = Math.floor(x);
      const iz = Math.floor(z);
      const fx = x - ix;
      const fz = z - iz;

      const ux = fx * fx * (3 - 2 * fx);
      const uz = fz * fz * (3 - 2 * fz);

      const a = hash2(ix, iz);
      const b = hash2(ix + 1, iz);
      const c = hash2(ix, iz + 1);
      const d = hash2(ix + 1, iz + 1);

      const ab = a + (b - a) * ux;
      const cd = c + (d - c) * ux;
      return ab + (cd - ab) * uz;
    };

    const fbm = (x, z, oct = 5) => {
      let value = 0;
      let amp = 0.5;
      let freq = 1;
      for (let o = 0; o < oct; o++) {
        value += (noise2(x * freq, z * freq) * 2 - 1) * amp;
        freq *= 2.03;
        amp *= 0.5;
      }
      return value;
    };

    let i = 0;
    for (let r = 0; r < rows; r++) {
      const vz = r / (rows - 1);
      const z = -vz * depth;
      for (let c = 0; c < cols; c++) {
        const vx = c / (cols - 1);
        const x = (vx - 0.5) * width;

        const n1 = fbm(x * 0.11, z * 0.11, 5);
        const n2 = fbm(x * 0.27 + 31.7, z * 0.27 - 19.3, 4);
        const n3 = fbm(x * 0.62 - 7.4, z * 0.62 + 11.8, 3);
        const ridge = 1.0 - Math.abs(fbm(x * 0.19 + 2.1, z * 0.19 - 3.7, 4));
        const crater = Math.pow(Math.max(0, fbm(x * 0.08 - 40.0, z * 0.08 + 25.0, 4)), 2.0);
        const micro = (noise2(x * 1.6 + 123.4, z * 1.6 - 51.2) * 2 - 1) * 0.03;

        const height =
          -1.22 +
          n1 * 0.72 +
          n2 * 0.34 +
          n3 * 0.16 +
          ridge * 0.22 -
          crater * 0.18 +
          micro;

        const offsetX = Math.sin(z * 0.45 + x * 0.2) * 0.12;
        const offsetZ = Math.cos(x * 0.28 + z * 0.34) * 0.08;
        const scatterX = (hash2(r * 1.37 + 1.0, c * 2.11 + 3.0) - 0.5) * 0.34;
        const scatterZ = (hash2(r * 2.73 + 9.0, c * 1.19 + 5.0) - 0.5) * 0.34;

        positions[i * 3 + 0] = x + offsetX + scatterX;
        positions[i * 3 + 1] = height;
        positions[i * 3 + 2] = z + offsetZ + scatterZ;
        baseY[i] = height;

        colors[i * 3 + 0] = 0.1;
        colors[i * 3 + 1] = 0.16;
        colors[i * 3 + 2] = 0.24;
        i++;
      }
    }

    return { positions, colors, baseY };
  }, [count, depth]);

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return g;
  }, [positions, colors]);

  useFrame((_, delta) => {
    const t = scroll.offset;
    const scanZ = -t * depth;

    const pos = geometry.attributes.position.array;
    const col = geometry.attributes.color.array;
    const total = pos.length / 3;
    for (let i = 0; i < total; i++) {
      const x = pos[i * 3 + 0];
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      const dz = Math.abs(z - scanZ);
      const band = Math.max(0, 1 - dz / 0.35);
      const trail = z > scanZ ? Math.exp(-(z - scanZ) * 2.4) : 0.0;
      const intensity = Math.min(1, band * 1.2 + trail * 0.7);

      // subtle point jitter while scanning for LiDAR feel
      pos[i * 3 + 1] = baseY[i] + Math.sin(x * 8 + z * 12 + t * 20) * 0.002 + band * 0.012;

      // Elevation-based LiDAR palette: low=blue, mid=green, high=red
      const h = THREE.MathUtils.clamp((y + 1.75) / 1.8, 0, 1);
      let r = 0;
      let g = 0;
      let b = 0;

      if (h < 0.5) {
        const k = h / 0.5;
        r = 0.0;
        g = k;
        b = 1.0 - k;
      } else {
        const k = (h - 0.5) / 0.5;
        r = k;
        g = 1.0 - k;
        b = 0.0;
      }

      const lift = 0.25 + intensity * 0.75;
      col[i * 3 + 0] = r * lift;
      col[i * 3 + 1] = g * lift;
      col[i * 3 + 2] = b * lift;
    }
    geometry.attributes.position.needsUpdate = true;
    geometry.attributes.color.needsUpdate = true;

    if (pointsRef.current) pointsRef.current.rotation.z = 0;

    if (matRef.current) {
      const reveal = THREE.MathUtils.smoothstep(t, 0.08, 0.34);
      matRef.current.opacity = 0.02 + reveal * 0.93;
    }
  });

  return (
    <points ref={pointsRef} geometry={geometry} frustumCulled={false}>
      <pointsMaterial
        ref={matRef}
        size={0.04}
        sizeAttenuation
        transparent
        opacity={0.95}
        vertexColors
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </points>
  );
}

function CameraRig({ depth = 70 }) {
  const scroll = useScroll();
  const camPos = useRef(new THREE.Vector3());
  const lookPos = useRef(new THREE.Vector3());

  useFrame(({ camera }) => {
    const t = scroll.offset;
    const tA = THREE.MathUtils.smoothstep(t, 0.0, 0.22);  // face-down reveal
    const tB = THREE.MathUtils.smoothstep(t, 0.22, 0.62); // forward fly
    const tC = THREE.MathUtils.smoothstep(t, 0.62, 1.0);  // zoom out + orbit

    const centerZ = -depth * 0.56;

    const startPos = new THREE.Vector3(0, -3.3, 6.5);
    const revealPos = new THREE.Vector3(0, 1.0, 2.0);
    const flyPos = new THREE.Vector3(0, 1.6, -depth * 0.38);

    const orbitAngle = tC * Math.PI * 1.45;
    const orbitRadius = THREE.MathUtils.lerp(5.0, 21.0, tC);
    const orbitPos = new THREE.Vector3(
      Math.sin(orbitAngle) * orbitRadius,
      THREE.MathUtils.lerp(2.4, 4.0, tC),
      centerZ + Math.cos(orbitAngle) * orbitRadius * 0.9
    );

    // Fixed path from scroll value (no inertial lag, no game-like bounce)
    if (t < 0.22) camPos.current.copy(startPos).lerp(revealPos, tA);
    else if (t < 0.62) camPos.current.copy(revealPos).lerp(flyPos, tB);
    else camPos.current.copy(flyPos).lerp(orbitPos, tC);

    const lookStart = new THREE.Vector3(0, -8.2, camPos.current.z - 0.2);
    const lookReveal = new THREE.Vector3(0, -1.25, camPos.current.z - 5.0);
    const lookOrbit = new THREE.Vector3(0, -1.2, centerZ);

    if (t < 0.22) lookPos.current.copy(lookStart).lerp(lookReveal, tA);
    else if (t < 0.62) lookPos.current.copy(lookReveal);
    else lookPos.current.copy(lookReveal).lerp(lookOrbit, tC);

    camera.position.copy(camPos.current);
    camera.lookAt(lookPos.current);
  });
  return null;
}

export default function App() {
  const depth = 70;

  return (
    <div style={{ height: "100vh" }}>
      <Canvas
        dpr={[1, 1.75]}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        camera={{ fov: 70, position: [0, -2.4, 2.8], near: 0.1, far: 120 }}
      >
        <color attach="background" args={["#05060a"]} />
        <Suspense fallback={null}>
          <Environment preset="night" />
        </Suspense>

        <ScrollControls pages={5} damping={0.12}>
          <CameraRig depth={depth} />
          <LidarCloud depth={depth} />

          <EffectComposer multisampling={0}>
            <Bloom intensity={0.8} luminanceThreshold={0.35} mipmapBlur />
          </EffectComposer>

          <Scroll html>
            <HtmlOverlay />
          </Scroll>
        </ScrollControls>
      </Canvas>

      <style>{`
        html, body, #root { height: 100%; }
        body { margin: 0; background: #05060a; }
      `}</style>
    </div>
  );
}

function HtmlOverlay() {
  // Optional, tiny overlay. Keep it simple.
  return (
    <div
      style={{
        position: "fixed",
        left: 16,
        top: 16,
        color: "rgba(255,255,255,0.88)",
        fontFamily:
          "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial",
        pointerEvents: "none",
        background: "rgba(255,255,255,0.06)",
        border: "1px solid rgba(255,255,255,0.10)",
        borderRadius: 999,
        padding: "10px 14px",
        backdropFilter: "blur(10px)",
      }}
    >
      LiDAR scan scroller — scroll ↓
    </div>
  );
}
