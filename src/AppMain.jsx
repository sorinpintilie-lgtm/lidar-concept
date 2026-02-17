import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { ScrollControls, useScroll, Environment, useGLTF } from "@react-three/drei";
import { EffectComposer, Bloom } from "@react-three/postprocessing";

// ---------- LiDAR Point Cloud (custom shader) ----------
function LidarCloud({ count = 500_000, depth = 140 }) {
  const pointsRef = useRef();
  const matRef = useRef();
  const scroll = useScroll();

  const { positions, colors, baseY } = useMemo(() => {
    // Ground point-cloud: scan reveals terrain, not floating particles
    const width = 84;
    const rows = 560;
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

        const n1 = fbm(x * 0.06, z * 0.06, 6);
        const n2 = fbm(x * 0.18 + 31.7, z * 0.18 - 19.3, 5);
        const n3 = fbm(x * 0.42 - 7.4, z * 0.42 + 11.8, 4);
        const ridge = 1.0 - Math.abs(fbm(x * 0.19 + 2.1, z * 0.19 - 3.7, 4));
        const crater = Math.pow(Math.max(0, fbm(x * 0.08 - 40.0, z * 0.08 + 25.0, 4)), 2.0);
        const micro = (noise2(x * 1.6 + 123.4, z * 1.6 - 51.2) * 2 - 1) * 0.03;
        const megaHill = Math.max(0, fbm(x * 0.03 + 5.0, z * 0.03 - 3.0, 5));
        const valley = Math.max(0, fbm(x * 0.045 - 13.0, z * 0.045 + 8.0, 4));

        const height =
          -1.45 +
          n1 * 1.25 +
          n2 * 0.62 +
          n3 * 0.28 +
          ridge * 0.22 -
          crater * 0.34 +
          megaHill * 1.4 -
          valley * 0.8 +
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
      const h = THREE.MathUtils.clamp((y + 2.2) / 3.6, 0, 1);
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

      const edgeX = Math.max(0, 1 - Math.abs(x) / 40);
      const edgeZ = Math.max(0, 1 - Math.abs(z + depth * 0.5) / (depth * 0.6));
      const edgeFade = edgeX * edgeZ;
      const lift = (0.2 + intensity * 0.8) * (0.45 + edgeFade * 0.55);
      col[i * 3 + 0] = r * lift;
      col[i * 3 + 1] = g * lift;
      col[i * 3 + 2] = b * lift;
    }
    geometry.attributes.position.needsUpdate = true;
    geometry.attributes.color.needsUpdate = true;

    if (pointsRef.current) pointsRef.current.rotation.z = 0;

    if (matRef.current) {
      const reveal = THREE.MathUtils.smoothstep(t, 0.08, 0.34);
      const outro = 1 - THREE.MathUtils.smoothstep(t, 0.72, 0.98);
      matRef.current.opacity = (0.02 + reveal * 0.93) * outro;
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

function CameraRig({ depth = 140 }) {
  const scroll = useScroll();
  const camPos = useRef(new THREE.Vector3());
  const lookPos = useRef(new THREE.Vector3());
  const tmpA = useRef(new THREE.Vector3());
  const tmpB = useRef(new THREE.Vector3());

  useFrame(({ camera }) => {
    const t = scroll.offset;
    const tA = THREE.MathUtils.smoothstep(t, 0.0, 0.18);  // face-down reveal
    const tB = THREE.MathUtils.smoothstep(t, 0.18, 0.56); // forward fly
    const tC = THREE.MathUtils.clamp((t - 0.9) / 0.1, 0, 1);  // final climb-up outro

    const startPos = new THREE.Vector3(0, -3.6, 8.5);
    const revealPos = new THREE.Vector3(0, 1.0, 2.0);
    const flyPos = new THREE.Vector3(0, 2.1, -depth * 0.35);
    const climbPos = new THREE.Vector3(
      0,
      THREE.MathUtils.lerp(2.1, 30.0, tC),
      THREE.MathUtils.lerp(-depth * 0.35, -depth * 1.25, tC)
    );

    // Base cinematic path (keeps original beginning/end behavior)
    if (t < 0.18) tmpA.current.copy(startPos).lerp(revealPos, tA);
    else if (t < 0.56) {
      const flyX = Math.sin(tB * Math.PI) * 2.6;
      const flyY = THREE.MathUtils.lerp(revealPos.y, flyPos.y, tB) + Math.sin(tB * Math.PI * 1.2) * 0.32;
      const flyZ = THREE.MathUtils.lerp(revealPos.z, flyPos.z, tB);
      tmpA.current.set(flyX, flyY, flyZ);
    } else {
      tmpA.current.copy(flyPos).lerp(climbPos, THREE.MathUtils.smoothstep(t, 0.56, 1.0));
    }

    // Drone chase path used for story stages
    const droneX = Math.sin(t * Math.PI * 5.2) * 1.9;
    const droneY = 2.9;
    const droneZ = -t * depth + 1.6;
    const lift = THREE.MathUtils.smoothstep(t, 0.62, 0.86);
    tmpB.current.set(droneX * 0.88, droneY + 1.15 + lift * 0.45, droneZ + 3.8 + lift * 0.7);

    // Smooth attach/detach to avoid snapping
    const chaseIn = THREE.MathUtils.smoothstep(t, 0.16, 0.24);
    const chaseOut = 1 - THREE.MathUtils.smoothstep(t, 0.86, 0.94);
    const chaseMix = chaseIn * chaseOut;
    camPos.current.copy(tmpA.current).lerp(tmpB.current, chaseMix);

    const lookStart = new THREE.Vector3(0, -8.2, camPos.current.z - 0.2);
    const lookReveal = new THREE.Vector3(0, -1.25, camPos.current.z - 5.0);
    const lookClimb = new THREE.Vector3(
      0,
      THREE.MathUtils.lerp(-1.25, 38.0, tC),
      THREE.MathUtils.lerp(camPos.current.z - 5.0, camPos.current.z - 18.0, tC)
    );

    // Base look path
    if (t < 0.18) tmpA.current.copy(lookStart).lerp(lookReveal, tA);
    else if (t < 0.56) {
      const lookX = Math.sin(tB * Math.PI) * 1.4;
      tmpA.current.set(lookX, lookReveal.y, camPos.current.z - 5.0);
    } else {
      tmpA.current.copy(lookReveal).lerp(lookClimb, THREE.MathUtils.smoothstep(t, 0.56, 1.0));
    }

    // Stage-focused chase look
    const p1 = THREE.MathUtils.smoothstep(t, 0.16, 0.2) * (1 - THREE.MathUtils.smoothstep(t, 0.24, 0.28));
    const p2 = THREE.MathUtils.smoothstep(t, 0.26, 0.3) * (1 - THREE.MathUtils.smoothstep(t, 0.34, 0.38));
    const p3 = THREE.MathUtils.smoothstep(t, 0.36, 0.4) * (1 - THREE.MathUtils.smoothstep(t, 0.5, 0.54));
    const p4 = THREE.MathUtils.smoothstep(t, 0.5, 0.54) * (1 - THREE.MathUtils.smoothstep(t, 0.62, 0.66));
    const p5 = THREE.MathUtils.smoothstep(t, 0.62, 0.66) * (1 - THREE.MathUtils.smoothstep(t, 0.74, 0.78));
    const p6 = THREE.MathUtils.smoothstep(t, 0.74, 0.78) * (1 - THREE.MathUtils.smoothstep(t, 0.86, 0.9));

    const stageLook = new THREE.Vector3(droneX, droneY + 0.45, droneZ - 4.2)
      .lerp(new THREE.Vector3(droneX, 0.2, droneZ - 0.9), p1)
      .lerp(new THREE.Vector3(droneX, 1.1, droneZ - 1.2), p2)
      .lerp(new THREE.Vector3(droneX * 0.6, 1.2, droneZ - 2.0), p3)
      .lerp(new THREE.Vector3(droneX * 0.35, 0.65, droneZ - 3.4), p4)
      .lerp(new THREE.Vector3(droneX + Math.sin(t * 18) * 0.8, 0.95, droneZ - 2.6), p5)
      .lerp(new THREE.Vector3(droneX, 0.45, droneZ - 4.2), p6);

    lookPos.current.copy(tmpA.current).lerp(stageLook, chaseMix);

    camera.position.copy(camPos.current);
    camera.lookAt(lookPos.current);
  });
  return null;
}

function ScrollBridge() {
  const scroll = useScroll();

  useFrame(() => {
    window.dispatchEvent(new CustomEvent("lidar-scroll", { detail: scroll.offset }));
  });

  return null;
}

function LidarStageFX({ depth = 140 }) {
  const scroll = useScroll();
  const emissionRefs = useRef([]);
  const rayRefs = useRef([]);
  const tofRefs = useRef([]);
  const cloudRef = useRef();
  const sliceRefs = useRef([]);
  const gradeRefs = useRef([]);
  const obstacleRefs = useRef([]);
  const obstacleScanRefs = useRef([]);
  const corridorRefs = useRef([]);
  const corridorDotRefs = useRef([]);
  const stageZ = useMemo(() => [-depth * 0.24, -depth * 0.39, -depth * 0.54, -depth * 0.68], [depth]);

  const cloudGeom = useMemo(() => {
    const count = 900;
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = Math.pow(Math.random(), 0.55) * 2.8;
      const a = Math.random() * Math.PI * 2;
      const y = (Math.random() - 0.5) * 1.6;
      arr[i * 3 + 0] = Math.cos(a) * r;
      arr[i * 3 + 1] = y;
      arr[i * 3 + 2] = Math.sin(a) * r;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    return g;
  }, []);

  useFrame(({ clock }) => {
    const t = scroll.offset;
    const scanZ = -t * depth;
    const time = clock.getElapsedTime();
    const p1 = THREE.MathUtils.smoothstep(t, 0.16, 0.2) * (1 - THREE.MathUtils.smoothstep(t, 0.24, 0.28));
    const p2 = THREE.MathUtils.smoothstep(t, 0.26, 0.3) * (1 - THREE.MathUtils.smoothstep(t, 0.34, 0.38));
    const p3 = THREE.MathUtils.smoothstep(t, 0.36, 0.4) * (1 - THREE.MathUtils.smoothstep(t, 0.5, 0.54));
    const p4 = THREE.MathUtils.smoothstep(t, 0.5, 0.54) * (1 - THREE.MathUtils.smoothstep(t, 0.62, 0.66));
    const p5 = THREE.MathUtils.smoothstep(t, 0.62, 0.66) * (1 - THREE.MathUtils.smoothstep(t, 0.74, 0.78));
    const p6 = THREE.MathUtils.smoothstep(t, 0.74, 0.78) * (1 - THREE.MathUtils.smoothstep(t, 0.86, 0.9));
    const p6Seq = THREE.MathUtils.clamp((t - 0.74) / 0.14, 0, 1);

    const droneX = Math.sin(t * Math.PI * 5.2) * 1.6;
    const droneZ = scanZ + 1.6;

    // Stage 1: laser emission pulses (concentric rings)
    for (let i = 0; i < 3; i++) {
      const ring = emissionRefs.current[i];
      if (!ring) continue;
      const phase = (time * 0.7 + i * 0.33) % 1;
      const s = 0.45 + phase * (1.6 + p1 * 2.8);
      ring.position.set(droneX, 0.08, droneZ - 0.3);
      ring.rotation.x = -Math.PI / 2;
      ring.scale.setScalar(s);
      ring.material.opacity = (1 - phase) * 0.55 * p1;
    }

    // Stage 2: time-of-flight rays from drone altitude to terrain
    const rayStrength = p2;
    for (let i = 0; i < 13; i++) {
      const ray = rayRefs.current[i];
      if (!ray) continue;
      const lane = -6 + i;
      const sweep = Math.sin(time * 5.4 + i * 0.35) * 0.15;
      ray.position.set(droneX + lane * 0.12 + sweep, 2.55, droneZ - 0.55 + Math.cos(i * 0.6) * 0.1);
      ray.scale.y = 2.2 + Math.sin(time * 4.2 + i) * 0.22 + p2 * 0.85;
      ray.material.opacity = rayStrength * (0.3 + (i % 4) * 0.05);
    }

    // Stage 2 helper: timing pulse around drone body
    for (let i = 0; i < 2; i++) {
      const ring = tofRefs.current[i];
      if (!ring) continue;
      const phase = (time * 1.3 + i * 0.5) % 1;
      ring.position.set(droneX, 2.85, droneZ + 0.15);
      ring.rotation.x = Math.PI / 2;
      ring.scale.setScalar(0.7 + phase * 0.9);
      ring.material.opacity = p2 * (1 - phase) * 0.55;
    }

    // Stage 3: local point-cloud buildup cluster
    if (cloudRef.current) {
      const cloudStrength = p3;
      cloudRef.current.position.set(droneX * 0.6, 1.25, droneZ - 2.0);
      cloudRef.current.rotation.y = time * 0.4;
      cloudRef.current.material.opacity = cloudStrength * 0.75;
      cloudRef.current.scale.setScalar(0.55 + cloudStrength * 0.75);
    }

    // Stage 4: analyzed terrain slices (layered model)
    const sliceStrength = p4;
    for (let i = 0; i < 3; i++) {
      const slice = sliceRefs.current[i];
      if (!slice) continue;
      slice.position.set(droneX * 0.35, 0.16 + i * 0.2, droneZ - 3.4);
      slice.rotation.x = -Math.PI / 2;
      slice.scale.set(1 + i * 0.24, 1 + i * 0.24, 1);
      slice.material.opacity = sliceStrength * (0.28 - i * 0.06);
    }

    // Stage 4 helper: slope extraction bars (terrain degrees)
    for (let i = 0; i < 9; i++) {
      const g = gradeRefs.current[i];
      if (!g) continue;
      const gx = -2.2 + (i % 3) * 2.2;
      const gz = droneZ - 3.5 - Math.floor(i / 3) * 1.7;
      const slope = (Math.sin(i * 1.17 + time * 0.35) * 0.22 + 0.26) * sliceStrength;
      g.position.set(droneX + gx * 0.55, 0.18 + i * 0.01, gz);
      g.rotation.z = slope;
      g.scale.y = 0.5 + sliceStrength * (1.2 + (i % 3) * 0.35);
      g.material.opacity = sliceStrength * 0.5;
    }

    // Stage 5: obstacle extraction pillars
    for (let i = 0; i < 6; i++) {
      const obs = obstacleRefs.current[i];
      if (!obs) continue;
      const lane = -2.5 + i;
      obs.position.set(droneX + lane * 0.9, 0.2 + Math.abs(Math.sin(time + i)) * 0.35, droneZ - 1.8 - i * 0.5);
      obs.scale.y = 0.5 + p5 * (1.6 + (i % 2) * 0.9);
      obs.material.opacity = p5 * 0.48;

      const scan = obstacleScanRefs.current[i];
      if (scan) {
        const wave = THREE.MathUtils.clamp((p5 * 6) - i * 0.6, 0, 1);
        scan.position.set(obs.position.x, 0.12, obs.position.z);
        scan.rotation.x = -Math.PI / 2;
        scan.scale.setScalar(0.8 + wave * 1.6);
        scan.material.opacity = wave * 0.45;
      }
    }

    // Stage 6: final route corridor
    for (let i = 0; i < 2; i++) {
      const c = corridorRefs.current[i];
      if (!c) continue;
      const side = i === 0 ? -1 : 1;
      c.position.set(droneX + side * 2.4, 0.25, droneZ - 4.2);
      c.scale.y = 1 + p6 * 0.5;
      c.material.opacity = p6 * 0.5;
    }

    // Stage 6 helper: sequential route dots showing way forward
    for (let i = 0; i < 24; i++) {
      const d = corridorDotRefs.current[i];
      if (!d) continue;
      const k = i / 23;
      const zPath = droneZ - 0.8 - k * 8.8;
      const xPath = Math.sin((t + k * 0.08) * Math.PI * 5.2) * 1.45;
      d.position.set(xPath, 0.2, zPath);
      const on = k <= p6Seq ? 1 : 0;
      d.material.opacity = p6 * (on ? 0.7 : 0.08);
      d.scale.setScalar(on ? 1.05 : 0.8);
    }
  });

  return (
    <group>
      {[0, 1, 2].map((i) => (
        <mesh key={`em-${i}`} ref={(el) => (emissionRefs.current[i] = el)}>
          <torusGeometry args={[2.6, 0.035, 10, 64]} />
          <meshBasicMaterial color="#7fbaff" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {Array.from({ length: 13 }).map((_, i) => (
        <mesh key={`ray-${i}`} ref={(el) => (rayRefs.current[i] = el)}>
          <cylinderGeometry args={[0.03, 0.02, 1, 8]} />
          <meshBasicMaterial color="#7cf2df" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {[0, 1].map((i) => (
        <mesh key={`tof-${i}`} ref={(el) => (tofRefs.current[i] = el)}>
          <torusGeometry args={[0.65, 0.018, 8, 48]} />
          <meshBasicMaterial color="#7cf2df" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      <points ref={cloudRef} geometry={cloudGeom} position={[0, 1.2, stageZ[2]]}>
        <pointsMaterial size={0.08} transparent opacity={0} color="#ffc67f" blending={THREE.AdditiveBlending} depthWrite={false} />
      </points>

      {[0, 1, 2].map((i) => (
        <mesh key={`slice-${i}`} ref={(el) => (sliceRefs.current[i] = el)}>
          <ringGeometry args={[4.2 + i * 1.2, 4.45 + i * 1.2, 72]} />
          <meshBasicMaterial color="#c4bbff" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {Array.from({ length: 9 }).map((_, i) => (
        <mesh key={`grade-${i}`} ref={(el) => (gradeRefs.current[i] = el)}>
          <boxGeometry args={[0.16, 1, 0.16]} />
          <meshBasicMaterial color="#d4ccff" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {Array.from({ length: 6 }).map((_, i) => (
        <mesh key={`obs-${i}`} ref={(el) => (obstacleRefs.current[i] = el)}>
          <boxGeometry args={[0.24, 1, 0.24]} />
          <meshBasicMaterial color="#ff9f7a" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {Array.from({ length: 6 }).map((_, i) => (
        <mesh key={`obs-scan-${i}`} ref={(el) => (obstacleScanRefs.current[i] = el)}>
          <ringGeometry args={[0.35, 0.42, 36]} />
          <meshBasicMaterial color="#ffb39a" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {[0, 1].map((i) => (
        <mesh key={`corr-${i}`} ref={(el) => (corridorRefs.current[i] = el)} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[0.1, 7.2]} />
          <meshBasicMaterial color="#9ab6ff" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}

      {Array.from({ length: 24 }).map((_, i) => (
        <mesh key={`dot-${i}`} ref={(el) => (corridorDotRefs.current[i] = el)}>
          <sphereGeometry args={[0.06, 8, 8]} />
          <meshBasicMaterial color="#a8c0ff" transparent opacity={0} blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      ))}
    </group>
  );
}

function DroneScanner({ depth = 140 }) {
  const scroll = useScroll();
  const modelRef = useRef();
  const raysRef = useRef();
  const { scene } = useGLTF("/drone.glb");
  const drone = useMemo(() => scene.clone(true), [scene]);
  const rayGeom = useMemo(() => {
    const rayCount = 500;
    const vertices = new Float32Array(rayCount * 2 * 3);

    for (let i = 0; i < rayCount; i++) {
      const a = (i / rayCount) * Math.PI * 2;
      const radial = Math.pow(Math.random(), 0.68) * 2.8;
      const x = Math.cos(a) * radial;
      const z = -0.7 - Math.abs(Math.sin(a * 1.8)) * 6.8;

      // Start at scanner origin under drone
      vertices[i * 6 + 0] = 0;
      vertices[i * 6 + 1] = 0;
      vertices[i * 6 + 2] = 0;

      // End on ground in a forward cone footprint
      vertices[i * 6 + 3] = x;
      vertices[i * 6 + 4] = -3.2;
      vertices[i * 6 + 5] = z;
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(vertices, 3));
    return g;
  }, []);

  useFrame(({ clock }) => {
    const t = scroll.offset;
    const drift = Math.sin(t * Math.PI * 5.2) * 1.9;
    const z = -t * depth + 1.6;
    const y = 2.9 + Math.sin(clock.getElapsedTime() * 4.5) * 0.08;

    if (modelRef.current) {
      modelRef.current.position.set(drift, y, z);
      modelRef.current.rotation.set(0.03, Math.sin(clock.getElapsedTime() * 0.5) * 0.06 + drift * 0.04, 0);
    }

    if (raysRef.current) {
      raysRef.current.position.set(drift, y - 0.04, z - 0.25);
      raysRef.current.rotation.set(-0.08, Math.sin(clock.getElapsedTime() * 0.45) * 0.03 + drift * 0.02, 0);
      const burst = 0.86 + Math.max(0, Math.sin(clock.getElapsedTime() * 2.1)) * 0.32;
      raysRef.current.scale.set(1, 1, burst);
      raysRef.current.material.opacity = 0.045 + Math.max(0, Math.sin(clock.getElapsedTime() * 2.1)) * 0.03;
    }

  });

  return (
    <group>
      <primitive ref={modelRef} object={drone} scale={0.9} />
      <lineSegments ref={raysRef} geometry={rayGeom}>
        <lineBasicMaterial
          color="#7ab8d4"
          transparent
          opacity={0.05}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </lineSegments>
    </group>
  );
}

export default function App() {
  const depth = 140;

  return (
    <div style={{ position: "relative", minHeight: "100vh" }}>
      <Canvas
        style={{ position: "fixed", inset: 0, zIndex: 0 }}
        dpr={[1, 1.75]}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        camera={{ fov: 68, position: [0, -3.6, 8.5], near: 0.1, far: 280 }}
      >
        <color attach="background" args={["#05060a"]} />
        <fog attach="fog" args={["#05060a", 18, 240]} />
        <Suspense fallback={null}>
          <Environment preset="night" />
          <ScrollControls pages={5.2} damping={0.12}>
            <ScrollBridge />
            <CameraRig depth={depth} />
            <LidarCloud depth={depth} />
            <DroneScanner depth={depth} />
            <LidarStageFX depth={depth} />

            <EffectComposer multisampling={0}>
              <Bloom intensity={0.8} luminanceThreshold={0.35} mipmapBlur />
            </EffectComposer>
          </ScrollControls>
        </Suspense>
      </Canvas>

      <StoryOverlay />

      <style>{`
        html, body, #root { height: 100%; overflow: hidden; scrollbar-width: none; }
        html::-webkit-scrollbar, body::-webkit-scrollbar, div::-webkit-scrollbar { width: 0; height: 0; display: none; }
        body { margin: 0; background: #05060a; }
      `}</style>
    </div>
  );
}

function StoryOverlay() {
  const [scrollT, setScrollT] = useState(0);

  useEffect(() => {
    const onLidarScroll = (event) => setScrollT(event.detail || 0);
    window.addEventListener("lidar-scroll", onLidarScroll);
    return () => window.removeEventListener("lidar-scroll", onLidarScroll);
  }, []);

  const heroFade = 1 - THREE.MathUtils.smoothstep(scrollT, 0.02, 0.08);
  const stop1 = THREE.MathUtils.smoothstep(scrollT, 0.16, 0.2) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.24, 0.28));
  const stop2 = THREE.MathUtils.smoothstep(scrollT, 0.26, 0.3) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.34, 0.38));
  const stop3 = THREE.MathUtils.smoothstep(scrollT, 0.36, 0.4) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.5, 0.54));
  const stop4 = THREE.MathUtils.smoothstep(scrollT, 0.5, 0.54) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.62, 0.66));
  const stop5 = THREE.MathUtils.smoothstep(scrollT, 0.62, 0.66) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.74, 0.78));
  const stop6 = THREE.MathUtils.smoothstep(scrollT, 0.74, 0.78) * (1 - THREE.MathUtils.smoothstep(scrollT, 0.86, 0.9));
  const storylineIn = THREE.MathUtils.smoothstep(scrollT, 0.15, 0.24);
  const storylineOut = 1 - THREE.MathUtils.smoothstep(scrollT, 0.84, 0.94);
  const storylineOpacity = storylineIn * storylineOut;

  const stops = [
    {
      id: "01",
      phase: "EMISIE",
      title: "Puls laser + orientare IMU/GNSS",
      text: "Platforma trimite impulsuri laser în evantai, iar orientarea dronei este corectată continuu pentru poziționare stabilă.",
      metricA: "Frecvență",
      valueA: "240 kHz",
      metricB: "Divergență",
      valueB: "0.35 mrad",
      color: "rgba(140,190,255,0.55)",
    },
    {
      id: "02",
      phase: "MĂSURARE",
      title: "Time-of-flight și distanță",
      text: "Fiecare reflexie este convertită din timp de întoarcere în distanță, cu filtrare pentru ecouri multiple și zgomot.",
      metricA: "Ecouri",
      valueA: "până la 3",
      metricB: "Precizie",
      valueB: "±3 cm",
      color: "rgba(120,226,200,0.5)",
    },
    {
      id: "03",
      phase: "RECONSTRUCȚIE",
      title: "Nor de puncte georeferențiat",
      text: "Coordonatele XYZ sunt proiectate în sistem comun, apoi colorate pe altitudine pentru citire rapidă a reliefului.",
      metricA: "Densitate",
      valueA: "1.8 M pts/s",
      metricB: "Acoperire",
      valueB: "84 m lățime",
      color: "rgba(255,205,134,0.5)",
    },
    {
      id: "04",
      phase: "ANALIZĂ",
      title: "Model util pentru decizie",
      text: "Extragem pantă, obstacole și micro-relief. Rezultatul final este pregătit pentru proiectare, monitorizare sau intervenție.",
      metricA: "Output",
      valueA: "DEM + DSM",
      metricB: "Timp procesare",
      valueB: "aproape real-time",
      color: "rgba(198,190,255,0.5)",
    },
    {
      id: "05",
      phase: "DETECȚIE",
      title: "Extracție obstacole și margini",
      text: "Din norul de puncte sunt detectate volume emergente, obstacole și rupturi de pantă pentru siguranța traseului.",
      metricA: "Clase",
      valueA: "teren/obstacol",
      metricB: "Prag",
      valueB: "> 15 cm",
      color: "rgba(255,157,122,0.55)",
    },
    {
      id: "06",
      phase: "RUTĂ",
      title: "Coridor de zbor validat",
      text: "Sistemul propune o bandă de trecere sigură, cu risc redus și vizibilitate bună pentru următoarea misiune.",
      metricA: "Lățime coridor",
      valueA: "4.8 m",
      metricB: "Risc",
      valueB: "scăzut",
      color: "rgba(154,182,255,0.55)",
    },
  ];

  const weights = [stop1, stop2, stop3, stop4, stop5, stop6];
  let activeIndex = 0;
  for (let i = 1; i < weights.length; i++) if (weights[i] > weights[activeIndex]) activeIndex = i;
  const activeStop = stops[activeIndex];
  const railProgress = THREE.MathUtils.clamp((scrollT - 0.16) / 0.74, 0, 1);
  const stageStrength = weights[activeIndex];
  const pulse = 0.55 + 0.45 * Math.sin(scrollT * 64);
  const scanShift = ((scrollT * 3.2) % 1) * 100;

  return (
    <div style={{ position: "relative", height: "100vh", zIndex: 20, pointerEvents: "none" }}>
      <div
        style={{
          position: "fixed",
          inset: 0,
          left: 0,
          right: 0,
          width: "100vw",
          maxWidth: "100vw",
          overflow: "hidden",
          boxSizing: "border-box",
          zIndex: 22,
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          color: "rgba(235,245,255,0.95)",
          textAlign: "left",
          fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial",
          padding: "22px clamp(16px, 4vw, 48px) clamp(24px, 6vh, 54px)",
          background:
            "radial-gradient(120% 90% at 20% 18%, rgba(52,112,196,0.22) 0%, rgba(8,12,20,0.08) 45%, rgba(5,6,10,0.88) 78%), linear-gradient(180deg, rgba(5,8,14,0.45) 0%, rgba(5,6,10,0.94) 100%)",
          opacity: heroFade,
          transform: `translate3d(0, ${scrollT * -32}px, 0)`,
          transition: "opacity 80ms linear",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            rowGap: 8,
            fontSize: 12,
            letterSpacing: 1.1,
            opacity: 0.84,
            borderBottom: "1px solid rgba(255,255,255,0.12)",
            paddingBottom: 10,
            position: "relative",
            zIndex: 30,
          }}
        >
          <div style={{ minWidth: 0 }}>ARC-LIDAR // MOD POVESTE</div>
          <div style={{ minWidth: 0 }}>MISIUNEA 07 · TELEMETRIE LIVE</div>
        </div>

        <img
          src="/drona-industriala-dji-matrice-350-rtk-landtech-05-Photoroom.png"
          alt="Dronă LiDAR"
          style={{
            position: "fixed",
            right: -44,
            top: 34,
            width: "clamp(240px, 34vw, 560px)",
            objectFit: "contain",
            opacity: heroFade * 0.72,
            transform: `translate3d(${(1 - heroFade) * 96}px, ${(1 - heroFade) * -10}px, 0) rotate(-6deg)`,
            filter: "grayscale(0.12) brightness(0.74) contrast(0.92) saturate(0.86) drop-shadow(0 20px 34px rgba(0,0,0,0.42))",
            pointerEvents: "none",
            zIndex: 18,
          }}
        />

        <div
          style={{
            position: "fixed",
            right: -44,
            top: 34,
            width: "clamp(240px, 34vw, 560px)",
            height: "clamp(170px, 24vw, 360px)",
            background: "linear-gradient(180deg, rgba(5,6,10,0.58) 0%, rgba(5,6,10,0.12) 46%, rgba(5,6,10,0.52) 100%)",
            pointerEvents: "none",
            zIndex: 19,
            opacity: heroFade * 0.7,
            mixBlendMode: "multiply",
            borderRadius: 26,
          }}
        />

        <div style={{ width: "100%", maxWidth: 920, marginTop: 22, paddingRight: "clamp(170px, 24vw, 420px)" }}>
          <div
            style={{
              display: "inline-block",
              fontSize: 11,
              letterSpacing: 1.6,
              opacity: 0.88,
              border: "1px solid rgba(255,255,255,0.2)",
              borderRadius: 999,
              padding: "7px 11px",
              marginBottom: 16,
              background: "rgba(255,255,255,0.06)",
            }}
          >
            NARAȚIUNE DE SCANARE AUTONOMĂ
          </div>
          <h1
            style={{
              margin: 0,
              fontSize: "clamp(34px, 6.8vw, 96px)",
              lineHeight: 0.95,
              letterSpacing: "-0.03em",
              maxWidth: "12ch",
              textWrap: "balance",
            }}
          >
            Zburăm jos.
            <br />
            Cartografiem invizibilul.
          </h1>
          <p style={{ marginTop: 16, opacity: 0.87, fontSize: "clamp(14px, 1.7vw, 19px)", maxWidth: 720, lineHeight: 1.45 }}>
            Începem sub coronament, acolo unde semnalul este instabil. Trecem de linia terenului, stabilizăm continuitatea
            norului de puncte și încheiem cu o trecere aeriană largă care reconstruiește peisajul într-o memorie 3D navigabilă.
          </p>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 18 }}>
            <span style={{ fontSize: 11, padding: "7px 10px", borderRadius: 999, background: "rgba(80,150,255,0.22)", border: "1px solid rgba(140,190,255,0.45)" }}>DECOLARE: SUB TEREN</span>
            <span style={{ fontSize: 11, padding: "7px 10px", borderRadius: 999, background: "rgba(73,196,173,0.16)", border: "1px solid rgba(112,232,206,0.4)" }}>FAZA 2: STRĂPUNGEREA SUPRAFEȚEI</span>
            <span style={{ fontSize: 11, padding: "7px 10px", borderRadius: 999, background: "rgba(255,184,108,0.14)", border: "1px solid rgba(255,212,153,0.42)" }}>FINAL: RECONSTRUCȚIE AERIANĂ</span>
          </div>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "end", gap: 12 }}>
          <div style={{ fontSize: 12, opacity: 0.78 }}>Derulează pentru a începe misiunea ↓</div>
          <div style={{ fontSize: 11, letterSpacing: 1.1, opacity: 0.68 }}>HARTĂ DE ÎNĂLȚIME · DENSITATE · TRAIECTORIE</div>
        </div>
      </div>

      <div
        style={{
          position: "fixed",
          left: "50%",
          bottom: 24,
          transform: `translate3d(-50%, ${(1 - storylineOpacity) * 26}px, 0)`,
          width: "min(960px, calc(100vw - 32px))",
          zIndex: 24,
          opacity: storylineOpacity,
          transition: "opacity 220ms ease, transform 260ms ease",
        }}
      >
        <div
          style={{
            background: "linear-gradient(180deg, rgba(8,14,26,0.84) 0%, rgba(5,8,16,0.9) 100%)",
            border: `1px solid ${activeStop.color}`,
            borderRadius: 16,
            boxShadow: "0 14px 34px rgba(0,0,0,0.36)",
            padding: "14px 14px 12px",
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              position: "absolute",
              inset: 0,
              background: `linear-gradient(90deg, transparent ${Math.max(0, scanShift - 20)}%, rgba(255,255,255,0.08) ${scanShift}%, transparent ${Math.min(100, scanShift + 20)}%)`,
              pointerEvents: "none",
            }}
          />

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
            <div style={{ fontSize: 11, letterSpacing: 1.2, opacity: 0.72 }}>FLUX LIDAR · ETAPĂ {activeStop.id}</div>
            <div style={{ fontSize: 11, opacity: 0.78 }}>{activeStop.phase}</div>
          </div>

          <div style={{ marginTop: 7, fontSize: "clamp(18px, 2.2vw, 24px)", lineHeight: 1.2, fontWeight: 700, transform: `translateY(${(1 - stageStrength) * 6}px)`, opacity: 0.7 + stageStrength * 0.3, transition: "transform 220ms ease, opacity 220ms ease" }}>
            {activeStop.title}
          </div>
          <div style={{ marginTop: 7, fontSize: 14, lineHeight: 1.45, opacity: 0.75 + stageStrength * 0.25, transition: "opacity 220ms ease" }}>{activeStop.text}</div>

          <div style={{ marginTop: 12, display: "grid", gridTemplateColumns: "1fr 1fr auto", gap: 8, alignItems: "stretch" }}>
            <div style={{ border: "1px solid rgba(255,255,255,0.12)", borderRadius: 10, padding: "8px 10px", background: "rgba(255,255,255,0.03)" }}>
              <div style={{ fontSize: 11, opacity: 0.68 }}>{activeStop.metricA}</div>
              <div style={{ marginTop: 3, fontSize: 14, fontWeight: 600 }}>{activeStop.valueA}</div>
            </div>
            <div style={{ border: "1px solid rgba(255,255,255,0.12)", borderRadius: 10, padding: "8px 10px", background: "rgba(255,255,255,0.03)" }}>
              <div style={{ fontSize: 11, opacity: 0.68 }}>{activeStop.metricB}</div>
              <div style={{ marginTop: 3, fontSize: 14, fontWeight: 600 }}>{activeStop.valueB}</div>
            </div>
            <div style={{ width: 56, border: "1px solid rgba(255,255,255,0.12)", borderRadius: 10, background: "rgba(255,255,255,0.02)", display: "grid", placeItems: "center" }}>
              <div style={{ width: 30, height: 30, borderRadius: "50%", border: `1px solid ${activeStop.color}`, boxShadow: `0 0 ${8 + pulse * 12}px ${activeStop.color}`, transform: `scale(${0.88 + pulse * 0.16})`, transition: "transform 120ms linear" }} />
            </div>
          </div>

          <div style={{ marginTop: 12 }}>
            <div style={{ height: 4, borderRadius: 999, background: "rgba(255,255,255,0.08)", overflow: "hidden" }}>
              <div style={{ width: `${railProgress * 100}%`, height: "100%", background: `linear-gradient(90deg, ${activeStop.color}, rgba(255,255,255,0.72))` }} />
            </div>
            <div style={{ marginTop: 7, display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: 6 }}>
              {stops.map((s, i) => (
                <div
                  key={s.id}
                  style={{
                    textAlign: "center",
                    fontSize: 10,
                    letterSpacing: 1,
                    borderRadius: 999,
                    padding: "5px 0",
                    border: `1px solid ${i === activeIndex ? s.color : "rgba(255,255,255,0.14)"}`,
                    background: i === activeIndex ? "rgba(255,255,255,0.06)" : "transparent",
                    opacity: i === activeIndex ? 0.95 : 0.55,
                  }}
                >
                  {s.id}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
