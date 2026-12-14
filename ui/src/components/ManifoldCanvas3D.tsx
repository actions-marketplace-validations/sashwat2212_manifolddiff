import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Eye, Grid, Pause, Play, RotateCcw, Sparkles } from 'lucide-react';
import { paletteGradientCss, samplePaletteRGBNormalized } from '../lib/colorScales';
import type { ColorPalette, LayerMetricsRecord, UnpackedMesh, ViewMode } from '../types/atlas';
import { FallbackHeatmap2D } from './FallbackHeatmap2D';

interface ManifoldCanvas3DProps {
  mesh: UnpackedMesh;
  layers: readonly LayerMetricsRecord[];
  selectedLayerIdx: number;
  viewMode: ViewMode;
  palette: ColorPalette;
  onSelectLayer: (layerIdx: number) => void;
  onViewModeChange: (mode: ViewMode) => void;
}

const SURFACE_WIDTH = 9.2;
const SURFACE_DEPTH = 6.2;
const MAX_ELEVATION = 3.2;

function detectWebGL2(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    return gl !== null;
  } catch {
    return false;
  }
}

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Bilinear sample over an `(nRows x nCols)` array. */
function sampleBilinear(
  data: Float32Array,
  nRows: number,
  nCols: number,
  uRow: number,
  vCol: number,
): number {
  if (nRows === 0 || nCols === 0) return 0;
  const r = Math.min(Math.max(uRow * (nRows - 1), 0), nRows - 1);
  const c = Math.min(Math.max(vCol * (nCols - 1), 0), nCols - 1);
  const r0 = Math.floor(r);
  const r1 = Math.min(r0 + 1, nRows - 1);
  const c0 = Math.floor(c);
  const c1 = Math.min(c0 + 1, nCols - 1);
  const fr = r - r0;
  const fc = c - c0;

  const v00 = data[r0 * nCols + c0] ?? 0;
  const v10 = data[r1 * nCols + c0] ?? 0;
  const v01 = data[r0 * nCols + c1] ?? 0;
  const v11 = data[r1 * nCols + c1] ?? 0;

  const top = v00 + (v10 - v00) * fr;
  const bot = v01 + (v11 - v01) * fr;
  return top + (bot - top) * fc;
}

function sampleLinear(data: Float32Array, u: number): number {
  const n = data.length;
  if (n === 0) return 0;
  if (n === 1) return data[0] ?? 0;
  const idx = Math.min(Math.max(u * (n - 1), 0), n - 1);
  const i0 = Math.floor(idx);
  const i1 = Math.min(i0 + 1, n - 1);
  const frac = idx - i0;
  return (data[i0] ?? 0) + ((data[i1] ?? 0) - (data[i0] ?? 0)) * frac;
}

export function ManifoldCanvas3D({
  mesh,
  layers,
  selectedLayerIdx,
  viewMode,
  palette,
  onSelectLayer,
  onViewModeChange,
}: ManifoldCanvas3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [webglSupported] = useState<boolean>(() => detectWebGL2());
  const [force2DFallback, setForce2DFallback] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => prefersReducedMotion());
  const [autoOrbit, setAutoOrbit] = useState<boolean>(() => !prefersReducedMotion());

  // Mutable refs shared with the Three.js render loop to avoid tearing down WebGL context
  const targetMorphRef = useRef<number>(viewMode === 'msa' ? 1 : 0);
  const currentMorphRef = useRef<number>(viewMode === 'msa' ? 1 : 0);
  const paletteRef = useRef<ColorPalette>(palette);
  const selectedLayerRef = useRef<number>(selectedLayerIdx);
  const autoOrbitRef = useRef<boolean>(autoOrbit);
  const reducedMotionRef = useRef<boolean>(reducedMotion);
  const onSelectLayerRef = useRef(onSelectLayer);
  const resetCameraFnRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    targetMorphRef.current = viewMode === 'msa' ? 1 : 0;
  }, [viewMode]);

  useEffect(() => {
    paletteRef.current = palette;
  }, [palette]);

  useEffect(() => {
    selectedLayerRef.current = selectedLayerIdx;
  }, [selectedLayerIdx]);

  useEffect(() => {
    autoOrbitRef.current = autoOrbit;
  }, [autoOrbit]);

  useEffect(() => {
    onSelectLayerRef.current = onSelectLayer;
  }, [onSelectLayer]);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const handler = (ev: MediaQueryListEvent) => {
      setReducedMotion(ev.matches);
      reducedMotionRef.current = ev.matches;
      if (ev.matches) {
        setAutoOrbit(false);
        autoOrbitRef.current = false;
      }
    };
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  const use2D = !webglSupported || force2DFallback;

  useEffect(() => {
    if (use2D) return;
    const container = containerRef.current;
    if (!container) return;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 320);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x060a13, 0.032);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    const orbit = {
      theta: -0.58,
      phi: 1.02,
      radius: 12.6,
      targetY: 0.7,
    };

    const updateCameraPosition = () => {
      const sinPhi = Math.sin(orbit.phi);
      camera.position.set(
        orbit.radius * sinPhi * Math.sin(orbit.theta),
        orbit.targetY + orbit.radius * Math.cos(orbit.phi),
        orbit.radius * sinPhi * Math.cos(orbit.theta),
      );
      camera.lookAt(0, orbit.targetY, 0);
    };
    updateCameraPosition();

    resetCameraFnRef.current = () => {
      orbit.theta = -0.58;
      orbit.phi = 1.02;
      orbit.radius = 12.6;
      updateCameraPosition();
    };

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setForce2DFallback(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0x050912, 1);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // Subtle scientific lighting
    const ambient = new THREE.AmbientLight(0xdbeafe, 0.85);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0x7dd3fc, 1.15);
    keyLight.position.set(7, 12, 8);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x818cf8, 0.65);
    rimLight.position.set(-8, 6, -7);
    scene.add(rimLight);

    // Base grid plane
    const gridHelper = new THREE.GridHelper(12, 24, 0x1e3a5f, 0x111d33);
    gridHelper.position.y = -0.02;
    scene.add(gridHelper);

    // Subdivided smooth manifold geometry: X = layer depth, Z = eigen-mode, Y = curvature elevation
    const segX = Math.max(32, mesh.nLayers * 6);
    const segZ = Math.max(24, Math.max(mesh.nModes, 4) * 2);
    const geometry = new THREE.PlaneGeometry(SURFACE_WIDTH, SURFACE_DEPTH, segX, segZ);
    geometry.rotateX(-Math.PI / 2);

    const posAttr = geometry.attributes.position as THREE.BufferAttribute;
    const vertexCount = posAttr.count;
    const colors = new Float32Array(vertexCount * 3);
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    // Precompute both target surfaces: CKA (extrinsic flat) vs MSA (intrinsic geometry warp)
    const ckaHeights = new Float32Array(vertexCount);
    const msaHeights = new Float32Array(vertexCount);
    const ckaValues = new Float32Array(vertexCount);
    const msaValues = new Float32Array(vertexCount);

    for (let i = 0; i < vertexCount; i += 1) {
      const vx = posAttr.getX(i);
      const vz = posAttr.getZ(i);
      const uLayer = (vx + SURFACE_WIDTH / 2) / SURFACE_WIDTH;
      const vMode = (vz + SURFACE_DEPTH / 2) / SURFACE_DEPTH;

      const msaDist = sampleLinear(mesh.msaDistance, uLayer);
      const ckaLin = sampleLinear(mesh.ckaLinear, uLayer);
      const eigNorm =
        mesh.nModes > 0 ? sampleBilinear(mesh.eigvalsGrid, mesh.nLayers, mesh.nModes, uLayer, vMode) : 0.7;

      const ckaResidual = Math.max(0, 1 - ckaLin);
      const ckaIntensity = Math.min(1, ckaResidual * (0.85 + 0.15 * eigNorm));
      const msaIntensity = Math.min(1, msaDist * (0.36 + 0.78 * eigNorm));

      ckaValues[i] = ckaIntensity;
      msaValues[i] = msaIntensity;
      ckaHeights[i] = ckaIntensity * MAX_ELEVATION;
      msaHeights[i] = msaIntensity * MAX_ELEVATION;
    }

    const surfaceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.12,
      side: THREE.DoubleSide,
    });
    const surfaceMesh = new THREE.Mesh(geometry, surfaceMat);
    scene.add(surfaceMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.11,
    });
    const wireMesh = new THREE.Mesh(geometry, wireMat);
    wireMesh.position.y = 0.008;
    scene.add(wireMesh);

    // Active Layer Slice Highlight Curve (glowing cyan ridge)
    const sliceSegments = segZ + 1;
    const slicePositions = new Float32Array(sliceSegments * 3);
    const sliceGeo = new THREE.BufferGeometry();
    sliceGeo.setAttribute('position', new THREE.BufferAttribute(slicePositions, 3));
    const sliceMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, linewidth: 2 });
    const sliceLine = new THREE.Line(sliceGeo, sliceMat);
    scene.add(sliceLine);

    // Translucent vertical layer plane indicator
    const planeGeo = new THREE.PlaneGeometry(SURFACE_DEPTH, MAX_ELEVATION + 0.4);
    planeGeo.rotateY(Math.PI / 2);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const layerPlane = new THREE.Mesh(planeGeo, planeMat);
    layerPlane.position.y = (MAX_ELEVATION + 0.4) / 2;
    scene.add(layerPlane);

    let lastPalette: ColorPalette | null = null;
    let lastRenderedMorph = -1;
    let lastRenderedLayer = -1;

    const applySurfaceMorph = (morph: number, activePalette: ColorPalette, activeLayer: number) => {
      const colorAttr = geometry.attributes.color as THREE.BufferAttribute;
      for (let i = 0; i < vertexCount; i += 1) {
        const h = (ckaHeights[i] ?? 0) + ((msaHeights[i] ?? 0) - (ckaHeights[i] ?? 0)) * morph;
        posAttr.setY(i, h);

        const intensity =
          (ckaValues[i] ?? 0) + ((msaValues[i] ?? 0) - (ckaValues[i] ?? 0)) * morph;
        const [r, g, b] = samplePaletteRGBNormalized(intensity, activePalette);
        colorAttr.setXYZ(i, r, g, b);
      }
      posAttr.needsUpdate = true;
      colorAttr.needsUpdate = true;
      geometry.computeVertexNormals();

      // Update active layer highlight slice
      const denom = Math.max(mesh.nLayers - 1, 1);
      const uLayer = Math.min(Math.max(activeLayer / denom, 0), 1);
      const sliceX = -SURFACE_WIDTH / 2 + uLayer * SURFACE_WIDTH;
      layerPlane.position.x = sliceX;

      const sPos = sliceGeo.attributes.position as THREE.BufferAttribute;
      const msaDist = sampleLinear(mesh.msaDistance, uLayer);
      const ckaRes = Math.max(0, 1 - sampleLinear(mesh.ckaLinear, uLayer));
      for (let j = 0; j < sliceSegments; j += 1) {
        const vMode = j / Math.max(sliceSegments - 1, 1);
        const z = -SURFACE_DEPTH / 2 + vMode * SURFACE_DEPTH;
        const eigNorm =
          mesh.nModes > 0
            ? sampleBilinear(mesh.eigvalsGrid, mesh.nLayers, mesh.nModes, uLayer, vMode)
            : 0.7;
        const hCka = Math.min(1, ckaRes * (0.85 + 0.15 * eigNorm)) * MAX_ELEVATION;
        const hMsa = Math.min(1, msaDist * (0.36 + 0.78 * eigNorm)) * MAX_ELEVATION;
        const y = hCka + (hMsa - hCka) * morph + 0.045;
        sPos.setXYZ(j, sliceX, y, z);
      }
      sPos.needsUpdate = true;
    };

    applySurfaceMorph(currentMorphRef.current, paletteRef.current, selectedLayerRef.current);

    // Pointer orbit & click-to-select layer raycasting
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let isDragging = false;
    let pointerDownPos = { x: 0, y: 0 };
    let lastPointer = { x: 0, y: 0 };

    const onPointerDown = (ev: PointerEvent) => {
      isDragging = true;
      pointerDownPos = { x: ev.clientX, y: ev.clientY };
      lastPointer = { x: ev.clientX, y: ev.clientY };
      renderer.domElement.setPointerCapture(ev.pointerId);
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (!isDragging) return;
      const dx = ev.clientX - lastPointer.x;
      const dy = ev.clientY - lastPointer.y;
      lastPointer = { x: ev.clientX, y: ev.clientY };
      orbit.theta -= dx * 0.0075;
      orbit.phi = Math.min(Math.max(orbit.phi - dy * 0.0065, 0.25), 1.48);
      updateCameraPosition();
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (!isDragging) return;
      isDragging = false;
      const moved = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
      if (moved < 5) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObject(surfaceMesh, false);
        if (hits.length > 0 && hits[0]) {
          const hitX = hits[0].point.x;
          const u = Math.min(Math.max((hitX + SURFACE_WIDTH / 2) / SURFACE_WIDTH, 0), 1);
          const idx = Math.round(u * Math.max(mesh.nLayers - 1, 0));
          onSelectLayerRef.current(idx);
        }
      }
    };

    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      orbit.radius = Math.min(Math.max(orbit.radius + ev.deltaY * 0.008, 6.2), 21);
      updateCameraPosition();
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false });

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(entry.contentRect.width, 280);
        const h = Math.max(entry.contentRect.height, 280);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);

      const target = targetMorphRef.current;
      if (reducedMotionRef.current) {
        currentMorphRef.current = target;
      } else {
        const diff = target - currentMorphRef.current;
        if (Math.abs(diff) > 0.001) {
          currentMorphRef.current += diff * 0.11;
        } else {
          currentMorphRef.current = target;
        }
      }

      if (
        Math.abs(currentMorphRef.current - lastRenderedMorph) > 0.0005 ||
        paletteRef.current !== lastPalette ||
        selectedLayerRef.current !== lastRenderedLayer
      ) {
        applySurfaceMorph(
          currentMorphRef.current,
          paletteRef.current,
          selectedLayerRef.current,
        );
        lastRenderedMorph = currentMorphRef.current;
        lastPalette = paletteRef.current;
        lastRenderedLayer = selectedLayerRef.current;
      }

      if (!isDragging && autoOrbitRef.current && !reducedMotionRef.current) {
        orbit.theta += 0.0022;
        updateCameraPosition();
      }

      renderer.render(scene, camera);
    };
    rafId = window.requestAnimationFrame(animate);

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('wheel', onWheel);
      geometry.dispose();
      surfaceMat.dispose();
      wireMat.dispose();
      sliceGeo.dispose();
      sliceMat.dispose();
      planeGeo.dispose();
      planeMat.dispose();
      renderer.dispose();
      resetCameraFnRef.current = null;
    };
  }, [mesh, use2D]);

  const activeLayer = layers[selectedLayerIdx];

  return (
    <section
      aria-label="Interactive 3D Curvature Manifold Viewer"
      className="flex flex-col overflow-hidden rounded-2xl border border-slate-800/90 bg-[#090f1d] shadow-2xl shadow-black/40"
    >
      {/* Headline CKA vs MSA Morph Toggle Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-950/60 px-4 py-3">
        <div
          className="inline-flex rounded-xl border border-slate-700/80 bg-slate-900 p-1"
          role="group"
          aria-label="Geometry Surface Mode"
        >
          <button
            type="button"
            onClick={() => onViewModeChange('cka')}
            aria-pressed={viewMode === 'cka'}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition focus-visible:outline-2 focus-visible:outline-cyan-400 ${
              viewMode === 'cka'
                ? 'bg-slate-700 text-slate-50 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
            What CKA Sees (Extrinsic)
          </button>
          <button
            type="button"
            onClick={() => onViewModeChange('msa')}
            aria-pressed={viewMode === 'msa'}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition focus-visible:outline-2 focus-visible:outline-cyan-400 ${
              viewMode === 'msa'
                ? 'bg-gradient-to-r from-cyan-500/25 to-indigo-500/25 text-cyan-100 ring-1 ring-cyan-400/50'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            What MSA Sees (Intrinsic Geometry Warp)
          </button>
        </div>

        {/* Viewer Utility Buttons */}
        <div className="flex items-center gap-1.5">
          {!use2D && (
            <>
              <button
                type="button"
                onClick={() => setAutoOrbit((v) => !v)}
                disabled={reducedMotion}
                title={
                  reducedMotion
                    ? 'Auto-orbit disabled by prefers-reduced-motion'
                    : 'Toggle gentle camera orbit'
                }
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {autoOrbit && !reducedMotion ? (
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span className="hidden sm:inline">Orbit</span>
              </button>
              <button
                type="button"
                onClick={() => resetCameraFnRef.current?.()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-500"
                title="Reset 3D camera angle"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Reset</span>
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => setForce2DFallback((v) => !v)}
            aria-pressed={use2D}
            disabled={!webglSupported}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              use2D
                ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-100'
                : 'border-slate-700/80 bg-slate-900/90 text-slate-300 hover:border-slate-500'
            }`}
          >
            <Grid className="h-3.5 w-3.5" aria-hidden="true" />
            2D Fallback
          </button>
        </div>
      </div>

      {/* Main 3D Canvas OR Accessible 2D SVG Fallback */}
      {use2D ? (
        <div className="min-h-[440px] flex-1">
          <FallbackHeatmap2D
            mesh={mesh}
            layers={layers}
            selectedLayerIdx={selectedLayerIdx}
            viewMode={viewMode}
            palette={palette}
            webglUnavailable={!webglSupported}
            onSelectLayer={onSelectLayer}
          />
        </div>
      ) : (
        <div className="relative min-h-[440px] flex-1 bg-[#050912]">
          <div
            ref={containerRef}
            className="h-[460px] w-full cursor-grab active:cursor-grabbing lg:h-[520px]"
            aria-label="Interactive Three.js 3D Riemannian pullback manifold surface"
          />

          {/* Top-left floating active layer HUD */}
          {activeLayer && (
            <div className="pointer-events-none absolute top-3 left-3 max-w-xs rounded-xl border border-slate-700/70 bg-slate-950/85 px-3 py-2 backdrop-blur-sm">
              <div className="flex items-center justify-between gap-3">
                <span className="font-mono text-xs font-semibold text-cyan-300">
                  {activeLayer.layer_name}
                </span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Layer {activeLayer.layer_idx + 1}/{layers.length}
                </span>
              </div>
              <div className="mt-1.5 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div>
                  <div className="text-[10px] text-slate-400">MSA Dist</div>
                  <div className="font-semibold text-amber-300">
                    {activeLayer.msa_distance.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-400">Lin CKA</div>
                  <div className="font-semibold text-emerald-300">
                    {activeLayer.cka_linear.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-400">Gap</div>
                  <div className="font-semibold text-cyan-200">
                    {activeLayer.divergence_gap >= 0 ? '+' : ''}
                    {activeLayer.divergence_gap.toFixed(3)}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Bottom legend & axis guide */}
          <div className="pointer-events-none absolute inset-x-3 bottom-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-slate-950/80 px-3 py-2 text-[11px] text-slate-300 backdrop-blur-sm">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-slate-400">
              <span>X: Layer Depth (0..{Math.max(mesh.nLayers - 1, 0)})</span>
              <span>·</span>
              <span>Y: Eigen-Modes (λ₁..λ{mesh.nModes})</span>
              <span>·</span>
              <span>
                Z: {viewMode === 'msa' ? 'Intrinsic MSA Distortion' : 'Extrinsic 1 − CKA'}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-[10px] text-slate-400">0.0</span>
              <span
                className="h-2 w-24 rounded-full border border-slate-700"
                style={{ background: paletteGradientCss(palette) }}
              />
              <span className="font-mono text-[10px] text-slate-400">1.0</span>
            </div>
          </div>
        </div>
      )}

      {/* Layer Scrubber Strip (keyboard accessible) */}
      <div className="flex flex-wrap items-center gap-3 border-t border-slate-800/80 bg-slate-950/70 px-4 py-2.5">
        <label
          htmlFor="layer-scrubber"
          className="font-mono text-xs font-medium text-slate-300"
        >
          Layer Focus:
        </label>
        <input
          id="layer-scrubber"
          type="range"
          min={0}
          max={Math.max(layers.length - 1, 0)}
          value={selectedLayerIdx}
          onChange={(e) => onSelectLayer(Number(e.target.value))}
          className="h-1.5 flex-1 cursor-pointer accent-cyan-400"
        />
        <span className="min-w-[110px] text-right font-mono text-xs text-cyan-200">
          {activeLayer?.layer_name ?? `layer.${selectedLayerIdx}`}
        </span>
      </div>
    </section>
  );
}
