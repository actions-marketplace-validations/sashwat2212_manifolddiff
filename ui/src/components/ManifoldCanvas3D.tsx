import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Grid, Pause, Play, RotateCcw } from 'lucide-react';
import { paletteGradientCss, samplePaletteRGBNormalized } from '../lib/colorScales';
import type {
  ColorPalette,
  LayerMetricsRecord,
  ThemeMode,
  UnpackedMesh,
  ViewMode,
} from '../types/atlas';
import { FallbackHeatmap2D } from './FallbackHeatmap2D';
import { Button } from './ui/Button';
import { Panel, PanelHeader } from './ui/Panel';
import { SegmentedControl } from './ui/SegmentedControl';

interface ManifoldCanvas3DProps {
  mesh: UnpackedMesh;
  layers: readonly LayerMetricsRecord[];
  selectedLayerIdx: number;
  viewMode: ViewMode;
  palette: ColorPalette;
  theme: ThemeMode;
  onSelectLayer: (layerIdx: number) => void;
  onViewModeChange: (mode: ViewMode) => void;
}

const SURFACE_WIDTH = 9.2;
const SURFACE_DEPTH = 6.2;
const MAX_ELEVATION = 3.2;

const VIEW_MODE_OPTIONS = [
  { value: 'cka' as const, label: 'Extrinsic (CKA)' },
  { value: 'msa' as const, label: 'Intrinsic (MSA)' },
];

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
  theme,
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
  const themeRef = useRef<ThemeMode>(theme);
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
    themeRef.current = theme;
  }, [theme]);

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
        alpha: false,
        powerPreference: 'high-performance',
      });
    } catch {
      setForce2DFallback(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.replaceChildren();
    container.appendChild(renderer.domElement);

    // Neutral studio lighting (preserves scientific Viridis / Cividis color fidelity)
    const ambient = new THREE.AmbientLight(0xffffff, 0.88);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
    keyLight.position.set(7, 13, 8);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xe4e4e7, 0.42);
    fillLight.position.set(-8, 6, -7);
    scene.add(fillLight);

    // Architectural coordinate grids (swapped cleanly on theme change)
    const darkGrid = new THREE.GridHelper(12, 24, 0x32323a, 0x1d1d22);
    darkGrid.position.y = -0.02;
    scene.add(darkGrid);

    const lightGrid = new THREE.GridHelper(12, 24, 0xcbd5e1, 0xe4e4e7);
    lightGrid.position.y = -0.02;
    scene.add(lightGrid);

    // Subdivided smooth manifold geometry: X = layer depth, Z = eigen-mode, Y = curvature elevation
    const segX = Math.max(32, mesh.nLayers * 6);
    const segZ = Math.max(24, Math.max(mesh.nModes, 4) * 2);
    const geometry = new THREE.PlaneGeometry(SURFACE_WIDTH, SURFACE_DEPTH, segX, segZ);
    geometry.rotateX(-Math.PI / 2);

    const posAttr = geometry.attributes.position as THREE.BufferAttribute;
    const vertexCount = posAttr.count;
    const colors = new Float32Array(vertexCount * 3);
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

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
      const msaIntensity = Math.min(1, msaDist * (0.38 + 0.62 * eigNorm));

      ckaValues[i] = ckaIntensity;
      msaValues[i] = msaIntensity;
      ckaHeights[i] = ckaIntensity * MAX_ELEVATION;
      msaHeights[i] = msaIntensity * MAX_ELEVATION;
    }

    const surfaceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.48,
      metalness: 0.06,
      side: THREE.DoubleSide,
    });
    const surfaceMesh = new THREE.Mesh(geometry, surfaceMat);
    scene.add(surfaceMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      wireframe: true,
      transparent: true,
      opacity: 0.08,
    });
    const wireMesh = new THREE.Mesh(geometry, wireMat);
    wireMesh.position.y = 0.008;
    scene.add(wireMesh);

    // Active Layer Slice Highlight Curve (disciplined engineering blue #3b82f6)
    const sliceSegments = segZ + 1;
    const slicePositions = new Float32Array(sliceSegments * 3);
    const sliceGeo = new THREE.BufferGeometry();
    sliceGeo.setAttribute('position', new THREE.BufferAttribute(slicePositions, 3));
    const sliceMat = new THREE.LineBasicMaterial({ color: 0x3b82f6, linewidth: 2 });
    const sliceLine = new THREE.Line(sliceGeo, sliceMat);
    scene.add(sliceLine);

    // Subtle vertical layer slice plane
    const planeGeo = new THREE.PlaneGeometry(SURFACE_DEPTH, MAX_ELEVATION + 0.35);
    planeGeo.rotateY(Math.PI / 2);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0x3b82f6,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const layerPlane = new THREE.Mesh(planeGeo, planeMat);
    layerPlane.position.y = (MAX_ELEVATION + 0.35) / 2;
    scene.add(layerPlane);

    const applySceneTheme = (activeTheme: ThemeMode) => {
      const isDark = activeTheme === 'dark';
      const bgHex = isDark ? 0x0c0c0f : 0xf4f4f5;
      renderer.setClearColor(bgHex, 1);
      scene.fog = new THREE.FogExp2(bgHex, isDark ? 0.024 : 0.016);
      darkGrid.visible = isDark;
      lightGrid.visible = !isDark;
      wireMat.color.setHex(isDark ? 0xffffff : 0x09090b);
      wireMat.opacity = isDark ? 0.07 : 0.09;
      sliceMat.color.setHex(isDark ? 0x3b82f6 : 0x2563eb);
      planeMat.color.setHex(isDark ? 0x3b82f6 : 0x2563eb);
      planeMat.opacity = isDark ? 0.08 : 0.1;
    };

    let lastPalette: ColorPalette | null = null;
    let lastTheme: ThemeMode | null = null;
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
        const hMsa = Math.min(1, msaDist * (0.38 + 0.62 * eigNorm)) * MAX_ELEVATION;
        const y = hCka + (hMsa - hCka) * morph + 0.045;
        sPos.setXYZ(j, sliceX, y, z);
      }
      sPos.needsUpdate = true;
    };

    applySceneTheme(themeRef.current);
    lastTheme = themeRef.current;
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

    const onPointerCancel = (ev: PointerEvent) => {
      isDragging = false;
      if (renderer.domElement.hasPointerCapture(ev.pointerId)) {
        renderer.domElement.releasePointerCapture(ev.pointerId);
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
    renderer.domElement.addEventListener('pointercancel', onPointerCancel);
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

      if (themeRef.current !== lastTheme) {
        applySceneTheme(themeRef.current);
        lastTheme = themeRef.current;
      }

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
        orbit.theta += 0.002;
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
      renderer.domElement.removeEventListener('pointercancel', onPointerCancel);
      renderer.domElement.removeEventListener('wheel', onWheel);
      geometry.dispose();
      surfaceMat.dispose();
      wireMat.dispose();
      sliceGeo.dispose();
      sliceMat.dispose();
      planeGeo.dispose();
      planeMat.dispose();
      darkGrid.dispose();
      lightGrid.dispose();
      try {
        renderer.forceContextLoss();
      } catch {
        // Ignore if context was already lost
      }
      renderer.dispose();
      resetCameraFnRef.current = null;
    };
  }, [mesh, use2D]);

  const activeLayer = layers[selectedLayerIdx];

  return (
    <Panel as="section" aria-label="Interactive 3D Curvature Manifold Viewer" className="h-full">
      {/* Workbench Geometry Mode Switcher & Camera Toolbar */}
      <PanelHeader>
        <SegmentedControl
          options={VIEW_MODE_OPTIONS}
          value={viewMode}
          onChange={onViewModeChange}
          ariaLabel="Geometry Surface Mode"
          size="md"
        />

        <div className="flex items-center gap-1.5">
          {!use2D && (
            <>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setAutoOrbit((v) => !v)}
                disabled={reducedMotion}
                active={autoOrbit && !reducedMotion}
                title={
                  reducedMotion
                    ? 'Auto-orbit disabled by prefers-reduced-motion'
                    : 'Toggle gentle camera orbit'
                }
              >
                {autoOrbit && !reducedMotion ? (
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span className="hidden sm:inline">Orbit</span>
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => resetCameraFnRef.current?.()}
                title="Reset 3D camera angle"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Reset</span>
              </Button>
            </>
          )}
          <Button
            variant="secondary"
            size="sm"
            active={use2D}
            aria-pressed={use2D}
            disabled={!webglSupported}
            onClick={() => setForce2DFallback((v) => !v)}
          >
            <Grid className="h-3.5 w-3.5" aria-hidden="true" />
            <span>2D View</span>
          </Button>
        </div>
      </PanelHeader>

      {/* Main 3D Canvas OR Accessible 2D SVG Fallback */}
      {use2D ? (
        <div className="min-h-[440px] flex-1">
          <FallbackHeatmap2D
            mesh={mesh}
            layers={layers}
            selectedLayerIdx={selectedLayerIdx}
            viewMode={viewMode}
            palette={palette}
            theme={theme}
            webglUnavailable={!webglSupported}
            onSelectLayer={onSelectLayer}
          />
        </div>
      ) : (
        <div className="relative min-h-[440px] flex-1 bg-[var(--bg-viewport)]">
          <div
            ref={containerRef}
            className="h-[460px] w-full cursor-grab active:cursor-grabbing lg:h-[500px]"
            aria-label="Interactive Three.js 3D Riemannian pullback manifold surface"
          />

          {/* Top-left architectural active layer HUD */}
          {activeLayer && (
            <div className="pointer-events-none absolute top-3 left-3 min-w-[216px] rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]/92 px-3 py-2 backdrop-blur-xs">
              <div className="flex items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-1.5">
                <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                  {activeLayer.layer_name}
                </span>
                <span className="font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                  {activeLayer.layer_idx + 1} / {layers.length}
                </span>
              </div>
              <div className="mt-1.5 grid grid-cols-3 gap-2.5 font-mono text-[11px] tabular-nums">
                <div>
                  <div className="text-[9px] uppercase tracking-wider text-[var(--text-muted)]">
                    d_SR
                  </div>
                  <div className="font-semibold text-[var(--text-primary)]">
                    {activeLayer.msa_distance.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] uppercase tracking-wider text-[var(--text-muted)]">
                    CKA
                  </div>
                  <div className="font-semibold text-[var(--text-primary)]">
                    {activeLayer.cka_linear.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] uppercase tracking-wider text-[var(--text-muted)]">
                    Gap
                  </div>
                  <div className="font-semibold text-[var(--text-primary)]">
                    {activeLayer.divergence_gap >= 0 ? '+' : ''}
                    {activeLayer.divergence_gap.toFixed(3)}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Bottom axes guide & colorbar legend */}
          <div className="pointer-events-none absolute inset-x-3 bottom-3 flex flex-wrap items-center justify-between gap-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-3 py-1.5 backdrop-blur-xs">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-[var(--text-muted)]">
              <span>X: Layer Depth (0..{Math.max(mesh.nLayers - 1, 0)})</span>
              <span aria-hidden="true">·</span>
              <span>Y: Eigen-Mode λ₁..λ{mesh.nModes}</span>
              <span aria-hidden="true">·</span>
              <span>
                Z: {viewMode === 'msa' ? 'Distortion (MSA)' : 'Distortion (1 − CKA)'}
              </span>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
              <span>0.0</span>
              <span
                className="h-2 w-20 rounded-[2px] border border-[var(--border-subtle)]"
                style={{ background: paletteGradientCss(palette) }}
              />
              <span>1.0</span>
            </div>
          </div>
        </div>
      )}

      {/* Compact Bottom Layer Focus Scrubber */}
      <div className="flex items-center gap-3 border-t border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-3.5 py-2">
        <label
          htmlFor="layer-scrubber"
          className="shrink-0 font-mono text-[11px] font-medium text-[var(--text-secondary)]"
        >
          Layer Focus
        </label>
        <input
          id="layer-scrubber"
          type="range"
          min={0}
          max={Math.max(layers.length - 1, 0)}
          value={selectedLayerIdx}
          onChange={(e) => onSelectLayer(Number(e.target.value))}
          className="h-1 flex-1 cursor-pointer accent-[var(--accent)]"
        />
        <span className="min-w-[96px] text-right font-mono text-[11px] font-medium tabular-nums text-[var(--text-primary)]">
          {activeLayer?.layer_name ?? `layer.${selectedLayerIdx}`}
        </span>
      </div>
    </Panel>
  );
}
