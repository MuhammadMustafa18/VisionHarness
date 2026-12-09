import React, { useState, useRef, useEffect, useCallback } from "react";
import { Edit2, Check, RotateCcw, Split, Square, Play, Pause, Maximize2, Minimize2 } from "lucide-react";

export interface Point {
  x: number;
  y: number;
}

export interface Zone {
  name: string;
  polygon: Point[];
}

export interface LineCrossing {
  name: string;
  start: Point;
  end: Point;
  trigger_in?: boolean;
  trigger_out?: boolean;
}

interface GeometryEditorProps {
  videoUrl: string;
  initialZones?: Zone[];
  initialLines?: LineCrossing[];
  onSave?: (geometry: { geometry_type: "polygon" | "line"; zones: Zone[]; lines: LineCrossing[] }) => void;
  className?: string;
  fullWidth?: boolean;
}

export const GeometryEditor: React.FC<GeometryEditorProps> = ({
  videoUrl,
  initialZones = [],
  initialLines = [],
  onSave,
  className = "",
  fullWidth = false
}) => {
  const isImageFeed = /\/(feed|snapshot)(\?|$)|\.(jpg|jpeg|png|webp)(\?|$)/i.test(videoUrl);
  const [isEditing, setIsEditing] = useState(true);
  const [activeZoneIdx, setActiveZoneIdx] = useState(0);
  const [mode, setMode] = useState<"polygon" | "line">(() => (initialLines.length > 0 && initialZones.length === 0 ? "line" : "polygon"));

  // Normalized zones state (0.0 to 1.0)
  const [zones, setZones] = useState<Zone[]>(() => {
    if (initialZones.length > 0) return initialZones;
    return [
      {
        name: "active_zone",
        polygon: [
          { x: 0.1, y: 0.25 },
          { x: 0.9, y: 0.25 },
          { x: 0.9, y: 0.95 },
          { x: 0.1, y: 0.95 }
        ]
      }
    ];
  });

  // Normalized lines state
  const [lines, setLines] = useState<LineCrossing[]>(() => {
    if (initialLines.length > 0) return initialLines;
    return [
      {
        name: "crossing_line",
        start: { x: 0.15, y: 0.65 },
        end: { x: 0.85, y: 0.65 },
        trigger_in: true,
        trigger_out: true
      }
    ];
  });

  // Backup for Reset
  const initialBackupRef = useRef({ zones, lines, mode });
  const [strokePx, setStrokePx] = useState<number>(1.5);
  const [fillAlpha, setFillAlpha] = useState<number>(0);

  // Dragging interaction state
  const [dragState, setDragState] = useState<{
    type: "vertex" | "line-endpoint";
    zoneIdx?: number;
    pointIdx?: number;
    endpoint?: "start" | "end";
  } | null>(null);

  // Playback & Fullscreen state
  const [isPlaying, setIsPlaying] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const activeDragRef = useRef<typeof dragState>(null);
  activeDragRef.current = dragState;

  // Track fullscreen changes from ESC or native events
  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(!!document.fullscreenElement);
    };
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => document.removeEventListener("fullscreenchange", handleFullscreenChange);
  }, []);

  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    try {
      if (!document.fullscreenElement) {
        await containerRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch (err) {
      console.warn("Fullscreen request error:", err);
    }
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play().catch(() => {});
      setIsPlaying(true);
    } else {
      videoRef.current.pause();
      setIsPlaying(false);
    }
  };

  // Sync when initialZones or initialLines change, but only if not currently actively editing/dragging
  const isEditingRef = useRef(isEditing);
  isEditingRef.current = isEditing;

  useEffect(() => {
    if (isEditingRef.current) return; // Don't wipe out user's active edits when props re-render
    if (initialZones.length > 0) {
      setZones(initialZones);
      setMode("polygon");
    } else if (initialLines.length > 0) {
      setLines(initialLines);
      setMode("line");
    }
  }, [initialZones, initialLines]);

  const updateCoordinates = useCallback(
    (clientX: number, clientY: number) => {
      const currentDrag = activeDragRef.current;
      if (!currentDrag || !containerRef.current) return;

      const rect = containerRef.current.getBoundingClientRect();
      const rawX = (clientX - rect.left) / rect.width;
      const rawY = (clientY - rect.top) / rect.height;

      // Clamp between 0.0 and 1.0
      const clampedX = Math.max(0.01, Math.min(0.99, Number(rawX.toFixed(3))));
      const clampedY = Math.max(0.01, Math.min(0.99, Number(rawY.toFixed(3))));

      if (currentDrag.type === "vertex" && currentDrag.zoneIdx !== undefined && currentDrag.pointIdx !== undefined) {
        setZones(prev => {
          const next = [...prev];
          const targetZone = { ...next[currentDrag.zoneIdx!] };
          const targetPoly = [...targetZone.polygon];
          targetPoly[currentDrag.pointIdx!] = { x: clampedX, y: clampedY };
          targetZone.polygon = targetPoly;
          next[currentDrag.zoneIdx!] = targetZone;
          return next;
        });
      } else if (currentDrag.type === "line-endpoint" && currentDrag.endpoint) {
        setLines(prev => {
          const next = [...prev];
          const targetLine = { ...next[0] };
          targetLine[currentDrag.endpoint!] = { x: clampedX, y: clampedY };
          next[0] = targetLine;
          return next;
        });
      }
    },
    []
  );

  // Global window listeners while dragging to guarantee smooth tracking
  useEffect(() => {
    if (!dragState) return;

    const onGlobalPointerMove = (e: PointerEvent) => {
      e.preventDefault();
      updateCoordinates(e.clientX, e.clientY);
    };

    const onGlobalPointerUp = (e: PointerEvent) => {
      setDragState(null);
      activeDragRef.current = null;
      if (onSave) {
        onSave({
          geometry_type: mode,
          zones: mode === "polygon" ? zones : [],
          lines: mode === "line" ? lines : []
        });
      }
    };

    window.addEventListener("pointermove", onGlobalPointerMove, { passive: false });
    window.addEventListener("pointerup", onGlobalPointerUp);
    window.addEventListener("pointercancel", onGlobalPointerUp);

    return () => {
      window.removeEventListener("pointermove", onGlobalPointerMove);
      window.removeEventListener("pointerup", onGlobalPointerUp);
      window.removeEventListener("pointercancel", onGlobalPointerUp);
    };
  }, [dragState, mode, zones, lines, onSave, updateCoordinates]);

  const handlePointerDown = (
    e: React.PointerEvent,
    target: { type: "vertex" | "line-endpoint"; zoneIdx?: number; pointIdx?: number; endpoint?: "start" | "end" }
  ) => {
    if (!isEditing) return;
    e.stopPropagation();
    e.preventDefault();
    try {
      (e.target as Element).setPointerCapture(e.pointerId);
    } catch {}
    setDragState(target);
    activeDragRef.current = target;
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (activeDragRef.current) {
      updateCoordinates(e.clientX, e.clientY);
    }
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    if (activeDragRef.current) {
      try {
        (e.target as Element).releasePointerCapture(e.pointerId);
      } catch {}
      setDragState(null);
      activeDragRef.current = null;
      if (onSave) {
        onSave({
          geometry_type: mode,
          zones: mode === "polygon" ? zones : [],
          lines: mode === "line" ? lines : []
        });
      }
    }
  };

  // Add vertex on segment click
  const handleAddVertex = (e: React.MouseEvent, zoneIdx: number, edgeIdx: number) => {
    if (!isEditing || mode !== "polygon" || !containerRef.current) return;
    e.stopPropagation();
    e.preventDefault();

    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(0.02, Math.min(0.98, Number(((e.clientX - rect.left) / rect.width).toFixed(3))));
    const y = Math.max(0.02, Math.min(0.98, Number(((e.clientY - rect.top) / rect.height).toFixed(3))));

    setZones(prev => {
      const next = [...prev];
      const z = { ...next[zoneIdx] };
      const poly = [...z.polygon];
      poly.splice(edgeIdx + 1, 0, { x, y });
      z.polygon = poly;
      next[zoneIdx] = z;
      return next;
    });
  };

  // Double click vertex to delete
  const handleDeleteVertex = (e: React.MouseEvent, zoneIdx: number, pointIdx: number) => {
    if (!isEditing || mode !== "polygon") return;
    e.stopPropagation();
    e.preventDefault();

    setZones(prev => {
      const z = prev[zoneIdx];
      if (z.polygon.length <= 3) {
        return prev; // keep at least a triangle
      }
      const next = [...prev];
      const targetZ = { ...z };
      targetZ.polygon = targetZ.polygon.filter((_, idx) => idx !== pointIdx);
      next[zoneIdx] = targetZ;
      return next;
    });
  };

  // Preset Bounding Box Crop (Reset to nice central box)
  const handlePresetCrop = () => {
    setZones([
      {
        name: "active_zone",
        polygon: [
          { x: 0.15, y: 0.2 },
          { x: 0.85, y: 0.2 },
          { x: 0.85, y: 0.85 },
          { x: 0.15, y: 0.85 }
        ]
      }
    ]);
  };

  const handleReset = () => {
    setZones(initialBackupRef.current.zones);
    setLines(initialBackupRef.current.lines);
    setMode(initialBackupRef.current.mode);
    if (onSave) {
      onSave({
        geometry_type: initialBackupRef.current.mode,
        zones: initialBackupRef.current.zones,
        lines: initialBackupRef.current.lines
      });
    }
  };

  const handleToggleEditing = () => {
    const nextState = !isEditing;
    setIsEditing(nextState);
    if (!nextState && onSave) {
      onSave({
        geometry_type: mode,
        zones: mode === "polygon" ? zones : [],
        lines: mode === "line" ? lines : []
      });
    }
  };

  const handleAddZone = () => {
    const offset = (zones.length % 4) * 0.06;
    const nextIdx = zones.length;
    const newZone: Zone = {
      name: `zone_${nextIdx + 1}`,
      polygon: [
        { x: Number(Math.min(0.7, 0.2 + offset).toFixed(3)), y: Number(Math.min(0.7, 0.25 + offset).toFixed(3)) },
        { x: Number(Math.min(0.95, 0.65 + offset).toFixed(3)), y: Number(Math.min(0.7, 0.25 + offset).toFixed(3)) },
        { x: Number(Math.min(0.95, 0.65 + offset).toFixed(3)), y: Number(Math.min(0.95, 0.7 + offset).toFixed(3)) },
        { x: Number(Math.min(0.7, 0.2 + offset).toFixed(3)), y: Number(Math.min(0.95, 0.7 + offset).toFixed(3)) },
      ],
    };
    const nextZones = [...zones, newZone];
    setZones(nextZones);
    setActiveZoneIdx(nextIdx);
    setMode("polygon");
    setIsEditing(true);
    if (onSave) {
      onSave({ geometry_type: "polygon", zones: nextZones, lines });
    }
  };

  const handleDeleteZone = (idx: number) => {
    if (zones.length <= 1) return;
    const nextZones = zones.filter((_, i) => i !== idx);
    setZones(nextZones);
    setActiveZoneIdx(Math.max(0, Math.min(activeZoneIdx, nextZones.length - 1)));
    if (onSave) {
      onSave({ geometry_type: "polygon", zones: nextZones, lines });
    }
  };

  const safeZoneIdx = Math.min(activeZoneIdx, Math.max(0, zones.length - 1));
  const activeZone = zones[safeZoneIdx] || { name: "active_zone", polygon: [] };
  const activeLine = lines[0] || { start: { x: 0.1, y: 0.5 }, end: { x: 0.9, y: 0.5 } };

  return (
    <div className={`flex flex-col gap-2 ${className}`}>
      {/* Multi-Zone Pills Bar (shown in polygon mode) */}
      {mode === "polygon" && (
        <div className="flex flex-wrap items-center gap-1.5 px-1 text-xs">
          {zones.map((z, idx) => (
            <div key={`${z.name}-${idx}`} className="inline-flex items-center">
              <button
                type="button"
                onClick={() => setActiveZoneIdx(idx)}
                className={`h-7 px-2.5 rounded-lg font-medium border transition-colors ${
                  idx === safeZoneIdx
                    ? "bg-white/[0.08] border-white/[0.16] text-zinc-100"
                    : "bg-[#101014] border-white/[0.07] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {z.name || `zone_${idx + 1}`}
              </button>
              {zones.length > 1 && idx === safeZoneIdx && (
                <button
                  type="button"
                  onClick={() => handleDeleteZone(idx)}
                  title="Delete this zone"
                  className="ml-1 h-7 px-1.5 rounded-lg bg-[#101014] hover:bg-red-500/15 border border-white/[0.07] hover:border-red-500/35 text-zinc-500 hover:text-red-300 transition-colors"
                >
                  ×
                </button>
              )}
            </div>
          ))}
          <button
            type="button"
            onClick={handleAddZone}
            className="h-7 px-2.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-zinc-300 font-medium transition-colors"
          >
            + Add zone
          </button>
        </div>
      )}
      {/* Top Visual Editor Toolbar */}
      <div className="flex items-center justify-between gap-2 px-1 text-xs">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handleToggleEditing}
            className={`px-2.5 py-1 rounded-lg font-mono text-[11px] font-medium flex items-center gap-1.5 transition-all shadow-sm ${
              isEditing
                ? "bg-emerald-500 text-black font-semibold ring-2 ring-emerald-400/40"
                : "bg-zinc-800/80 hover:bg-zinc-700/80 text-zinc-300 border border-white/10"
            }`}
          >
            {isEditing ? <Check className="w-3.5 h-3.5 stroke-[2.5]" /> : <Edit2 className="w-3.5 h-3.5" />}
            <span>{isEditing ? "Done Editing" : "Edit Geometry"}</span>
          </button>

          {isEditing && (
            <div className="flex items-center gap-1 bg-black/60 p-0.5 rounded-lg border border-white/10 text-[11px] font-mono">
              <button
                type="button"
                onClick={() => {
                  setMode("polygon");
                  if (onSave) onSave({ geometry_type: "polygon", zones, lines: [] });
                }}
                className={`px-2 py-0.5 rounded flex items-center gap-1 transition-all ${
                  mode === "polygon" ? "bg-emerald-500/25 text-emerald-300 font-semibold" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Square className="w-3 h-3" />
                <span>Zone</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMode("line");
                  if (onSave) onSave({ geometry_type: "line", zones: [], lines });
                }}
                className={`px-2 py-0.5 rounded flex items-center gap-1 transition-all ${
                  mode === "line" ? "bg-amber-500/25 text-amber-300 font-semibold" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Split className="w-3 h-3 rotate-45" />
                <span>Line</span>
              </button>
            </div>
          )}
        </div>

        {isEditing && (
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1.5 text-[10px] font-mono text-zinc-400">
              <span>Border</span>
              <input
                type="range"
                min={1}
                max={6}
                step={0.5}
                value={strokePx}
                onChange={e => setStrokePx(parseFloat(e.target.value))}
                className="w-14 accent-[#0A84FF] cursor-pointer h-1"
              />
            </label>
            {mode === "polygon" && (
              <label className="flex items-center gap-1.5 text-[10px] font-mono text-zinc-400">
                <span>Fill</span>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.05}
                  value={fillAlpha}
                  onChange={e => setFillAlpha(parseFloat(e.target.value))}
                  className="w-14 accent-[#0A84FF] cursor-pointer h-1"
                />
              </label>
            )}
            {mode === "polygon" && (
              <button
                type="button"
                onClick={handlePresetCrop}
                title="Reset to 4-corner crop box"
                className="px-2 py-0.5 rounded bg-zinc-800/80 hover:bg-zinc-700 text-zinc-300 border border-white/10 text-[10px] font-mono flex items-center gap-1 transition-colors"
              >
                <span>Box Crop</span>
              </button>
            )}
            <button
              type="button"
              onClick={handleReset}
              title="Reset to VLM Suggestion"
              className="p-1 rounded-lg bg-zinc-800/60 hover:bg-zinc-700 text-zinc-400 hover:text-zinc-200 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZones([]);
                setLines([]);
                if (onSave) {
                  onSave({ geometry_type: mode, zones: [], lines: [] });
                }
              }}
              title="Clear all zones & lines"
              className="px-2 py-0.5 rounded bg-red-500/15 hover:bg-red-500/25 text-red-300 border border-red-500/30 text-[10px] font-mono transition-colors"
            >
              Clear
            </button>
            <span className="text-[10px] text-zinc-500 font-mono hidden sm:inline">
              {mode === "polygon" ? "Drag handles · Click edge to add point" : "Drag endpoints"}
            </span>
          </div>
        )}
      </div>

      {/* Video Container with Interactive SVG Canvas Overlay */}
      <div
        ref={containerRef}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        className={`relative rounded-xl overflow-hidden bg-black shadow-xl select-none group border touch-none transition-all ${
          isFullscreen ? "w-full h-full max-h-screen" : fullWidth ? "w-full aspect-[16/9]" : "w-80 h-48"
        } ${isEditing ? "border-emerald-500/60 ring-2 ring-emerald-500/20 cursor-crosshair" : "border-white/10"}`}
      >
        {isImageFeed ? (
          <img
            src={videoUrl}
            alt="Live Geometry Canvas"
            className="w-full h-full object-cover select-none pointer-events-none"
          />
        ) : (
          <video
            ref={videoRef}
            src={videoUrl}
            autoPlay
            loop
            muted
            playsInline
            preload="auto"
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            className="w-full h-full object-cover select-none pointer-events-none"
          />
        )}

        {/* SVG Drawing Canvas Layer */}
        <svg
          className="absolute inset-0 w-full h-full"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          style={{ pointerEvents: isEditing ? "auto" : "none" }}
        >
          {/* 1. Polygon Zone Mode */}
          {mode === "polygon" &&
            zones.map((zone, zIdx) => {
              const poly = zone.polygon || [];
              if (poly.length < 3) return null;
              const pointsStr = poly.map(pt => `${pt.x * 100},${pt.y * 100}`).join(" ");

              return (
                <g key={zIdx}>
                  {/* Bluish dotted outline with live adjustable border & area highlight */}
                  <polygon
                    points={pointsStr}
                    fill={fillAlpha > 0 ? "#60A5FA" : "none"}
                    fillOpacity={fillAlpha}
                    stroke="#60A5FA"
                    strokeWidth={strokePx}
                    strokeDasharray="4 4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                    className="pointer-events-none"
                  />

                  {/* Edge segments (clickable to add vertex when editing) */}
                  {isEditing &&
                    poly.map((pt, pIdx) => {
                      const nextPt = poly[(pIdx + 1) % poly.length];
                      return (
                        <line
                          key={`edge-${pIdx}`}
                          x1={pt.x * 100}
                          y1={pt.y * 100}
                          x2={nextPt.x * 100}
                          y2={nextPt.y * 100}
                          stroke="transparent"
                          strokeWidth="12"
                          vectorEffect="non-scaling-stroke"
                          className="cursor-copy hover:stroke-white/40 transition-colors pointer-events-auto"
                          onClick={e => handleAddVertex(e, zIdx, pIdx)}
                        />
                      );
                    })}
                </g>
              );
            })}

          {/* 2. Line Crossing Mode */}
          {mode === "line" && (
            <g>
              <line
                x1={activeLine.start.x * 100}
                y1={activeLine.start.y * 100}
                x2={activeLine.end.x * 100}
                y2={activeLine.end.y * 100}
                stroke="#60A5FA"
                strokeWidth={strokePx}
                strokeDasharray="4 4"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
                className="pointer-events-none"
              />
            </g>
          )}
        </svg>

        {/* Crisp non-stretched circular vertex handles */}
        {isEditing && mode === "polygon" &&
          zones.map((zone, zIdx) =>
            (zone.polygon || []).map((pt, pIdx) => (
              <div
                key={`v-handle-${zIdx}-${pIdx}`}
                style={{ left: `${pt.x * 100}%`, top: `${pt.y * 100}%` }}
                className="absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 flex items-center justify-center cursor-grab active:cursor-grabbing z-10"
                onPointerDown={e => handlePointerDown(e, { type: "vertex", zoneIdx: zIdx, pointIdx: pIdx })}
                onDoubleClick={e => handleDeleteVertex(e, zIdx, pIdx)}
                title="Drag to move · Double-click to remove"
              >
                <div className="w-2.5 h-2.5 rounded-full bg-white border-[1.5px] border-[#0A84FF] shadow" />
              </div>
            ))
          )}

        {isEditing && mode === "line" && (
          <>
            {(["start", "end"] as const).map(ep => {
              const pt = ep === "start" ? activeLine.start : activeLine.end;
              return (
                <div
                  key={`line-handle-${ep}`}
                  style={{ left: `${pt.x * 100}%`, top: `${pt.y * 100}%` }}
                  className="absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 flex items-center justify-center cursor-grab active:cursor-grabbing z-10"
                  onPointerDown={e => handlePointerDown(e, { type: "line-endpoint", endpoint: ep })}
                  title={`Drag ${ep} point`}
                >
                  <div className="w-2.5 h-2.5 rounded-full bg-white border-[1.5px] border-[#0A84FF] shadow" />
                </div>
              );
            })}
          </>
        )}

        {/* Live Pill Badge on Top Left */}
        <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/80 backdrop-blur-sm text-[10px] font-mono font-medium flex items-center gap-1.5 border border-white/10 pointer-events-none z-20">
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              mode === "polygon" ? "bg-emerald-400 animate-pulse" : "bg-amber-400 animate-pulse"
            }`}
          />
          <span className={mode === "polygon" ? "text-emerald-300" : "text-amber-300"}>
            {mode === "polygon" ? activeZone.name || "active_zone" : activeLine.name || "crossing_line"}
          </span>
          {isEditing && <span className="text-white/60 text-[9px]">(Editing)</span>}
        </div>

        {/* Video HUD Controls Overlay (Play/Pause, Fullscreen toggle) */}
        <div className="absolute bottom-2 right-2 flex items-center gap-1.5 z-20">
          <button
            type="button"
            onClick={togglePlay}
            title={isPlaying ? "Pause video" : "Play video"}
            className="p-1.5 rounded-lg bg-black/70 hover:bg-black/90 backdrop-blur-sm text-zinc-300 hover:text-white border border-white/10 transition-colors pointer-events-auto"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
          </button>

          <button
            type="button"
            onClick={toggleFullscreen}
            title={isFullscreen ? "Exit Fullscreen" : "Fullscreen Editor"}
            className="p-1.5 rounded-lg bg-black/70 hover:bg-black/90 backdrop-blur-sm text-zinc-300 hover:text-white border border-white/10 transition-colors pointer-events-auto"
          >
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
    </div>
  );
};

export default GeometryEditor;
