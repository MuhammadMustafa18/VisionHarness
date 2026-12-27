import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  BackgroundVariant,
  Panel,
  useReactFlow,
  useViewport,
  Handle,
  Position,
  BaseEdge,
  getBezierPath,
  EdgeLabelRenderer,
  type Node,
  type Edge,
  type NodeProps,
  type EdgeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  Zap,
  ScanSearch,
  ScanText,
  Eye,
  GitBranch,
  Bell,
  FileText,
  LayoutGrid,
  Bookmark,
  Clock,
  Fingerprint,
  Cpu,
  Database,
  RefreshCw,
  Trash2,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Play,
  X,
  Plus,
  Minus,
  Maximize,
} from "lucide-react";
import { apiFetch } from "@/lib/api";

const MIN_ZOOM = 0.15;
const MAX_ZOOM = 3;
const FIT_OPTIONS = { padding: 0.28 };

function WorkflowZoomControls() {
  const { zoomIn, zoomOut, fitView } = useReactFlow();
  const { zoom } = useViewport();
  const buttonClass = "flex h-8 w-8 items-center justify-center rounded-md text-zinc-200 hover:bg-white/10 disabled:opacity-40";

  return (
    <Panel position="bottom-left" className="flex items-center gap-0.5 rounded-lg border border-white/15 bg-[#16171b] p-0.5 shadow-lg">
      <button type="button" aria-label="Zoom out" title="Zoom out" className={buttonClass} disabled={zoom <= MIN_ZOOM}
        onClick={() => void zoomOut({ duration: 150 })}>
        <Minus className="h-4 w-4" />
      </button>
      <span className="min-w-11 text-center text-[11px] tabular-nums text-zinc-300">{Math.round(zoom * 100)}%</span>
      <button type="button" aria-label="Zoom in" title="Zoom in" className={buttonClass} disabled={zoom >= MAX_ZOOM}
        onClick={() => void zoomIn({ duration: 150 })}>
        <Plus className="h-4 w-4" />
      </button>
      <button type="button" aria-label="Fit workflow to view" title="Fit workflow to view" className={buttonClass}
        onClick={() => void fitView({ ...FIT_OPTIONS, duration: 150 })}>
        <Maximize className="h-3.5 w-3.5" />
      </button>
    </Panel>
  );
}

interface PipelineStep {
  type: string;
  [key: string]: any;
}

interface WorkflowItem {
  id: string;
  kind: "armed" | "draft";
  label: string;
  classes: string[];
  per_track?: boolean;
  unique_tracks_only?: boolean;
  zone_name?: string | null;
  zone_only?: boolean;
  line_trigger?: string | null;
  min_duration_sec?: number;
  min_consecutive_frames?: number;
  cooldown_sec?: number;
  min_confidence?: number;
  verify_prompt?: string | null;
  read_text?: boolean;
  pipeline?: PipelineStep[];
  raw: any;
}

interface WorkflowCanvasProps {
  sessionId: string;
  onClose?: () => void;
  onRulesChanged?: () => void;
}

type NodeStatus = "passed" | "filtered" | "error" | "idle";

function statusRingClass(status?: NodeStatus) {
  if (status === "passed") return "ring-1 ring-emerald-500/70 border-emerald-500/60";
  if (status === "filtered") return "ring-1 ring-amber-400/60 border-amber-400/50";
  if (status === "error") return "ring-1 ring-red-500/70 border-red-500/60";
  return "border-white/20";
}

function stepIcon(type: string) {
  switch (type) {
    case "crop_detect":
      return <ScanSearch className="w-5 h-5 text-sky-400" strokeWidth={1.7} />;
    case "ocr_read":
      return <ScanText className="w-5 h-5 text-cyan-300" strokeWidth={1.7} />;
    case "vlm_verify":
      return <Eye className="w-5 h-5 text-violet-400" strokeWidth={1.7} />;
    case "reference_match":
      return <Fingerprint className="w-5 h-5 text-pink-400" strokeWidth={1.7} />;
    case "if":
      return <GitBranch className="w-5 h-5 text-emerald-400" strokeWidth={1.8} />;
    case "if_recent":
      return <Clock className="w-5 h-5 text-emerald-400" strokeWidth={1.8} />;
    case "remember":
      return <Bookmark className="w-5 h-5 text-amber-300" strokeWidth={1.7} />;
    case "log_event":
      return <FileText className="w-5 h-5 text-zinc-200" strokeWidth={1.7} />;
    case "emit_alert":
      return <Bell className="w-5 h-5 text-rose-400" strokeWidth={1.7} />;
    case "update_card":
      return <LayoutGrid className="w-5 h-5 text-indigo-300" strokeWidth={1.7} />;
    default:
      return <Cpu className="w-5 h-5 text-zinc-300" strokeWidth={1.7} />;
  }
}

function subNodeIcon(kind: string) {
  switch (kind) {
    case "model":
      return <Cpu className="w-4 h-4 text-zinc-200" strokeWidth={1.7} />;
    case "ocr":
      return <ScanText className="w-4 h-4 text-cyan-300" strokeWidth={1.7} />;
    case "memory":
      return <Database className="w-4 h-4 text-amber-300" strokeWidth={1.7} />;
    case "vlm":
      return <Eye className="w-4 h-4 text-violet-300" strokeWidth={1.7} />;
    default:
      return <Cpu className="w-4 h-4 text-zinc-300" strokeWidth={1.7} />;
  }
}

function TriggerNode({ data }: NodeProps) {
  const d = data as any;
  return (
    <div className="relative flex flex-col items-center select-none group">
      <div className="relative flex items-center">
        <Zap
          className="w-4 h-4 text-orange-500 fill-orange-500 mr-2 shrink-0"
          strokeWidth={1.6}
        />
        <div
          className={`w-[74px] h-[68px] rounded-l-[30px] rounded-r-[10px] bg-[#1e1f24] border ${statusRingClass(
            d.status
          )} flex items-center justify-center shadow-lg transition-colors group-hover:border-white/40`}
        >
          <Zap className="w-6 h-6 text-teal-400" strokeWidth={1.8} />
        </div>
        {d.hasSubNode && (
          <Handle
            type="source"
            position={Position.Bottom}
            id="sub"
            style={{
              width: 9,
              height: 9,
              borderRadius: 2,
              transform: "translate(-50%, 50%) rotate(45deg)",
              background: "#9ca3af",
              border: "1.5px solid #121316",
              bottom: -1,
              left: "calc(50% + 12px)",
            }}
          />
        )}
        <Handle
          type="source"
          position={Position.Right}
          id="out"
          style={{
            width: 10,
            height: 10,
            background: "#9ca3af",
            border: "2px solid #121316",
            right: -5,
          }}
        />
      </div>
      <div className="mt-2 text-center max-w-[150px]">
        <div className="text-[11.5px] font-medium text-zinc-100 leading-tight truncate">
          {d.title}
        </div>
        <div className="text-[10px] text-zinc-500 leading-tight mt-0.5 truncate">
          {d.subtitle}
        </div>
      </div>
    </div>
  );
}

function ActionNode({ data }: NodeProps) {
  const d = data as any;
  const subHandles: { id: string; label: string }[] = d.subHandles || [];
  return (
    <div className="relative flex flex-col items-center select-none group">
      <div
        className={`relative min-w-[74px] h-[68px] px-4 rounded-[10px] bg-[#1e1f24] border ${statusRingClass(
          d.status
        )} flex items-center justify-center shadow-lg transition-colors group-hover:border-white/40`}
      >
        <Handle
          type="target"
          position={Position.Left}
          id="in"
          style={{
            width: 10,
            height: 10,
            background: "#9ca3af",
            border: "2px solid #121316",
            left: -5,
          }}
        />
        {stepIcon(d.stepType)}
        {d.status && d.status !== "idle" && (
          <span className="absolute -top-2 -right-2 rounded-full bg-[#121316]">
            {d.status === "passed" && (
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            )}
            {d.status === "filtered" && (
              <AlertTriangle className="w-4 h-4 text-amber-400" />
            )}
            {d.status === "error" && (
              <XCircle className="w-4 h-4 text-red-400" />
            )}
          </span>
        )}
        <Handle
          type="source"
          position={Position.Right}
          id="out"
          style={{
            width: 10,
            height: 10,
            background: "#9ca3af",
            border: "2px solid #121316",
            right: -5,
          }}
        />
        {subHandles.map((sh, i) => {
          const leftPct = ((i + 1) / (subHandles.length + 1)) * 100;
          return (
            <React.Fragment key={sh.id}>
              <Handle
                type="source"
                position={Position.Bottom}
                id={sh.id}
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: 2,
                  transform: "translate(-50%, 50%) rotate(45deg)",
                  background: "#9ca3af",
                  border: "1.5px solid #121316",
                  bottom: 0,
                  left: `${leftPct}%`,
                }}
              />
              <span
                style={{ left: `${leftPct}%` }}
                className="absolute -bottom-5 -translate-x-1/2 text-[9px] text-zinc-500 whitespace-nowrap"
              >
                {sh.label}
              </span>
            </React.Fragment>
          );
        })}
      </div>
      <div className={`text-center max-w-[140px] ${subHandles.length ? "mt-6" : "mt-2"}`}>
        <div className="text-[11.5px] font-medium text-zinc-100 leading-tight truncate">
          {d.title}
        </div>
        {d.subtitle && (
          <div className="text-[10px] text-zinc-500 leading-tight mt-0.5 truncate">
            {d.subtitle}
          </div>
        )}
      </div>
    </div>
  );
}

function BranchNode({ data }: NodeProps) {
  const d = data as any;
  return (
    <div className="relative flex flex-col items-center select-none group">
      <div
        className={`relative w-[78px] h-[72px] rounded-[10px] bg-[#1e1f24] border ${statusRingClass(
          d.status
        )} flex items-center justify-center shadow-lg transition-colors group-hover:border-white/40`}
      >
        <Handle
          type="target"
          position={Position.Left}
          id="in"
          style={{
            width: 10,
            height: 10,
            background: "#9ca3af",
            border: "2px solid #121316",
            left: -5,
          }}
        />
        {stepIcon(d.stepType)}
        <Handle
          type="source"
          position={Position.Right}
          id="true"
          style={{
            width: 9,
            height: 9,
            background: "#34d399",
            border: "2px solid #121316",
            top: "30%",
            right: -5,
          }}
        />
        <span className="absolute -right-8 top-[19%] text-[9.5px] text-zinc-400 font-mono">
          true
        </span>
        <Handle
          type="source"
          position={Position.Right}
          id="false"
          style={{
            width: 9,
            height: 9,
            background: "#9ca3af",
            border: "2px solid #121316",
            top: "70%",
            right: -5,
          }}
        />
        <span className="absolute -right-9 top-[59%] text-[9.5px] text-zinc-500 font-mono">
          false
        </span>
      </div>
      <div className="mt-2 text-center max-w-[140px]">
        <div className="text-[11.5px] font-medium text-zinc-100 leading-tight truncate">
          {d.title}
        </div>
        {d.subtitle && (
          <div className="text-[10px] text-zinc-500 leading-tight mt-0.5 truncate">
            {d.subtitle}
          </div>
        )}
      </div>
    </div>
  );
}

function SubNode({ data }: NodeProps) {
  const d = data as any;
  return (
    <div className="relative flex flex-col items-center select-none group">
      <div className="relative w-[54px] h-[54px] rounded-full bg-[#1e1f24] border border-white/25 flex items-center justify-center shadow-lg transition-colors group-hover:border-white/50">
        <Handle
          type="target"
          position={Position.Top}
          id="in"
          style={{
            width: 8,
            height: 8,
            borderRadius: 2,
            transform: "translate(-50%, -50%) rotate(45deg)",
            background: "#9ca3af",
            border: "1.5px solid #121316",
            top: 0,
          }}
        />
        {subNodeIcon(d.subKind)}
      </div>
      <div className="mt-1.5 text-center max-w-[130px]">
        <div className="text-[10.5px] font-medium text-zinc-200 leading-tight truncate">
          {d.title}
        </div>
        {d.subtitle && (
          <div className="text-[9.5px] text-zinc-500 leading-tight mt-0.5 truncate">
            {d.subtitle}
          </div>
        )}
      </div>
    </div>
  );
}

function LabeledEdge(props: EdgeProps) {
  const { id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, style } = props;
  const [edgePath, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
  });
  const dashed = Boolean((data as any)?.dashed);
  const label = (data as any)?.label;
  return (
    <>
      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: dashed ? "#6b7280" : "#9ca3af",
          strokeWidth: dashed ? 1.5 : 1.75,
          strokeDasharray: dashed ? "4 4" : undefined,
          ...style,
        }}
      />
      {label && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${labelX}px,${labelY}px)`,
              pointerEvents: "none",
            }}
            className="text-[9px] font-mono text-zinc-500 bg-[#0d0e11] px-1 rounded"
          >
            {label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

const nodeTypes = {
  triggerNode: TriggerNode,
  actionNode: ActionNode,
  branchNode: BranchNode,
  subNode: SubNode,
};

const edgeTypes = {
  labeled: LabeledEdge,
};

function stepTitle(step: PipelineStep): string {
  switch (step.type) {
    case "crop_detect":
      return `Detect ${step.target_class || "object"}`;
    case "ocr_read":
      return "Read OCR";
    case "vlm_verify":
      return "VLM Verify";
    case "reference_match":
      return "Match Reference";
    case "if":
      return `${step.field} ${step.op}`;
    case "if_recent":
      return `Seen in ${step.seconds}s?`;
    case "remember":
      return `Remember`;
    case "log_event":
      return step.label || "Log Event";
    case "emit_alert":
      return "Emit Alert";
    case "update_card":
      return step.title || "Update Card";
    default:
      return step.type;
  }
}

function stepSubtitle(step: PipelineStep): string {
  switch (step.type) {
    case "crop_detect":
      return step.require_match === false ? "optional match" : `conf ≥ ${step.conf ?? 0.25}`;
    case "ocr_read":
      return `min_conf ${step.min_conf ?? 0.45}`;
    case "vlm_verify":
      return step.use_crop ? "crop check" : "scene check";
    case "if":
      return String(step.value ?? "");
    case "remember":
      return step.key || "state";
    case "log_event":
      return "SQLite + CSV";
    case "emit_alert":
      return "notify + snapshot";
    case "reference_match":
      return step.reference_id || "";
    default:
      return "";
  }
}

function buildGraph(
  item: WorkflowItem,
  detector: { model?: string; classes?: string[] } | null,
  latestRun: any | null
): { nodes: Node[]; edges: Edge[] } {
  const nodes: Node[] = [];
  const edges: Edge[] = [];
  let counter = 0;
  const nextId = (prefix: string) => `${prefix}_${++counter}`;

  const traceEntries: any[] = Array.isArray(latestRun?.trace) ? latestRun.trace : [];

  const triggerId = "trigger";
  const triggerSubParts: string[] = [];
  if (item.line_trigger) triggerSubParts.push(`line: ${item.line_trigger}`);
  else if (item.zone_name) triggerSubParts.push(`zone: ${item.zone_name}`);
  else if (item.zone_only) triggerSubParts.push("zone");
  else triggerSubParts.push("scene");
  if (item.per_track) triggerSubParts.push("per_track");
  if (item.unique_tracks_only) triggerSubParts.push("unique");

  nodes.push({
    id: triggerId,
    type: "triggerNode",
    position: { x: 60, y: 180 },
    data: {
      title: `On '${item.classes.join(", ") || "object"}'`,
      subtitle: triggerSubParts.join(" · "),
      hasSubNode: Boolean(detector?.model),
      status: latestRun ? "passed" : "idle",
      step: { type: "trigger", ...item.raw },
    },
  });

  if (detector?.model) {
    const detSubId = "sub_detector";
    nodes.push({
      id: detSubId,
      type: "subNode",
      position: { x: 86, y: 340 },
      data: {
        subKind: "model",
        title: detector.model.split("/").pop() || detector.model,
        subtitle: "Detector",
        step: { type: "detector", model: detector.model, classes: detector.classes },
      },
    });
    edges.push({
      id: `e_${triggerId}_${detSubId}`,
      source: triggerId,
      sourceHandle: "sub",
      target: detSubId,
      targetHandle: "in",
      type: "labeled",
      data: { dashed: true, label: "Model" },
    });
  }

  // Fallback legacy rules (no explicit pipeline)
  const rawSteps: PipelineStep[] =
    Array.isArray(item.pipeline) && item.pipeline.length > 0
      ? item.pipeline
      : [
          ...(item.verify_prompt
            ? [{ type: "vlm_verify", prompt: item.verify_prompt, use_crop: true }]
            : []),
          ...(item.read_text ? [{ type: "ocr_read", min_conf: 0.45 }] : []),
          { type: "emit_alert" },
        ];

  const X_GAP = 210;
  const Y_GAP = 165;

  let traceCursor = 0;

  function consumeTrace(expectedType: string, onActivePath: boolean): { status: NodeStatus; branch?: string } {
    if (!onActivePath || traceCursor >= traceEntries.length) {
      return { status: "idle" };
    }
    const entry = traceEntries[traceCursor];
    if (entry && entry.type === expectedType) {
      traceCursor += 1;
      if (entry.error) return { status: "error", branch: entry.branch };
      if (entry.passed === false) return { status: "filtered", branch: entry.branch };
      return { status: "passed", branch: entry.branch };
    }
    return { status: "idle" };
  }

  function layoutSteps(
    steps: PipelineStep[],
    startX: number,
    centerY: number,
    parents: { id: string; handle: string }[],
    onActivePath: boolean
  ): { tails: { id: string; handle: string }[]; maxX: number; stillActive: boolean } {
    let currentParents = parents;
    let x = startX;
    let maxX = startX;
    let active = onActivePath;

    for (const step of steps) {
      const id = nextId(step.type);
      const traced = consumeTrace(step.type, active);
      const status = traced.status;
      if (status === "filtered" || status === "error") {
        active = false;
      }

      if (step.type === "if" || step.type === "if_recent") {
        nodes.push({
          id,
          type: "branchNode",
          position: { x, y: centerY },
          data: {
            stepType: step.type,
            title: stepTitle(step),
            subtitle: stepSubtitle(step),
            status,
            step,
          },
        });
        for (const p of currentParents) {
          edges.push({
            id: `e_${p.id}_${id}_${p.handle}`,
            source: p.id,
            sourceHandle: p.handle,
            target: id,
            targetHandle: "in",
            type: "labeled",
          });
        }

        const thenSteps = Array.isArray(step.then) ? step.then : [];
        const elseSteps = Array.isArray(step.else) ? step.else : [];
        const hasElse = elseSteps.length > 0;
        const thenY = hasElse ? centerY - Y_GAP * 0.55 : centerY;
        const elseY = centerY + Y_GAP * 0.55;

        const nextTails: { id: string; handle: string }[] = [];
        let branchMaxX = x + X_GAP;
        let nextActive = false;

        if (thenSteps.length > 0) {
          const res = layoutSteps(
            thenSteps,
            x + X_GAP,
            thenY,
            [{ id, handle: "true" }],
            active && traced.branch === "then"
          );
          nextTails.push(...res.tails);
          branchMaxX = Math.max(branchMaxX, res.maxX);
          nextActive = nextActive || res.stillActive;
        } else {
          nextTails.push({ id, handle: "true" });
          if (active && traced.branch === "then") nextActive = true;
        }

        if (hasElse) {
          const res = layoutSteps(
            elseSteps,
            x + X_GAP,
            elseY,
            [{ id, handle: "false" }],
            active && traced.branch === "else"
          );
          nextTails.push(...res.tails);
          branchMaxX = Math.max(branchMaxX, res.maxX);
          nextActive = nextActive || res.stillActive;
        } else {
          nextTails.push({ id, handle: "false" });
          if (active && traced.branch === "else") nextActive = true;
        }

        currentParents = nextTails;
        x = branchMaxX;
        maxX = Math.max(maxX, x);
        active = nextActive;
        continue;
      }

      const subHandles: { id: string; label: string }[] = [];
      let subMeta: { kind: string; title: string; subtitle: string; label: string } | null = null;
      if (step.type === "crop_detect" && step.model) {
        subHandles.push({ id: "sub_0", label: "Model" });
        subMeta = {
          kind: "model",
          title: String(step.model).split("/").pop() || step.model,
          subtitle: step.target_class || "Crop Model",
          label: "Model",
        };
      } else if (step.type === "ocr_read") {
        subHandles.push({ id: "sub_0", label: "Engine" });
        subMeta = {
          kind: "ocr",
          title: "RapidOCR",
          subtitle: "ONNX Reader",
          label: "OCR",
        };
      } else if (step.type === "vlm_verify") {
        subHandles.push({ id: "sub_0", label: "VLM" });
        subMeta = {
          kind: "vlm",
          title: "VLM Verifier",
          subtitle: step.use_crop ? "on crop" : "on frame",
          label: "VLM",
        };
      } else if (step.type === "remember") {
        subHandles.push({ id: "sub_0", label: "Memory" });
        subMeta = {
          kind: "memory",
          title: "Track Memory",
          subtitle: `key: ${step.key || "state"}`,
          label: "State",
        };
      }

      nodes.push({
        id,
        type: "actionNode",
        position: { x, y: centerY },
        data: {
          stepType: step.type,
          title: stepTitle(step),
          subtitle: stepSubtitle(step),
          subHandles,
          status,
          step,
        },
      });

      for (const p of currentParents) {
        edges.push({
          id: `e_${p.id}_${id}_${p.handle}`,
          source: p.id,
          sourceHandle: p.handle,
          target: id,
          targetHandle: "in",
          type: "labeled",
        });
      }

      if (subMeta) {
        const subId = nextId("sub");
        nodes.push({
          id: subId,
          type: "subNode",
          position: { x: x + 10, y: centerY + 160 },
          data: {
            subKind: subMeta.kind,
            title: subMeta.title,
            subtitle: subMeta.subtitle,
            step: { type: subMeta.kind, parent: step },
          },
        });
        edges.push({
          id: `e_${id}_${subId}`,
          source: id,
          sourceHandle: "sub_0",
          target: subId,
          targetHandle: "in",
          type: "labeled",
          data: { dashed: true },
        });
      }

      currentParents = [{ id, handle: "out" }];
      x += X_GAP;
      maxX = Math.max(maxX, x);
    }

    return { tails: currentParents, maxX, stillActive: active };
  }

  layoutSteps(rawSteps, 280, 180, [{ id: triggerId, handle: "out" }], Boolean(latestRun));
  return { nodes, edges };
}

export default function WorkflowCanvas({
  sessionId,
  onClose,
  onRulesChanged,
}: WorkflowCanvasProps) {
  const [detector, setDetector] = useState<{ model?: string; classes?: string[] } | null>(null);
  const [rules, setRules] = useState<any[]>([]);
  const [drafts, setDrafts] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [streamOnline, setStreamOnline] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [selectedStep, setSelectedStep] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const lastPayloadRef = React.useRef<string>("");

  const fetchWorkflows = useCallback(async () => {
    try {
      const res = await apiFetch(`/api/live/${encodeURIComponent(sessionId)}/workflows`, {
        cache: "no-store",
      });
      if (!res.ok) return;
      const data = await res.json();
      const serialized = JSON.stringify(data);
      if (serialized === lastPayloadRef.current) return;
      lastPayloadRef.current = serialized;
      setDetector(data.detector || null);
      setRules(Array.isArray(data.rules) ? data.rules : []);
      setDrafts(Array.isArray(data.drafts) ? data.drafts : []);
      setRuns(Array.isArray(data.runs) ? data.runs : []);
      setStreamOnline(Boolean(data.stream_online));
    } catch {
      // silent retry on next poll
    } finally {
      setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    lastPayloadRef.current = "";
    setLoading(true);
    fetchWorkflows();
    const timer = setInterval(fetchWorkflows, 2500);
    return () => clearInterval(timer);
  }, [fetchWorkflows]);

  const unArmedDrafts = useMemo(() => {
    const armedRuleIds = new Set(rules.map((r) => String(r.rule_id || "")));
    return drafts.filter((d) => {
      const promotedId = "rule_" + String(d.draft_id || "").replace(/^draft_/, "");
      return !armedRuleIds.has(promotedId);
    });
  }, [drafts, rules]);

  const items: WorkflowItem[] = useMemo(() => {
    const out: WorkflowItem[] = [];
    for (const d of unArmedDrafts) {
      out.push({
        id: d.draft_id,
        kind: "draft",
        label: d.label || `Draft (${(d.classes || []).join(", ") || "workflow"})`,
        classes: Array.isArray(d.classes) ? d.classes : [],
        per_track: Boolean(d.per_track),
        unique_tracks_only: Boolean(d.unique_tracks_only),
        zone_name: d.zone_name,
        zone_only: Boolean(d.zone_only),
        line_trigger: d.line_trigger,
        min_duration_sec: d.min_duration_sec,
        min_consecutive_frames: d.min_consecutive_frames,
        cooldown_sec: d.cooldown_sec,
        min_confidence: d.min_confidence,
        verify_prompt: d.verify_prompt,
        read_text: Boolean(d.read_text),
        pipeline: Array.isArray(d.pipeline) ? d.pipeline : [],
        raw: d,
      });
    }
    for (const r of rules) {
      out.push({
        id: r.rule_id,
        kind: "armed",
        label: r.label || `Rule (${(r.classes || []).join(", ")})`,
        classes: Array.isArray(r.classes) ? r.classes : [],
        per_track: Boolean(r.per_track),
        unique_tracks_only: Boolean(r.unique_tracks_only),
        zone_name: r.zone_name,
        zone_only: Boolean(r.zone_only),
        line_trigger: r.line_trigger,
        min_duration_sec: r.min_duration_sec,
        min_consecutive_frames: r.min_consecutive_frames,
        cooldown_sec: r.cooldown_sec,
        min_confidence: r.min_confidence,
        verify_prompt: r.verify_prompt,
        read_text: Boolean(r.read_text),
        pipeline: Array.isArray(r.pipeline) ? r.pipeline : [],
        raw: r,
      });
    }
    return out;
  }, [unArmedDrafts, rules]);

  const activeItem = useMemo(() => {
    if (!items.length) return null;
    if (selectedKey) {
      const found = items.find((i) => `${i.kind}:${i.id}` === selectedKey);
      if (found) return found;
    }
    return items[0];
  }, [items, selectedKey]);

  const latestRun = useMemo(() => {
    if (!activeItem || activeItem.kind !== "armed") return null;
    return runs.find((r) => r.rule_id === activeItem.id) || null;
  }, [activeItem, runs]);

  const { nodes, edges } = useMemo(() => {
    if (!activeItem) return { nodes: [], edges: [] };
    return buildGraph(activeItem, detector, latestRun);
  }, [activeItem, detector, latestRun]);

  const handleArmDraft = async () => {
    if (!activeItem || activeItem.kind !== "draft") return;
    setBusy(true);
    setActionMsg(null);
    try {
      const res = await apiFetch(`/api/live/${encodeURIComponent(sessionId)}/workflows/arm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft_id: activeItem.id }),
      });
      const data = await res.json();
      if (!res.ok) {
        setActionMsg(data.detail || data.error || "Failed to arm draft");
      } else {
        setActionMsg("Armed live");
        if (data.rule?.rule_id) setSelectedKey(`armed:${data.rule.rule_id}`);
        lastPayloadRef.current = "";
        await fetchWorkflows();
        onRulesChanged?.();
      }
    } catch (e: any) {
      setActionMsg(e?.message || "Failed to arm draft");
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteActive = async () => {
    if (!activeItem) return;
    setBusy(true);
    setActionMsg(null);
    try {
      const url =
        activeItem.kind === "draft"
          ? `/api/live/${encodeURIComponent(sessionId)}/workflows/drafts/${encodeURIComponent(activeItem.id)}`
          : `/api/live/${encodeURIComponent(sessionId)}/workflows/rules/${encodeURIComponent(activeItem.id)}`;
      const res = await apiFetch(url, { method: "DELETE" });
      if (res.ok) {
        setSelectedKey(null);
        setSelectedStep(null);
        lastPayloadRef.current = "";
        await fetchWorkflows();
        onRulesChanged?.();
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col h-full w-full bg-[#0d0e11] text-zinc-100 overflow-hidden border-l border-white/[0.07]">
      {/* Top Bar */}
      <div className="h-11 px-3 border-b border-white/[0.07] bg-[#111216] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <GitBranch className="w-3.5 h-3.5 text-emerald-400 shrink-0" strokeWidth={1.8} />
          <span className="text-[12.5px] font-medium text-zinc-100 truncate">
            Workflow Canvas
          </span>
          {activeItem && (
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider shrink-0 ${
                activeItem.kind === "armed"
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                  : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
              }`}
            >
              {activeItem.kind}
            </span>
          )}
          {streamOnline && (
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" title="Stream online" />
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {items.length > 0 && (
            <select
              value={activeItem ? `${activeItem.kind}:${activeItem.id}` : ""}
              onChange={(e) => {
                setSelectedKey(e.target.value);
                setSelectedStep(null);
                setActionMsg(null);
              }}
              className="h-7 max-w-[200px] px-2 rounded-md bg-white/[0.05] border border-white/[0.09] text-[11.5px] text-zinc-200 outline-none"
            >
              {unArmedDrafts.length > 0 && (
                <optgroup label="Drafts">
                  {unArmedDrafts.map((d) => (
                    <option key={d.draft_id} value={`draft:${d.draft_id}`} className="bg-[#111216]">
                      [Draft] {d.label || (d.classes || []).join(", ") || d.draft_id.slice(0, 10)}
                    </option>
                  ))}
                </optgroup>
              )}
              {rules.length > 0 && (
                <optgroup label="Armed Rules">
                  {rules.map((r) => (
                    <option key={r.rule_id} value={`armed:${r.rule_id}`} className="bg-[#111216]">
                      [Live] {r.label || (r.classes || []).join(", ") || r.rule_id}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          )}

          {activeItem?.kind === "draft" && (
            <button
              type="button"
              disabled={busy}
              onClick={handleArmDraft}
              className="h-7 px-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-[11.5px] font-medium flex items-center gap-1 transition-colors"
            >
              <Play className="w-3 h-3 fill-white" />
              Arm
            </button>
          )}

          {activeItem && (
            <button
              type="button"
              disabled={busy}
              onClick={handleDeleteActive}
              title={`Delete ${activeItem.kind}`}
              className="h-7 w-7 rounded-md bg-white/[0.04] hover:bg-red-500/20 border border-white/[0.08] text-zinc-400 hover:text-red-300 flex items-center justify-center transition-colors"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              lastPayloadRef.current = "";
              fetchWorkflows();
            }}
            title="Refresh graph"
            className="h-7 w-7 rounded-md bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.08] text-zinc-400 hover:text-zinc-100 flex items-center justify-center transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              title="Close workflow canvas"
              className="h-7 w-7 rounded-md bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.08] text-zinc-400 hover:text-zinc-100 flex items-center justify-center transition-colors"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {actionMsg && (
        <div className="px-3 py-1.5 text-[11px] bg-white/[0.04] border-b border-white/[0.07] text-zinc-300 flex items-center justify-between">
          <span>{actionMsg}</span>
          <button type="button" onClick={() => setActionMsg(null)} className="text-zinc-500 hover:text-zinc-200">
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      {/* Canvas Area */}
      <div className="relative flex-1 min-h-0">
        {loading && !activeItem ? (
          <div className="h-full flex items-center justify-center text-xs text-zinc-500">
            Loading workflow graph…
          </div>
        ) : !activeItem ? (
          <div className="h-full flex flex-col items-center justify-center px-8 text-center">
            <div className="w-12 h-12 rounded-2xl bg-[#18191e] border border-white/[0.08] flex items-center justify-center mb-3">
              <Plus className="w-5 h-5 text-zinc-400" />
            </div>
            <p className="text-[13px] font-medium text-zinc-200">No workflow drafts or rules yet</p>
            <p className="text-[11.5px] text-zinc-500 mt-1 max-w-[340px] leading-relaxed">
              Ask in chat to build a workflow (for example: &ldquo;Whenever there is a red car,
              capture its number plate and alert me&rdquo;). Nodes appear here live as the agent
              drafts, edits, or arms them.
            </p>
          </div>
        ) : (
          <ReactFlow
            key={`${activeItem.kind}:${activeItem.id}`}
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            fitView
            fitViewOptions={FIT_OPTIONS}
            minZoom={MIN_ZOOM}
            maxZoom={MAX_ZOOM}
            zoomOnScroll
            zoomOnPinch
            nodesDraggable
            nodesConnectable={false}
            elementsSelectable
            onNodeClick={(_, node) => setSelectedStep((node.data as any)?.step || null)}
            onPaneClick={() => setSelectedStep(null)}
            proOptions={{ hideAttribution: true }}
          >
            <Background variant={BackgroundVariant.Dots} gap={20} size={1.25} color="#2c2f36" />
            <WorkflowZoomControls />
          </ReactFlow>
        )}

        {/* Latest Run Footer Pill */}
        {latestRun && (
          <div className="absolute bottom-3 right-3 px-2.5 py-1.5 rounded-lg bg-[#141519]/90 backdrop-blur border border-white/[0.09] text-[10.5px] font-mono text-zinc-300 flex items-center gap-2">
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                latestRun.status === "completed"
                  ? "bg-emerald-400"
                  : latestRun.status === "filtered"
                  ? "bg-amber-400"
                  : "bg-red-400"
              }`}
            />
            <span>last run: {latestRun.status}</span>
            {Array.isArray(latestRun.track_ids) && latestRun.track_ids.length > 0 && (
              <span className="text-zinc-500">track #{latestRun.track_ids[0]}</span>
            )}
          </div>
        )}

        {/* Node Inspector Drawer */}
        {selectedStep && (
          <div className="absolute top-3 right-3 w-[270px] max-h-[calc(100%-56px)] overflow-y-auto rounded-xl bg-[#141519]/95 backdrop-blur border border-white/[0.1] shadow-2xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11.5px] font-medium text-zinc-100 font-mono">
                {selectedStep.type}
              </span>
              <button
                type="button"
                onClick={() => setSelectedStep(null)}
                className="text-zinc-500 hover:text-zinc-200"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <pre className="text-[10.5px] leading-relaxed font-mono text-zinc-300 bg-black/40 border border-white/[0.06] rounded-lg p-2 overflow-x-auto whitespace-pre-wrap break-all">
              {JSON.stringify(selectedStep, null, 2)}
            </pre>
            <p className="text-[10px] text-zinc-500">
              Ask in chat to swap this node, adjust thresholds, or change branches live.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
