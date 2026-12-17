import React, { useState, useMemo, useEffect } from "react";
import {
  X,
  Search,
  Server,
  Bot,
  Bell,
  Cpu,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Sparkles,
  Terminal,
  Shield,
  Sun,
  Moon,
  Palette,
} from "lucide-react";
import { DEFAULT_API_BASE, apiFetch, getServerConfig } from "@/lib/api";

export interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  theme: "dark" | "light";
  onChangeTheme: (t: "dark" | "light") => void;
  // Server / VPS state
  serverMode: "local" | "remote";
  setServerMode: (m: "local" | "remote") => void;
  serverUrlInput: string;
  setServerUrlInput: (v: string) => void;
  serverTokenInput: string;
  setServerTokenInput: (v: string) => void;
  serverTesting: boolean;
  serverFeedback: string | null;
  onApplyServerConfig: (mode: "local" | "remote") => Promise<void>;
  // Provider state
  activeProvider: "pi" | "antigravity" | "native";
  setActiveProvider: (p: "pi" | "antigravity" | "native") => void;
  providerInfo: any;
  cfgAgyModel: string;
  setCfgAgyModel: (v: string) => void;
  cfgAnthropicBase: string;
  setCfgAnthropicBase: (v: string) => void;
  cfgAnthropicKey: string;
  setCfgAnthropicKey: (v: string) => void;
  cfgAnthropicModel: string;
  setCfgAnthropicModel: (v: string) => void;
  cfgGeminiKey: string;
  setCfgGeminiKey: (v: string) => void;
  providerSaving: boolean;
  providerFeedback: string | null;
  onSaveProviderConfig: (nextProvider?: "pi" | "antigravity" | "native") => Promise<void>;
  onAgyLogin: () => Promise<void>;
  onRefreshProviderStatus: () => Promise<void>;
  // Notifications state
  notifTgToken: string;
  setNotifTgToken: (v: string) => void;
  notifTgChat: string;
  setNotifTgChat: (v: string) => void;
  notifDiscord: string;
  setNotifDiscord: (v: string) => void;
  notifWebhook: string;
  setNotifWebhook: (v: string) => void;
  notifStatus: any;
  notifFeedback: string | null;
  onSaveNotifConfig: () => Promise<void>;
}

type SettingsSection = "providers" | "appearance" | "server" | "notifications";

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  onClose,
  theme,
  onChangeTheme,
  serverMode,
  setServerMode,
  serverUrlInput,
  setServerUrlInput,
  serverTokenInput,
  setServerTokenInput,
  serverTesting,
  serverFeedback,
  onApplyServerConfig,
  activeProvider,
  setActiveProvider,
  providerInfo,
  cfgAgyModel,
  setCfgAgyModel,
  cfgAnthropicBase,
  setCfgAnthropicBase,
  cfgAnthropicKey,
  setCfgAnthropicKey,
  cfgAnthropicModel,
  setCfgAnthropicModel,
  cfgGeminiKey,
  setCfgGeminiKey,
  providerSaving,
  providerFeedback,
  onSaveProviderConfig,
  onAgyLogin,
  onRefreshProviderStatus,
  notifTgToken,
  setNotifTgToken,
  notifTgChat,
  setNotifTgChat,
  notifDiscord,
  setNotifDiscord,
  notifWebhook,
  setNotifWebhook,
  notifStatus,
  notifFeedback,
  onSaveNotifConfig,
}) => {
  const [section, setSection] = useState<SettingsSection>("providers");
  const [selectedProvider, setSelectedProvider] = useState<"antigravity" | "codex" | "claude" | "pi" | "native">(activeProvider);
  const [searchQuery, setSearchQuery] = useState("");
  const [checking, setChecking] = useState(false);
  const [rfKeyInput, setRfKeyInput] = useState("");
  const [rfConfigured, setRfConfigured] = useState(false);
  const [rfMaskedKey, setRfMaskedKey] = useState("");
  const [rfSaving, setRfSaving] = useState(false);
  const [rfFeedback, setRfFeedback] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    apiFetch("/api/roboflow/config", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        if (d) {
          setRfConfigured(Boolean(d.configured));
          setRfMaskedKey(d.masked_key || "");
        }
      })
      .catch(() => {});
  }, [open]);

  const navGroups = useMemo(
    () => [
      {
        label: "General",
        items: [
          { id: "appearance" as SettingsSection, title: "Appearance", icon: Palette },
        ],
      },
      {
        label: "Agents",
        items: [
          { id: "providers" as SettingsSection, title: "Providers", icon: Bot },
        ],
      },
      {
        label: "Runtime & Cloud",
        items: [
          { id: "server" as SettingsSection, title: "Server & VPS", icon: Server },
          { id: "notifications" as SettingsSection, title: "Notifications", icon: Bell },
        ],
      },
    ],
    []
  );

  if (!open) return null;

  const q = searchQuery.trim().toLowerCase();
  const agyInstalled = Boolean(providerInfo?.antigravity?.installed);
  const agyAuthenticated = Boolean(providerInfo?.antigravity?.authenticated);
  const agyAuthMessage = providerInfo?.antigravity?.auth_message || "";
  const agyVersion = providerInfo?.antigravity?.version || "";
  const agyBinary = providerInfo?.antigravity?.binary || "agy";
  const byokConfigured = Boolean(
    providerInfo?.byok?.has_anthropic_key || providerInfo?.byok?.has_gemini_key
  );

  const sectionLabel =
    section === "providers"
      ? "Providers"
      : section === "appearance"
      ? "Appearance"
      : section === "server"
      ? "Server & VPS"
      : "Notifications";

  const activeHostLabel = getServerConfig().isRemote
    ? getServerConfig().url.replace(/^https?:\/\//, "")
    : "LOCAL-PC";

  const providersList: Array<{
    id: "antigravity" | "codex" | "claude" | "pi" | "native";
    name: string;
    version?: string;
    subtitle: string;
    ok: boolean;
    icon: React.ReactNode;
  }> = [
    {
      id: "antigravity",
      name: "Antigravity",
      version: agyVersion ? `v${agyVersion}` : "ACP",
      subtitle: !agyInstalled
        ? "Not found · Install agy CLI"
        : agyAuthenticated
        ? "Signed in · Google account (ACP)"
        : "Sign-in required · Click to authenticate",
      ok: agyInstalled && agyAuthenticated,
      icon: <Sparkles className="w-4 h-4 text-blue-400" strokeWidth={1.6} />,
    },
    {
      id: "codex",
      name: "Codex",
      version: "ACP",
      subtitle: "ChatGPT Plus / Pro subscription (codex CLI)",
      ok: false,
      icon: <Terminal className="w-4 h-4 text-emerald-400" strokeWidth={1.6} />,
    },
    {
      id: "claude",
      name: "Claude Code",
      version: "ACP",
      subtitle: "Claude Pro / Max subscription (claude CLI)",
      ok: false,
      icon: <Sparkles className="w-4 h-4 text-orange-400" strokeWidth={1.6} />,
    },
    {
      id: "pi",
      name: "Pi Agent",
      version: "BYOK",
      subtitle: byokConfigured
        ? `Configured · ${providerInfo?.byok?.anthropic_model || "API endpoint"}`
        : "Needs Anthropic or Gemini API key",
      ok: byokConfigured,
      icon: <Terminal className="w-4 h-4 text-amber-400" strokeWidth={1.6} />,
    },
    {
      id: "native",
      name: "Native Python",
      version: "fallback",
      subtitle: byokConfigured
        ? "Ready · Zero-Node Python harness"
        : "Needs Anthropic API key",
      ok: byokConfigured,
      icon: <Cpu className="w-4 h-4 text-zinc-400" strokeWidth={1.6} />,
    },
  ];

  const handleRefreshAll = async () => {
    setChecking(true);
    try {
      await onRefreshProviderStatus();
    } finally {
      setChecking(false);
    }
  };

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-5xl h-[82vh] max-h-[760px] rounded-2xl bg-[#09090b] border border-white/[0.09] shadow-2xl flex overflow-hidden text-zinc-200"
      >
        {/* Left Settings Sidebar */}
        <aside className="w-56 shrink-0 bg-[#0d0d10] border-r border-white/[0.07] flex flex-col justify-between p-3 select-none">
          <div className="space-y-4">
            {/* Search Input */}
            <div className="relative flex items-center">
              <Search
                className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 pointer-events-none"
                strokeWidth={1.6}
              />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search"
                className="w-full h-8 pl-8 pr-7 rounded-lg bg-[#09090b] border border-white/[0.08] text-xs text-zinc-200 placeholder-zinc-500 outline-none focus:border-white/[0.2] transition-colors"
              />
              <span className="absolute right-2 px-1.5 py-0.5 rounded bg-white/[0.06] border border-white/[0.08] text-[10px] font-mono text-zinc-500 leading-none">
                /
              </span>
            </div>

            {/* Grouped Navigation */}
            <div className="space-y-4">
              {navGroups.map((group) => {
                const visibleItems = group.items.filter(
                  (it) => !q || it.title.toLowerCase().includes(q) || group.label.toLowerCase().includes(q)
                );
                if (visibleItems.length === 0) return null;
                return (
                  <div key={group.label} className="space-y-1">
                    <div className="px-2 text-[11px] font-medium text-zinc-500">
                      {group.label}
                    </div>
                    {visibleItems.map((it) => {
                      const Icon = it.icon;
                      const isActive = section === it.id;
                      return (
                        <button
                          key={it.id}
                          type="button"
                          onClick={() => setSection(it.id)}
                          className={`w-full h-8 px-2.5 rounded-lg flex items-center gap-2.5 text-[13px] font-medium transition-colors border ${
                            isActive
                              ? "bg-blue-500/[0.1] border-blue-500/60 text-zinc-100"
                              : "border-transparent text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04]"
                          }`}
                        >
                          <Icon
                            className={`w-4 h-4 shrink-0 ${
                              isActive ? "text-zinc-200" : "text-zinc-500"
                            }`}
                            strokeWidth={1.6}
                          />
                          <span className="truncate">{it.title}</span>
                        </button>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Bottom Connection Badge */}
          <div className="pt-3 border-t border-white/[0.06] space-y-1.5">
            <div className="px-2 text-[11px] text-zinc-500">Connection</div>
            <div className="px-2 py-1.5 rounded-lg bg-white/[0.03] border border-white/[0.06] flex items-center gap-2">
              <span className="w-6 h-6 rounded-full bg-blue-500/90 text-[11px] font-semibold text-white flex items-center justify-center shrink-0">
                {serverMode === "remote" ? "V" : "L"}
              </span>
              <div className="min-w-0">
                <div className="text-[11.5px] font-medium text-zinc-200 truncate">
                  {serverMode === "remote" ? "Remote VPS" : "Local PC"}
                </div>
                <div className="text-[10px] font-mono text-zinc-500 truncate">
                  {activeHostLabel}
                </div>
              </div>
            </div>
          </div>
        </aside>

        {/* Right Main Settings Pane */}
        <div className="flex-1 flex flex-col min-w-0 bg-[#09090b]">
          {/* Breadcrumb Header */}
          <div className="h-12 px-6 border-b border-white/[0.07] flex items-center justify-between shrink-0">
            <div className="flex items-center gap-2 text-[13px]">
              <span className="text-zinc-500">Settings</span>
              <span className="text-zinc-700">/</span>
              <span className="font-medium text-zinc-100">{sectionLabel}</span>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06] transition-colors"
              aria-label="Close settings"
            >
              <X className="w-4 h-4" strokeWidth={1.6} />
            </button>
          </div>

          {/* Scrollable Body */}
          <div className="flex-1 overflow-y-auto px-7 py-5 space-y-5">
            {/* Context Bar (t3code style: Applying settings for All cameras on HOST) */}
            <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
              <span>Applying settings for</span>
              <span className="px-2.5 py-1 rounded-lg bg-[#111115] border border-white/[0.08] text-zinc-200 font-medium">
                All cameras
              </span>
              <span>on</span>
              <button
                type="button"
                onClick={() => setSection("server")}
                className="px-2.5 py-1 rounded-lg bg-[#111115] hover:bg-[#17171d] border border-white/[0.08] text-zinc-200 font-mono text-[11.5px] flex items-center gap-1.5 transition-colors"
              >
                <Server className="w-3.5 h-3.5 text-zinc-400" strokeWidth={1.6} />
                <span>{activeHostLabel}</span>
              </button>
            </div>

            {/* ================================================================= */}
            {/* SECTION 0: APPEARANCE (Dark vs iOS Light)                         */}
            {/* ================================================================= */}
            {section === "appearance" && (
              <div className="space-y-4">
                <div>
                  <h2 className="text-sm font-medium text-zinc-100">Appearance</h2>
                  <p className="text-xs text-zinc-500 mt-0.5">
                    Choose between Carbon Graphite Dark and Apple iOS-inspired Light mode.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <button
                    type="button"
                    onClick={() => onChangeTheme("dark")}
                    className={`p-4 rounded-xl border text-left transition-colors space-y-2.5 ${
                      theme === "dark"
                        ? "bg-white/[0.06] border-blue-500/70"
                        : "bg-[#0d0d10] border-white/[0.08] hover:border-white/[0.16]"
                    }`}
                  >
                    <div className="h-20 rounded-lg bg-[#09090b] border border-white/[0.1] p-2.5 flex flex-col justify-between">
                      <div className="flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-[#FF3B30]" />
                        <span className="w-10 h-1.5 rounded bg-white/20" />
                      </div>
                      <div className="flex justify-end">
                        <span className="w-14 h-4 rounded-full bg-[#0A84FF]" />
                      </div>
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 text-xs font-medium text-zinc-100">
                        <Moon className="w-3.5 h-3.5" strokeWidth={1.6} />
                        <span>Graphite Dark</span>
                      </div>
                      {theme === "dark" && (
                        <span className="text-[10.5px] font-mono text-blue-400">Active</span>
                      )}
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => onChangeTheme("light")}
                    className={`p-4 rounded-xl border text-left transition-colors space-y-2.5 ${
                      theme === "light"
                        ? "bg-white/[0.06] border-blue-500/70"
                        : "bg-[#0d0d10] border-white/[0.08] hover:border-white/[0.16]"
                    }`}
                  >
                    <div className="h-20 rounded-lg bg-[#f2f2f7] border border-black/10 p-2.5 flex flex-col justify-between">
                      <div className="flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-[#FF3B30]" />
                        <span className="w-10 h-1.5 rounded bg-black/15" />
                      </div>
                      <div className="flex justify-end">
                        <span className="w-14 h-4 rounded-full bg-[#007AFF]" />
                      </div>
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 text-xs font-medium text-zinc-100">
                        <Sun className="w-3.5 h-3.5" strokeWidth={1.6} />
                        <span>iOS Light</span>
                      </div>
                      {theme === "light" && (
                        <span className="text-[10.5px] font-mono text-blue-400">Active</span>
                      )}
                    </div>
                  </button>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SECTION 1: PROVIDERS (Split Master-Detail like t3code screenshot) */}
            {/* ================================================================= */}
            {section === "providers" && (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-medium text-zinc-100">Providers</h2>
                  <button
                    type="button"
                    onClick={handleRefreshAll}
                    className="text-xs text-zinc-400 hover:text-zinc-200 flex items-center gap-1.5 transition-colors"
                  >
                    <RefreshCw
                      className={`w-3.5 h-3.5 ${checking ? "animate-spin" : ""}`}
                      strokeWidth={1.6}
                    />
                    <span>{checking ? "Checking..." : "Check status"}</span>
                  </button>
                </div>

                {/* Master-Detail Split Card */}
                <div className="rounded-xl border border-white/[0.08] bg-[#0d0d10] grid grid-cols-1 md:grid-cols-[248px_1fr] min-h-[420px] overflow-hidden">
                  {/* Left Provider List */}
                  <div className="border-b md:border-b-0 md:border-r border-white/[0.07] divide-y divide-white/[0.05]">
                    {providersList.map((prov) => {
                      const isSelected = selectedProvider === prov.id;
                      const isEnabled = activeProvider === prov.id;
                      return (
                        <div
                          key={prov.id}
                          onClick={() => setSelectedProvider(prov.id)}
                          className={`p-3.5 cursor-pointer transition-colors flex items-start justify-between gap-2.5 ${
                            isSelected ? "bg-white/[0.05]" : "hover:bg-white/[0.025]"
                          }`}
                        >
                          <div className="flex items-start gap-2.5 min-w-0">
                            <span className="mt-0.5 shrink-0">{prov.icon}</span>
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5">
                                <span className="text-[13px] font-medium text-zinc-100 truncate">
                                  {prov.name}
                                </span>
                                {prov.version && (
                                  <span className="text-[10.5px] font-mono text-zinc-500">
                                    {prov.version}
                                  </span>
                                )}
                              </div>
                              <div className="flex items-center gap-1.5 mt-1">
                                <span
                                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                                    prov.ok ? "bg-emerald-400" : "bg-red-400"
                                  }`}
                                />
                                <span className="text-[11px] text-zinc-400 leading-snug line-clamp-2">
                                  {prov.subtitle}
                                </span>
                              </div>
                            </div>
                          </div>

                          {/* t3code Blue Toggle Switch */}
                          <button
                            type="button"
                            role="switch"
                            aria-checked={isEnabled}
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedProvider(prov.id);
                              if (prov.id === "antigravity" || prov.id === "pi" || prov.id === "native") {
                                setActiveProvider(prov.id);
                                onSaveProviderConfig(prov.id);
                              }
                            }}
                            title={`Activate ${prov.name}`}
                            className={`mt-0.5 w-8 h-[18px] rounded-full p-0.5 transition-colors shrink-0 flex items-center ${
                              isEnabled
                                ? "bg-blue-500 justify-end"
                                : "bg-zinc-700/80 justify-start"
                            }`}
                          >
                            <span className="w-3.5 h-3.5 rounded-full bg-white shadow-sm block" />
                          </button>
                        </div>
                      );
                    })}
                  </div>

                  {/* Right Provider Detail Pane */}
                  <div className="p-5 space-y-5 bg-[#0b0b0e]">
                    {selectedProvider === "antigravity" && (
                      <>
                        <div className="flex items-center gap-2.5">
                          <Sparkles className="w-4 h-4 text-blue-400" strokeWidth={1.6} />
                          <h3 className="text-sm font-medium text-zinc-100">Antigravity</h3>
                          {agyVersion && (
                            <span className="text-xs font-mono text-zinc-500">v{agyVersion}</span>
                          )}
                        </div>

                        {/* Status Block */}
                        <div className="space-y-1.5 pb-4 border-b border-white/[0.06]">
                          <div className="text-xs font-medium text-zinc-300">Status</div>
                          <div className="flex items-center gap-2 text-xs">
                            {agyInstalled && agyAuthenticated ? (
                              <>
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" strokeWidth={1.75} />
                                <span className="text-emerald-300">Signed in · Ready over ACP</span>
                              </>
                            ) : agyInstalled ? (
                              <>
                                <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0" strokeWidth={1.75} />
                                <span className="text-amber-300">Installed · Sign-in or verification required</span>
                              </>
                            ) : (
                              <>
                                <AlertCircle className="w-3.5 h-3.5 text-red-400 shrink-0" strokeWidth={1.75} />
                                <span className="text-red-300">Not found</span>
                              </>
                            )}
                          </div>
                          <p className="text-[11.5px] text-zinc-500 leading-relaxed">
                            {agyAuthMessage ||
                              (agyInstalled
                                ? "Spawns your local agy CLI over Agent Client Protocol (ACP) with all 21 VisionOps MCP tools attached."
                                : "Could not find the Antigravity CLI ('agy') on PATH. Install agy or switch to Pi Agent (BYOK).")}
                          </p>
                        </div>

                        {/* Runtime Key-Value Rows */}
                        <div className="space-y-4">
                          <div className="text-xs font-medium text-zinc-300">Runtime</div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Model</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Choose which Antigravity model powers ACP turns
                              </div>
                            </div>
                            <select
                              value={cfgAgyModel}
                              onChange={(e) => setCfgAgyModel(e.target.value)}
                              style={{ colorScheme: "dark" }}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none cursor-pointer"
                            >
                              <option value="" className="bg-[#111115] text-zinc-200">
                                Default (agy active model)
                              </option>
                              {(providerInfo?.antigravity?.models || []).map((m: any) => (
                                <option key={m.id} value={m.id} className="bg-[#111115] text-zinc-100">
                                  {m.name || m.id}
                                </option>
                              ))}
                            </select>
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Binary path</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Path to the official agy binary detected on this host
                              </div>
                            </div>
                            <input
                              type="text"
                              readOnly
                              value={agyBinary}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.08] text-xs font-mono text-zinc-400 outline-none"
                            />
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Google account</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Sign in once via agy acp --login. Credentials stay in your local profile.
                              </div>
                            </div>
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                onClick={onAgyLogin}
                                disabled={!agyInstalled}
                                className={`h-8 px-3 rounded-lg disabled:opacity-40 text-xs font-medium transition-colors ${
                                  agyAuthenticated
                                    ? "bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.09] text-zinc-200"
                                    : "bg-zinc-100 hover:bg-white text-zinc-950"
                                }`}
                              >
                                {agyAuthenticated ? "Switch account" : "Sign in with Google"}
                              </button>
                            </div>
                          </div>
                        </div>
                      </>
                    )}

                    {(selectedProvider === "codex" || selectedProvider === "claude") && (
                      <>
                        <div className="flex items-center gap-2.5">
                          {selectedProvider === "codex" ? (
                            <Terminal className="w-4 h-4 text-emerald-400" strokeWidth={1.6} />
                          ) : (
                            <Sparkles className="w-4 h-4 text-orange-400" strokeWidth={1.6} />
                          )}
                          <h3 className="text-sm font-medium text-zinc-100">
                            {selectedProvider === "codex" ? "Codex" : "Claude Code"}
                          </h3>
                          <span className="text-xs font-mono text-zinc-500">ACP</span>
                        </div>

                        <div className="space-y-1.5 pb-4 border-b border-white/[0.06]">
                          <div className="text-xs font-medium text-zinc-300">Status</div>
                          <div className="flex items-center gap-2 text-xs">
                            <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0" strokeWidth={1.75} />
                            <span className="text-amber-300">
                              {selectedProvider === "codex"
                                ? "Connect your ChatGPT Plus/Pro subscription via codex CLI"
                                : "Connect your Claude Pro/Max subscription via claude CLI"}
                            </span>
                          </div>
                          <p className="text-[11.5px] text-zinc-500 leading-relaxed">
                            {selectedProvider === "codex"
                              ? "Spawns your local codex CLI over Agent Client Protocol (ACP) with all 21 VisionOps MCP tools attached—no separate API billing."
                              : "Spawns your local claude CLI over Agent Client Protocol (ACP) with all 21 VisionOps MCP tools attached—no separate API billing."}
                          </p>
                        </div>

                        <div className="space-y-4">
                          <div className="text-xs font-medium text-zinc-300">Runtime</div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Model</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Choose which {selectedProvider === "codex" ? "Codex" : "Claude"} model powers ACP turns
                              </div>
                            </div>
                            <select
                              style={{ colorScheme: "dark" }}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] text-xs font-mono text-zinc-200 outline-none cursor-pointer"
                            >
                              {selectedProvider === "codex" ? (
                                <>
                                  <option value="">Default (codex active model)</option>
                                  <option value="gpt-5.3-codex">gpt-5.3-codex</option>
                                  <option value="gpt-5-codex">gpt-5-codex</option>
                                </>
                              ) : (
                                <>
                                  <option value="">Default (claude active model)</option>
                                  <option value="claude-sonnet-4-5">claude-sonnet-4-5</option>
                                  <option value="claude-opus-4-5">claude-opus-4-5</option>
                                </>
                              )}
                            </select>
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">CLI command</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Local subscription CLI expected on PATH
                              </div>
                            </div>
                            <input
                              type="text"
                              readOnly
                              value={selectedProvider === "codex" ? "codex --acp" : "claude --acp"}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.08] text-xs font-mono text-zinc-400 outline-none"
                            />
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center pt-1">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">
                                {selectedProvider === "codex" ? "OpenAI / ChatGPT account" : "Anthropic / Claude account"}
                              </div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                {selectedProvider === "codex"
                                  ? "Sign in once via `codex login`. Credentials stay in your local profile."
                                  : "Sign in once via `claude login`. Credentials stay in your local profile."}
                              </div>
                            </div>
                            <div className="flex justify-end">
                              <button
                                type="button"
                                onClick={handleRefreshAll}
                                className="h-8 px-3 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.1] text-zinc-200 text-xs font-medium transition-colors"
                              >
                                {selectedProvider === "codex" ? "Check codex CLI" : "Check claude CLI"}
                              </button>
                            </div>
                          </div>
                        </div>
                      </>
                    )}

                    {(selectedProvider === "pi" || selectedProvider === "native") && (
                      <>
                        <div className="flex items-center gap-2.5">
                          {selectedProvider === "pi" ? (
                            <Terminal className="w-4 h-4 text-amber-400" strokeWidth={1.6} />
                          ) : (
                            <Cpu className="w-4 h-4 text-zinc-400" strokeWidth={1.6} />
                          )}
                          <h3 className="text-sm font-medium text-zinc-100">
                            {selectedProvider === "pi" ? "Pi Agent Harness" : "Native Python Harness"}
                          </h3>
                        </div>

                        <div className="space-y-1.5 pb-4 border-b border-white/[0.06]">
                          <div className="text-xs font-medium text-zinc-300">Status</div>
                          <div className="flex items-center gap-2 text-xs">
                            <span
                              className={`w-2 h-2 rounded-full ${
                                byokConfigured ? "bg-emerald-400" : "bg-amber-400"
                              }`}
                            />
                            <span className="text-zinc-200">
                              {byokConfigured
                                ? "Authenticated · Custom API endpoint"
                                : "API key required"}
                            </span>
                          </div>
                          <p className="text-[11.5px] text-zinc-500">
                            Keys are saved locally to <span className="font-mono text-zinc-400">{providerInfo?.env_path || ".env"}</span> and hot-reloaded immediately.
                          </p>
                        </div>

                        <div className="space-y-3.5">
                          <div className="text-xs font-medium text-zinc-300">Runtime &amp; Credentials</div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Anthropic base URL</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Anthropic or compatible proxy endpoint
                              </div>
                            </div>
                            <input
                              type="text"
                              value={cfgAnthropicBase}
                              onChange={(e) => setCfgAnthropicBase(e.target.value)}
                              placeholder="https://api.anthropic.com"
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                            />
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">
                                API token {providerInfo?.byok?.has_anthropic_key ? "(set)" : ""}
                              </div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Leave blank to keep existing key
                              </div>
                            </div>
                            <input
                              type="password"
                              value={cfgAnthropicKey}
                              onChange={(e) => setCfgAnthropicKey(e.target.value)}
                              placeholder={providerInfo?.byok?.has_anthropic_key ? "••••••••••••" : "sk-ant-..."}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                            />
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">Model ID</div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Primary reasoning model for tool orchestration
                              </div>
                            </div>
                            <input
                              type="text"
                              value={cfgAnthropicModel}
                              onChange={(e) => setCfgAnthropicModel(e.target.value)}
                              placeholder="claude-sonnet-4-5"
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                            />
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-[1fr_240px] gap-3 items-center">
                            <div>
                              <div className="text-xs font-medium text-zinc-200">
                                Gemini API key {providerInfo?.byok?.has_gemini_key ? "(set)" : "(optional)"}
                              </div>
                              <div className="text-[11px] text-zinc-500 mt-0.5">
                                Used for fast VLM scene grounding &amp; alert verification
                              </div>
                            </div>
                            <input
                              type="password"
                              value={cfgGeminiKey}
                              onChange={(e) => setCfgGeminiKey(e.target.value)}
                              placeholder={providerInfo?.byok?.has_gemini_key ? "••••••••••••" : "AIza..."}
                              className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                            />
                          </div>
                        </div>
                      </>
                    )}

                    {/* Save Bar */}
                    <div className="pt-4 border-t border-white/[0.06] flex items-center justify-between gap-3">
                      <span className="text-xs text-zinc-400 truncate">
                        {providerFeedback || ""}
                      </span>
                      <button
                        type="button"
                        disabled={providerSaving || selectedProvider === "codex" || selectedProvider === "claude"}
                        onClick={() => onSaveProviderConfig(selectedProvider === "codex" || selectedProvider === "claude" ? "antigravity" : selectedProvider)}
                        className="h-8 px-3.5 rounded-lg bg-zinc-100 hover:bg-white disabled:opacity-50 text-zinc-950 text-xs font-medium transition-colors shrink-0"
                      >
                        {providerSaving
                          ? "Saving..."
                          : activeProvider === selectedProvider
                          ? "Save changes"
                          : `Save & activate ${selectedProvider === "antigravity" ? "Antigravity" : selectedProvider === "codex" ? "Codex" : selectedProvider === "claude" ? "Claude Code" : selectedProvider === "native" ? "Native" : "Pi"}`}
                      </button>
                    </div>
                  </div>
                </div>

                {/* Roboflow Universe API Key Card */}
                <div className="rounded-xl border border-white/[0.08] bg-[#0d0d10] p-5 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <div className="text-xs font-medium text-zinc-200 flex items-center gap-2">
                        <span>Roboflow Universe (Custom Vision Models)</span>
                        <span
                          className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium ${
                            rfConfigured
                              ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                              : "bg-white/[0.06] text-zinc-400 border border-white/[0.08]"
                          }`}
                        >
                          {rfConfigured ? `Configured (${rfMaskedKey})` : "Not set"}
                        </span>
                      </div>
                      <p className="text-[11px] text-zinc-500 mt-0.5">
                        Paste your Roboflow <span className="text-zinc-300">Private API Key</span> to let the agent download community models from Roboflow Universe.
                      </p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      type="password"
                      value={rfKeyInput}
                      onChange={e => setRfKeyInput(e.target.value)}
                      placeholder={rfConfigured ? "Paste new key to replace..." : "rf_... (Private API Key)"}
                      className="flex-1 h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                    />
                    <button
                      type="button"
                      disabled={rfSaving || !rfKeyInput.trim()}
                      onClick={async () => {
                        setRfSaving(true);
                        setRfFeedback(null);
                        try {
                          const res = await apiFetch("/api/roboflow/config", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ api_key: rfKeyInput.trim() }),
                          });
                          if (res.ok) {
                            const d = await res.json();
                            setRfConfigured(Boolean(d.configured));
                            setRfMaskedKey("saved");
                            setRfKeyInput("");
                            setRfFeedback("Roboflow API key saved to .env");
                          } else {
                            setRfFeedback(`Error: ${res.status}`);
                          }
                        } catch (e: any) {
                          setRfFeedback(e?.message || "Failed to save key");
                        } finally {
                          setRfSaving(false);
                        }
                      }}
                      className="h-8 px-3.5 rounded-lg bg-zinc-100 hover:bg-white disabled:opacity-40 text-zinc-950 text-xs font-medium transition-colors shrink-0"
                    >
                      {rfSaving ? "Saving..." : "Save key"}
                    </button>
                  </div>
                  {rfFeedback && (
                    <div className="text-[11px] text-emerald-400">{rfFeedback}</div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SECTION 2: SERVER & 24/7 REMOTE VPS                               */}
            {/* ================================================================= */}
            {section === "server" && (
              <div className="space-y-4">
                <div>
                  <h2 className="text-sm font-medium text-zinc-100">Server &amp; 24/7 VPS</h2>
                  <p className="text-xs text-zinc-500 mt-0.5">
                    Run inference locally on this PC or connect to an always-on Linux VPS (Oracle Free Tier, Hetzner) over Tailscale or Cloudflare Tunnel.
                  </p>
                </div>

                <div className="rounded-xl border border-white/[0.08] bg-[#0d0d10] p-5 space-y-5">
                  <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center">
                    <div>
                      <div className="text-xs font-medium text-zinc-200">Host mode</div>
                      <div className="text-[11px] text-zinc-500 mt-0.5">
                        Switch between local sidecar and remote 24/7 server
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 p-1 rounded-lg bg-[#09090b] border border-white/[0.08]">
                      <button
                        type="button"
                        onClick={() => setServerMode("local")}
                        className={`h-7 rounded-md text-xs font-medium transition-colors ${
                          serverMode === "local"
                            ? "bg-white/[0.1] text-zinc-100"
                            : "text-zinc-500 hover:text-zinc-300"
                        }`}
                      >
                        Local PC
                      </button>
                      <button
                        type="button"
                        onClick={() => setServerMode("remote")}
                        className={`h-7 rounded-md text-xs font-medium transition-colors ${
                          serverMode === "remote"
                            ? "bg-white/[0.1] text-zinc-100"
                            : "text-zinc-500 hover:text-zinc-300"
                        }`}
                      >
                        Remote VPS
                      </button>
                    </div>
                  </div>

                  {serverMode === "remote" && (
                    <>
                      <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                        <div>
                          <div className="text-xs font-medium text-zinc-200">Quick Pair Link</div>
                          <div className="text-[11px] text-zinc-500 mt-0.5">
                            Paste output from <code className="text-zinc-300">python -m visionharness.pair</code>
                          </div>
                        </div>
                        <input
                          type="text"
                          value=""
                          onChange={(e) => {
                            const raw = e.target.value.trim();
                            try {
                              const parsed = new URL(raw.replace(/^visionharness:\/\//, "http://"));
                              const u = parsed.searchParams.get("url");
                              const t = parsed.searchParams.get("token");
                              if (u) setServerUrlInput(u);
                              if (t) setServerTokenInput(t);
                            } catch {
                              // ignore invalid paste
                            }
                          }}
                          placeholder="visionharness://pair?url=..."
                          className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                        />
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                        <div>
                          <div className="text-xs font-medium text-zinc-200">Server URL</div>
                          <div className="text-[11px] text-zinc-500 mt-0.5">
                            Tailscale IP (http://100.x.y.z:8000) or HTTPS Cloudflare Tunnel
                          </div>
                        </div>
                        <input
                          type="text"
                          value={serverUrlInput}
                          onChange={(e) => setServerUrlInput(e.target.value)}
                          placeholder="http://100.64.0.12:8000"
                          className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                        />
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                        <div>
                          <div className="text-xs font-medium text-zinc-200">Access token</div>
                          <div className="text-[11px] text-zinc-500 mt-0.5">
                            Matches VISIONHARNESS_API_TOKEN in your VPS .env
                          </div>
                        </div>
                        <input
                          type="password"
                          value={serverTokenInput}
                          onChange={(e) => setServerTokenInput(e.target.value)}
                          placeholder="Bearer token"
                          className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                        />
                      </div>
                    </>
                  )}

                  <div className="pt-4 border-t border-white/[0.06] flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2 text-xs text-zinc-400 min-w-0">
                      <Shield className="w-3.5 h-3.5 text-zinc-500 shrink-0" strokeWidth={1.6} />
                      <span className="truncate">
                        {serverFeedback || `Active endpoint: ${getServerConfig().url || DEFAULT_API_BASE}`}
                      </span>
                    </div>
                    <button
                      type="button"
                      disabled={serverTesting}
                      onClick={() => onApplyServerConfig(serverMode)}
                      className="h-8 px-3.5 rounded-lg bg-zinc-100 hover:bg-white disabled:opacity-50 text-zinc-950 text-xs font-medium transition-colors shrink-0"
                    >
                      {serverTesting
                        ? "Testing..."
                        : serverMode === "remote"
                        ? "Test & connect VPS"
                        : "Switch to Local PC"}
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SECTION 3: NOTIFICATIONS (Telegram, Discord, Webhook)             */}
            {/* ================================================================= */}
            {section === "notifications" && (
              <div className="space-y-4">
                <div>
                  <h2 className="text-sm font-medium text-zinc-100">Notifications</h2>
                  <p className="text-xs text-zinc-500 mt-0.5">
                    Deliver real-time detection snapshots, VLM verdicts, and camera-offline alerts to external channels.
                  </p>
                </div>

                <div className="rounded-xl border border-white/[0.08] bg-[#0d0d10] p-5 space-y-4">
                  <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center">
                    <div>
                      <div className="text-xs font-medium text-zinc-200">
                        Telegram bot token {notifStatus?.telegram?.configured ? "(configured)" : ""}
                      </div>
                      <div className="text-[11px] text-zinc-500 mt-0.5">
                        Token from @BotFather for sending photo alerts
                      </div>
                    </div>
                    <input
                      type="password"
                      value={notifTgToken}
                      onChange={(e) => setNotifTgToken(e.target.value)}
                      placeholder={notifStatus?.telegram?.configured ? "••••••••••••" : "123456:ABC..."}
                      className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                    <div>
                      <div className="text-xs font-medium text-zinc-200">Telegram chat ID</div>
                      <div className="text-[11px] text-zinc-500 mt-0.5">
                        Target user or group chat ID
                      </div>
                    </div>
                    <input
                      type="text"
                      value={notifTgChat}
                      onChange={(e) => setNotifTgChat(e.target.value)}
                      placeholder="-1001234567890"
                      className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                    <div>
                      <div className="text-xs font-medium text-zinc-200">
                        Discord webhook URL {notifStatus?.discord?.configured ? "(configured)" : ""}
                      </div>
                      <div className="text-[11px] text-zinc-500 mt-0.5">
                        Posts alert snapshots directly into a Discord channel
                      </div>
                    </div>
                    <input
                      type="password"
                      value={notifDiscord}
                      onChange={(e) => setNotifDiscord(e.target.value)}
                      placeholder={notifStatus?.discord?.configured ? "••••••••••••" : "https://discord.com/api/webhooks/..."}
                      className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-[1fr_260px] gap-3 items-center pt-4 border-t border-white/[0.06]">
                    <div>
                      <div className="text-xs font-medium text-zinc-200">Generic webhook URL</div>
                      <div className="text-[11px] text-zinc-500 mt-0.5">
                        JSON POST payload for Slack, n8n, or Home Assistant
                      </div>
                    </div>
                    <input
                      type="text"
                      value={notifWebhook}
                      onChange={(e) => setNotifWebhook(e.target.value)}
                      placeholder="https://hooks.example.com/visionharness"
                      className="h-8 px-2.5 rounded-lg bg-[#09090b] border border-white/[0.09] focus:border-white/[0.24] text-xs font-mono text-zinc-200 outline-none"
                    />
                  </div>

                  <div className="pt-4 border-t border-white/[0.06] flex items-center justify-between gap-3">
                    <span className="text-xs text-zinc-400">{notifFeedback || ""}</span>
                    <button
                      type="button"
                      onClick={onSaveNotifConfig}
                      className="h-8 px-3.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 text-xs font-medium transition-colors"
                    >
                      Save channels
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default SettingsModal;
