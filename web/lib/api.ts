/**
 * Dynamic VisionHarness API client supporting both Local PC (http://localhost:8000)
 * and 24/7 Remote VPS backends (Tailscale IP or Cloudflare Tunnel URL) with optional
 * Bearer / query-token authentication.
 */

export const DEFAULT_API_BASE = "http://localhost:8000";
const STORAGE_URL_KEY = "visionharness_server_url";
const STORAGE_TOKEN_KEY = "visionharness_server_token";

export interface ServerConnectionConfig {
  url: string;
  token: string;
  isRemote: boolean;
}

export function normalizeServerUrl(raw: string): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return DEFAULT_API_BASE;
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return `http://${trimmed}`;
}

export function isLocalUrl(url: string): boolean {
  try {
    const u = new URL(normalizeServerUrl(url));
    return u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname === "::1";
  } catch {
    return true;
  }
}

export function getServerConfig(): ServerConnectionConfig {
  if (typeof window === "undefined") {
    return { url: DEFAULT_API_BASE, token: "", isRemote: false };
  }
  const savedUrl = window.localStorage.getItem(STORAGE_URL_KEY) || DEFAULT_API_BASE;
  const savedToken = window.localStorage.getItem(STORAGE_TOKEN_KEY) || "";
  const url = normalizeServerUrl(savedUrl);
  return {
    url,
    token: savedToken,
    isRemote: !isLocalUrl(url),
  };
}

export function saveServerConfig(url: string, token: string): ServerConnectionConfig {
  const normalized = normalizeServerUrl(url);
  const cleanToken = (token || "").trim();
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_URL_KEY, normalized);
    if (cleanToken) {
      window.localStorage.setItem(STORAGE_TOKEN_KEY, cleanToken);
    } else {
      window.localStorage.removeItem(STORAGE_TOKEN_KEY);
    }
  }
  return {
    url: normalized,
    token: cleanToken,
    isRemote: !isLocalUrl(normalized),
  };
}

export function getApiBase(): string {
  return getServerConfig().url;
}

/**
 * Build a full backend URL for a path (e.g. `/api/live/abc/feed` or `/output/alerts/x.jpg`).
 * Automatically appends `?token=...` when a remote API token is configured so `<img>` and
 * `<video>` tags authenticate seamlessly.
 */
export function apiUrl(path: string, includeToken = true): string {
  const { url, token } = getServerConfig();
  if (/^https?:\/\//i.test(path)) {
    return path;
  }
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  let full = `${url}${cleanPath}`;
  if (includeToken && token) {
    const sep = full.includes("?") ? "&" : "?";
    full = `${full}${sep}token=${encodeURIComponent(token)}`;
  }
  return full;
}

/**
 * Drop-in `fetch` wrapper that prefixes the active backend URL and attaches
 * `Authorization: Bearer <token>` when configured.
 */
export function apiFetch(pathOrUrl: string, init: RequestInit = {}): Promise<Response> {
  const { token } = getServerConfig();
  const target = /^https?:\/\//i.test(pathOrUrl) ? pathOrUrl : apiUrl(pathOrUrl, false);
  const headers = new Headers(init.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return fetch(target, { ...init, headers });
}
