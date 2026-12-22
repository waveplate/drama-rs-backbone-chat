const STORE = "drama.api-base.v1";

export function normalizeApiBaseUrl(value: string): string {
  if (!value.trim()) return "";
  let url: URL;
  try { url = new URL(value.trim()); } catch { throw new Error("Enter a full HTTP or HTTPS URL, such as http://127.0.0.1:8080."); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error("Use an HTTP or HTTPS server URL without credentials, a query, or a fragment.");
  }
  url.pathname = url.pathname.replace(/\/+$/, "").replace(/\/v1$/, "");
  return url.toString().replace(/\/+$/, "");
}

let baseUrl = "";
try { baseUrl = normalizeApiBaseUrl(localStorage.getItem(STORE) ?? ""); } catch {}

export const getApiBaseUrl = () => baseUrl;
export function setApiBaseUrl(value: string): string {
  const next = normalizeApiBaseUrl(value);
  baseUrl = next;
  try { localStorage.setItem(STORE, next); } catch {}
  return next;
}
export const apiUrl = (path: string) => `${baseUrl}${path}`;
export const apiFetch = (path: string, init?: RequestInit) => fetch(apiUrl(path), init);
