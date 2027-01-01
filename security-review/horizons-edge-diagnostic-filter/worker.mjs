// Staging candidate: remove only the exact five verified Horizons diagnostics
// from the delivered VeriFYD SPA HTML. The origin and its CSP remain untouched.
// Route only through an approved Cloudflare-managed hostname; do not deploy
// as an unrestricted proxy or attach to the production zone without approval.
const HOSTS = new Set(["vfvid.com", "www.vfvid.com"]);
const MAX_HTML_BYTES = 256 * 1024;
const SCRIPT_SELECTOR = 'head script[type="module"]:not([src])';
const HASHES = new Set([
  "757655af7d28ae19b4cc29ab2c52bea0eaeaac6f57c6d627ad3531eedb97057d",
  "2bad6283fe1b7273f6bf6754d48c7466b92f8be432e6714e9a9c5a8257472ed2",
  "8bf7448c3e201f20f336788b803c54fd29be103afaf2ffa04b22dc5bd2bfe1f0",
  "fcc558efee039816cf5fa1c79ddb658cbe7db1e216b7ad67b1d95cf71ca8a6e6",
  "bab1c983e072476ac785e1f21c6b705002103a1a4f4c0cec617822884f76eb67",
]);

function eligible(request, response) {
  const url = new URL(request.url);
  const type = response.headers.get("content-type") || "";
  const charset = type.match(/;\s*charset\s*=\s*"?([^";\s]+)/i)?.[1];
  const length = response.headers.get("content-length");
  return url.protocol === "https:" && HOSTS.has(url.hostname)
    && request.method === "GET" && !request.headers.has("range")
    && !request.headers.has("authorization")
    && (request.headers.get("sec-fetch-dest") === "document"
      || /(?:^|,|\s)text\/html(?:[,;\s]|$)/i.test(request.headers.get("accept") || ""))
    && !url.pathname.startsWith("/.well-known/")
    && !url.pathname.startsWith("/assets/")
    && !url.pathname.startsWith("/api/")
    && response.status === 200 && response.body !== null
    && /^text\/html(?:\s*;|$)/i.test(type)
    && (!charset || /^utf-?8$/i.test(charset))
    && !response.headers.has("content-disposition")
    && (length === null || (/^\d+$/.test(length) && Number(length) <= MAX_HTML_BYTES));
}

// The unmodified response remains available if the shell is too large, unknown,
// or cannot be parsed. Do not await cancellation of one branch of a tee while
// the original branch is waiting to be returned; attach it to request lifetime.
async function boundedClone(response, ctx) {
  const reader = response.clone().body.getReader();
  const chunks = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_HTML_BYTES) {
        ctx.waitUntil(reader.cancel().catch(() => {}));
        return null;
      }
      chunks.push(value);
    }
    const bytes = new Uint8Array(size);
    let position = 0;
    for (const chunk of chunks) { bytes.set(chunk, position); position += chunk.byteLength; }
    return bytes;
  } finally {
    reader.releaseLock();
  }
}

const encoder = new TextEncoder();
async function digest(source) {
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", encoder.encode(source)));
  return Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
}
function htmlResponse(bytes) {
  return new Response(bytes, { headers: { "Content-Type": "text/html; charset=utf-8" } });
}

// Exported for offline runtime qualification. Never logs request URLs, headers,
// cookies, response bodies, or any patient/student/account data.
export async function filterResponse(request, response, ctx) {
  if (!eligible(request, response)) return response;
  try {
    const bytes = await boundedClone(response, ctx);
    if (!bytes) return response;
    const html = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    // Do not touch non-SPA documents or a shell without the existing backup CSP.
    if (!html.includes("verifyd-production-script-policy")
        || !html.includes("script-src-elem 'self' https: blob:")
        || !html.includes("__verifydActiveManifestHref")) return response;
    const scripts = [];
    let hasRoot = false;
    // HTMLRewriter is a real HTML parser. Accumulate all raw script text chunks;
    // never rely on a regex matching a marker in arbitrary HTML.
    const inspected = new HTMLRewriter()
      .on("body #root", { element() { hasRoot = true; } })
      .on(SCRIPT_SELECTOR, {
        element() { scripts.push(""); },
        text(chunk) { scripts[scripts.length - 1] += chunk.text; }
      })
      .transform(htmlResponse(bytes));
    await inspected.arrayBuffer();
    if (!hasRoot) return response;
    const removals = new Set();
    const seen = new Set();
    for (let i = 0; i < scripts.length; i++) {
      const hash = await digest(scripts[i]);
      if (!HASHES.has(hash)) continue;
      if (seen.has(hash)) return response; // duplicate makes identification ambiguous
      seen.add(hash);
      removals.add(i);
    }
    if (seen.size !== HASHES.size) return response; // all-or-nothing, preserve unknown releases
    let i = 0;
    let removed = 0;
    const sanitized = new HTMLRewriter().on(SCRIPT_SELECTOR, {
      element(element) {
        if (removals.has(i++)) { element.remove(); removed++; }
      }
    }).transform(htmlResponse(bytes));
    const output = await sanitized.arrayBuffer();
    if (removed !== HASHES.size || output.byteLength >= bytes.byteLength) return response;
    const headers = new Headers(response.headers);
    // Body changed; validators, encoding/length and old shared-cache policy are no longer valid.
    for (const name of ["content-length", "content-encoding", "etag", "last-modified",
      "content-md5", "digest", "content-digest", "repr-digest", "accept-ranges",
      "content-range", "transfer-encoding"]) headers.delete(name);
    headers.set("cache-control", "private, no-store");
    headers.set("cdn-cache-control", "no-store");
    headers.set("cloudflare-cdn-cache-control", "no-store");
    headers.set("x-verifyd-diagnostic-filter", "filtered");
    const result = new Response(output, { status: 200, statusText: response.statusText, headers });
    // Release unused original stream only now, after all checks and construction succeeded.
    ctx.waitUntil(response.body.cancel().catch(() => {}));
    return result;
  } catch {
    // Preserve origin behavior and CSP if the independent filter cannot qualify a response.
    return response;
  }
}

// Only bind via an approved route to an already configured Hostinger origin.
// The original Request is forwarded unchanged; no alternate origin or arbitrary user URL.
export default {
  async fetch(request, env, ctx) {
    if (!HOSTS.has(new URL(request.url).hostname)) return new Response("Not found", { status: 404 });
    return filterResponse(request, await fetch(request), ctx);
  }
};
