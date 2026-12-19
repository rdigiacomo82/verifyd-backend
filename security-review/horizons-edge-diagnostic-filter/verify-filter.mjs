import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const require = createRequire(resolve(process.env.EDGE_TEST_DEPS || ".", "package.json"));
const { Miniflare, convertV4MiniflareOptions } = await import(pathToFileURL(require.resolve("miniflare")).href);
const read = name => readFileSync(new URL(name, import.meta.url), "utf8");
const bodies = JSON.parse(read("./diagnostics.json"));
const shell = read("./fixture-index.html").replace(
  '<script type="module" src="/src/main.jsx"></script>', ""
);
const wrap = body => '<script type="module">' + body + '</script>';
const benign = wrap("window.__legitimateUnrecognizedModule = true;");
const externals = '<script type="module" src="/assets/index-fixture.js"></script>'
  + '<script type="application/ld+json">{"name":"VeriFYD fixture"}</script>' + benign;
const fixture = extras => shell.replace("</head>", externals + extras + "</head>");
const normal = fixture(bodies.map(wrap).join("\n"));
const expected = fixture("\n".repeat(bodies.length - 1));
const changed = fixture(bodies.map((b, i) => wrap(i === 0 ? b + "\n// changed version" : b)).join("\n"));
const duplicate = fixture([...bodies, bodies[0]].map(wrap).join("\n"));
const missing = fixture(bodies.slice(0, 4).map(wrap).join("\n"));
const noPolicy = normal.replaceAll("verifyd-production-script-policy", "test-only-absent");
const big = normal.replace("</body>", "x".repeat(270000) + "</body>");
const cases = {
  normal: { body:normal },
  changed: { body:changed },
  duplicate: { body:duplicate },
  missing: { body:missing },
  noPolicy: { body:noPolicy },
  big: { body:big, stream:true },
  json: { body:'{"ok":true}', type:"application/json" },
  download: { body:normal, disposition:'attachment; filename="file.html"' },
  nonutf: { body:normal, type:"text/html; charset=iso-8859-1" },
  redirect: { body:"redirect", status:302, location:"https://vfvid.com/new" },
  error: { body:"fallback HTML", status:503 },
  partial: { body:normal, status:206 },
};
const source = read("./worker.mjs");
const entryStart = source.lastIndexOf("export default {");
assert.ok(entryStart > 0);
const exactTail = 'export default {\n  async fetch(request, env, ctx) {\n    if (!HOSTS.has(new URL(request.url).hostname)) return new Response("Not found", { status: 404 });\n    return filterResponse(request, await fetch(request), ctx);\n  }\n};';
assert.equal(source.slice(entryStart).trim(), exactTail);
const driver = source.slice(0, entryStart) + `
const fixtures = ${JSON.stringify(cases)};
export default { async fetch(request, env, ctx) {
  const key = request.headers.get("x-test-fixture") || "normal";
  const c = fixtures[key];
  if (!c) return new Response("bad fixture", {status:500});
  const headers = new Headers({"content-type":c.type||"text/html; charset=utf-8",
    "cache-control":"public, s-maxage=604800", "etag":'"original-fixture"',
    "last-modified":"Fri, 18 Dec 2026 12:00:00 GMT",
    "x-test-preserved":"fixture", "content-security-policy":"base-uri 'self'"});
  headers.append("set-cookie","synthetic-one=test; Secure; HttpOnly");
  headers.append("set-cookie","synthetic-two=test; Secure; HttpOnly");
  if(c.disposition) headers.set("content-disposition",c.disposition);
  if(c.location) headers.set("location",c.location);
  const body = c.stream ? new ReadableStream({start(controller){
    const b=new TextEncoder().encode(c.body);
    for(let i=0;i<b.length;i+=16384)controller.enqueue(b.slice(i,i+16384));
    controller.close();
  }}) : c.body;
  const response = new Response(body,{status:c.status||200,headers});
  return filterResponse(request,response,ctx);
} };
`;
const mf = new Miniflare(await convertV4MiniflareOptions({ modules:true, script:driver, compatibilityDate:"2026-12-18" }));
let pass = 0;
async function run(name, options={}) {
  const key = options.key || "normal";
  const url = options.url || "https://vfvid.com/therapy";
  const headers = {"accept":"text/html", "x-test-fixture":key, ...options.headers};
  const response = await mf.dispatchFetch(url, {method:options.method||"GET",headers,redirect:"manual"});
  const body = await response.text();
  assert.equal(response.status,cases[key].status||200, name+": status");
  assert.equal(response.headers.get("x-test-preserved"),"fixture",name+": header");
  assert.equal(response.headers.get("content-security-policy"),"base-uri 'self'",name+": existing CSP");
  assert.ok(response.headers.getSetCookie().some(s=>s.startsWith("synthetic-one=")),name+": cookie one");
  assert.ok(response.headers.getSetCookie().some(s=>s.startsWith("synthetic-two=")),name+": cookie two");
  if(options.filter) {
    assert.equal(response.headers.get("x-verifyd-diagnostic-filter"),"filtered",name+": indicator");
    assert.equal(response.headers.get("cache-control"),"private, no-store",name+": no cache");
    assert.equal(response.headers.get("etag"),null,name+": stale validator");
    assert.equal(response.headers.get("last-modified"),null,name+": stale modified header");
    assert.equal(body,expected,name+": only the five exact script elements removed");
    assert.ok(body.includes("verifyd-production-script-policy"));
    assert.ok(body.includes("__verifydActiveManifestHref"));
    assert.ok(body.includes(benign));
  } else {
    assert.equal(response.headers.get("x-verifyd-diagnostic-filter"),null,name+": untouched indicator");
    assert.equal(response.headers.get("cache-control"),"public, s-maxage=604800",name+": untouched cache");
    assert.equal(response.headers.get("etag"),'"original-fixture"',name+": untouched header");
    assert.equal(body,cases[key].body,name+": exact pass-through");
  }
  console.log("PASS",name);
  pass++;
}
try {
  // All requests are handled by the fixture driver; no production origin is contacted.
  for (const route of ["/","/upload","/voice","/safety","/docs","/handle","/classroom","/therapy"])
    await run("exact removal "+route,{url:"https://vfvid.com"+route,filter:true});
  await run("www alias",{url:"https://www.vfvid.com/safety",filter:true});
  await run("changed diagnostic fingerprint",{key:"changed"});
  await run("duplicate diagnostic",{key:"duplicate"});
  await run("missing diagnostic",{key:"missing"});
  await run("missing existing CSP guard",{key:"noPolicy"});
  await run("oversized streamed HTML",{key:"big"});
  await run("JSON response",{key:"json"});
  await run("download response",{key:"download"});
  await run("non-UTF8 declared charset",{key:"nonutf"});
  await run("redirect",{key:"redirect"});
  await run("origin error",{key:"error"});
  await run("partial response",{key:"partial"});
  await run("preview origin",{url:"https://example.app-preview.com/"});
  await run("asset request",{url:"https://vfvid.com/assets/fixture"});
  await run("assetlinks route",{url:"https://vfvid.com/.well-known/assetlinks.json"});
  await run("API route",{url:"https://vfvid.com/api/fixture"});
  await run("range header",{headers:{range:"bytes=0-100"}});
  await run("authorized request",{headers:{authorization:"Bearer synthetic-test"}});
  await run("POST request",{method:"POST"});
  await run("non-document request",{headers:{accept:"application/json"}});
  console.log(pass+"/28 isolated Cloudflare-runtime tests passed");
  assert.equal(pass,28);
} finally { await mf.dispose(); }
