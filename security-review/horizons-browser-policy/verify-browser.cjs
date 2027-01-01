const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = __dirname;
const read = name => fs.readFileSync(path.join(root, name), 'utf8');
const diagnostics = JSON.parse(read('diagnostics.json'));
function build(shell){
  const app = '<script type="module" src="/assets/index-fixture.js"></script>';
  return shell.replace('<script type="module" src="/src/main.jsx"></script>', '')
              .replace('</head>', app + diagnostics.map(s=>'<script type="module">'+s+'</script>').join('\n')+'</head>');
}
const application = `
  window.__fixtureAppLoaded = true;
  document.getElementById('root').textContent = 'Application module loaded';
  const external = document.createElement('script');
  external.src = 'https://integration.example.invalid/sdk.js';
  document.head.appendChild(external);
  const blob = document.createElement('script');
  blob.src = URL.createObjectURL(new Blob(['window.__fixtureBlobLoaded = true;'], {type:'text/javascript'}));
  document.head.appendChild(blob);
  blob.onload = () => URL.revokeObjectURL(blob.src);
`;
async function check(browser, {host, route, file, shouldBlock, manifest}) {
  const context = await browser.newContext({serviceWorkers:'block'});
  try {
    const page = await context.newPage();
    const shell = build(read(file));
    // All page and subresource requests are intercepted. Nothing is sent to
    // vfvid.com, Hostinger, Google or a third-party integration.
    await page.route('**/*', async r => {
      const u = new URL(r.request().url());
      if(r.request().isNavigationRequest() && u.hostname===host) return r.fulfill({status:200,contentType:'text/html',body:shell});
      if(u.pathname==='/assets/index-fixture.js') return r.fulfill({status:200,contentType:'application/javascript',body:application});
      if(u.hostname==='news.google.com') return r.fulfill({status:200,contentType:'application/javascript',body:'window.__fixtureGoogleLoaded=true;'});
      if(u.hostname==='integration.example.invalid') return r.fulfill({status:200,contentType:'application/javascript',body:'window.__fixtureSdkLoaded=true;'});
      return r.fulfill({status:404,body:''});
    });
    await page.addInitScript(() => {
      window.__origFetch=window.fetch;
      window.__origError=console.error;
      window.__origWarn=console.warn;
      window.__policyViolations=[];
      document.addEventListener('securitypolicyviolation', e => window.__policyViolations.push({directive:e.effectiveDirective,uri:e.blockedURI}));
    });
    await page.goto('https://'+host+route,{waitUntil:'load'});
    await page.waitForFunction(()=>window.__fixtureAppLoaded && window.__fixtureGoogleLoaded && window.__fixtureSdkLoaded && window.__fixtureBlobLoaded, undefined, {timeout:5000});
    const result=await page.evaluate(()=>({
      policy:document.querySelector('#verifyd-production-script-policy')?.content??null,
      manifest:window.__verifydActiveManifestHref,
      fetchUnchanged:window.fetch===window.__origFetch,
      consoleUnchanged:console.error===window.__origError && console.warn===window.__origWarn,
      blockedInline:window.__policyViolations.filter(x=>x.directive==='script-src-elem' && x.uri==='inline').length,
      count:document.querySelectorAll('script[type=module]:not([src])').length,
      appLoaded:document.querySelector('#root').textContent==='Application module loaded',
      sdk:window.__fixtureSdkLoaded,
      blob:window.__fixtureBlobLoaded,
      google:window.__fixtureGoogleLoaded
    }));
    assert.equal(result.manifest,manifest);
    assert.equal(result.count,5,'Diagnostics must still be present in the fixture markup');
    assert.ok(result.appLoaded && result.sdk && result.blob && result.google);
    if(shouldBlock){
      assert.equal(result.policy,"script-src-elem 'self' https: blob:");
      assert.equal(result.blockedInline,5);
      assert.equal(result.fetchUnchanged,true);
      assert.equal(result.consoleUnchanged,true);
    } else{
      assert.equal(result.policy,null);
      assert.equal(result.blockedInline,0);
      assert.equal(result.fetchUnchanged,false);
      assert.equal(result.consoleUnchanged,false);
    }
    console.log('PASS',host+route, 'blocked='+result.blockedInline, 'manifest='+result.manifest, 'module, external SDK, blob script work');
    return result;
  } finally {await context.close()}
}
(async()=>{
 const browser=await chromium.launch({...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {}),headless:true});
 try {
   await check(browser,{host:'vfvid.com',route:'/',file:'original-index.html',shouldBlock:false,manifest:'/manifest.webmanifest'});
   const cases=[['/','/manifest.webmanifest'],['/upload','/manifest.webmanifest'],['/voice','/trust-voice.webmanifest'],['/safety','/school-safety.webmanifest'],['/docs','/manifest.webmanifest'],['/handle','/verifyd-handle.webmanifest'],['/classroom','/manifest.webmanifest'],['/therapy','/manifest.webmanifest'],['/trust-tools','/trust-tools-manifest.json']];
   for(const [route,manifest] of cases) await check(browser,{host:'vfvid.com',route,file:'candidate-index.html',shouldBlock:true,manifest});
   await check(browser,{host:'www.vfvid.com',route:'/safety',file:'candidate-index.html',shouldBlock:true,manifest:'/school-safety.webmanifest'});
   await check(browser,{host:'example.app-preview.com',route:'/',file:'candidate-index.html',shouldBlock:false,manifest:'/manifest.webmanifest'});
   console.log('12/12 isolated Chromium route/compatibility checks passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
