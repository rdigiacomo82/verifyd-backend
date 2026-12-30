import {build} from 'esbuild';
import {chromium,webkit,devices} from 'playwright';
import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import assert from 'node:assert/strict';
const here=path.dirname(fileURLToPath(import.meta.url)),repo=path.dirname(here),dist=path.join(here,'.test-dist');
await mkdir(dist,{recursive:true});await build({entryPoints:[path.join(here,'browser-fixture.jsx')],bundle:true,outfile:path.join(dist,'fixture.js'),jsx:'automatic'});
await writeFile(path.join(dist,'index.html'),'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Fictional shop test</title><link rel="stylesheet" href="/fixture.css"><div id="root"></div><script type="module" src="/fixture.js"></script></html>');
const url='http://127.0.0.1:55579';const server=spawn('python',[path.join(repo,'tests/test_rewards_shop_browser_fixture.py')],{cwd:repo,stdio:'inherit'});
try{
 for(let i=0;i<80;i++){try{if((await fetch(url)).ok)break;}catch{}if(i===79)throw Error('Fixture not ready');await new Promise(r=>setTimeout(r,400));}
 async function check(browserType,options,name){const browser=await browserType.launch({headless:true});try{const page=await browser.newPage(options);page.on('pageerror',e=>console.error(e));await page.goto(url);const button=(name)=>page.getByRole('button',{name,exact:true});const balance=()=>page.getByLabel('Your private reward balance');const shop=()=>page.getByRole('heading',{name:'Rewards Shop',exact:true});const pick=async(label,v)=>page.getByLabel(label,{exact:true}).selectOption(v);
  await button('Shop').click();await shop().waitFor();await balance().getByText('500',{exact:true}).first().waitFor();
  const credits=page.getByRole('region',{name:'Daily reward credits'});
  await credits.getByText('5 Shop points pending',{exact:true}).waitFor();
  await credits.getByText(/up to 20 points per weekday/).waitFor();
  assert.ok(/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(await credits.locator('time').getAttribute('datetime')));
  const fillShipping=async()=>{await page.getByLabel('Recipient (adult)',{exact:true}).fill('Fictional Adult');await page.getByLabel('Street address',{exact:true}).fill('123 Demo Lane');await page.getByLabel('City',{exact:true}).fill('Example');await page.getByLabel('State',{exact:true}).selectOption('NY');await page.getByLabel('ZIP code',{exact:true}).fill('11700');};
  const pencil=page.getByRole('article').filter({has:page.getByRole('heading',{name:'Mini colored pencils',exact:true})});await pencil.getByRole('button',{name:'Add to cart'}).click();await fillShipping();await button('Submit purchase request').click();await page.getByText('Request received.',{exact:false}).waitFor();await balance().getByText('300',{exact:true}).last().waitFor();
  for(const app of ['Classroom','Circle','Therapy']){await pick('App',app);await button('Shop').click();await balance().getByText('300',{exact:true}).last().waitFor();}
  await button('Own profile').click();await balance().getByText('300',{exact:true}).last().waitFor();await button('Another profile').click();await balance().waitFor({state:'hidden'});
  await button('Shop').click();await button('Cancel request').click();await balance().getByText('500',{exact:true}).first().waitFor();
  await pick('Session','b');await button('Shop').waitFor({state:'hidden'});await balance().waitFor({state:'hidden'});
  await pick('Fictional identity','');await button('Shop').waitFor({state:'hidden'});await pick('Fictional identity','outsider');await button('Shop').waitFor({state:'hidden'});
  await pick('Fictional identity','a');await button('Shop').waitFor();await pick('App','Safety');await button('Shop').waitFor({state:'hidden'});await pick('App','Classroom');await button('Shop').waitFor();await page.getByLabel('Enable isolated UI').uncheck();await button('Shop').waitFor({state:'hidden'});await page.getByLabel('Enable isolated UI').check();await button('Shop').waitFor();
  await pick('Fictional identity','child');await button('Shop').click();await balance().getByText('300',{exact:true}).first().waitFor();assert.equal(await page.getByRole('heading',{name:'A5 pocket journal'}).count(),0);await pencil.getByRole('button',{name:'Add to cart'}).click();await button('Submit purchase request').click();await page.getByText('Awaiting guardian approval',{exact:true}).waitFor();
  await pick('Fictional identity','guardian');await button('Rewards approvals').click();await page.getByRole('heading',{name:'Rewards approvals'}).waitFor();await button('Approve request').click();await fillShipping();await button('Confirm').click();await button('Approve request').waitFor({state:'hidden'});
  await pick('Fictional identity','op');await button('Admin test').click();await page.getByRole('heading',{name:'VeriFYD Shop',exact:true}).waitFor();
  await button('View shipping address').click();await page.getByText('123 Demo Lane',{exact:false}).waitFor();await button('Hide shipping details').click();
  await pick('Fictional identity','guardian');await button('Rewards approvals').click();await button('Decline request').click();await button('Confirm').click();await button('Decline request').waitFor({state:'hidden'});await page.getByText('declined',{exact:true}).first().waitFor();await pick('Fictional identity','child');await button('Shop').click();await balance().getByText('300',{exact:true}).first().waitFor();
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),'horizontal overflow');console.log(name+': shared wallet, privacy, mismatch, eligibility, guardian and responsive layout passed');
 }finally{await browser.close();}}
 await check(chromium,{viewport:{width:1280,height:900}},'Desktop Chromium');
 await check(chromium,devices['Pixel 7'],'Android-sized Chromium');
 await check(webkit,devices['iPhone 13'],'iPhone-sized WebKit');
}finally{server.kill('SIGINT');}
