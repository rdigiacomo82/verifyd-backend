'use strict';
let reviewSession='';
const el=id=>document.getElementById(id);
const params=new URLSearchParams(location.search);
const base='/trust-voice/organization';
const purpose=params.has('activate')?'activate':'apply';
const form=el('application');
form.elements.handle.value=params.get('handle')||'';
if(purpose==='activate'){
  el('details').remove();
  el('title').textContent='Activate an approved handle';
  el('submit').textContent='Activate';
}
if(params.has('review')){
  el('applicant').hidden=true;
  el('review').hidden=false;
  el('title').textContent='Organization review';
}
async function api(path,data,admin=false){
  const headers={'Content-Type':'application/json'};
  if(admin && (!reviewSession || path==='/review-password')){
    headers[el('setup').checked?'X-VeriFYD-Admin-Key':'X-Review-Password']=el('key').value;
    if(path==='/review-password')headers['X-New-Review-Password']=el('newPass').value;
  }
  if(admin&&reviewSession)headers['X-Review-Session']=reviewSession;
  const res=await fetch(base+path,{method:data?'POST':'GET',headers,body:JSON.stringify(data),cache:'no-store',redirect:'error'});
  const out=await res.json();
  if(!res.ok)throw Error(typeof out.detail==='string'?out.detail:out.detail?.message||'Check your information and permissions.');
  return out;
}
async function run(fn){
  if(document.body.getAttribute('aria-busy')==='true')return;
  document.body.setAttribute('aria-busy','true');
  el('notice').textContent='Working…';
  try{el('notice').textContent=await fn()||''}
  catch(e){el('notice').textContent=e.message}
  finally{document.body.removeAttribute('aria-busy')}
}
el('code').onclick=()=>run(async()=>{
  const {handle,email}=form.elements;
  if(!handle.reportValidity()||!email.reportValidity())return;
  await api('/code',{handle:handle.value,email:email.value,purpose});
  return 'Check your work email. The code expires in ten minutes.';
});
form.onsubmit=e=>{e.preventDefault();run(async()=>{
  const data={...Object.fromEntries(new FormData(form)),authorized:form.elements.authorized.checked,purpose};
  const result=await api('/submit',data);
  form.reset();form.hidden=true;return result.message;
})};
async function loadCases(){
  const data=await api('/cases',undefined,true);
  el('login').hidden=true;
  el('panel').hidden=false;
  el('enroll').hidden=!el('setup').checked;
  if(!el('setup').checked)el('key').value='';
  el('summary').textContent=data.cases.filter(x=>x.state==='pending').length+' pending · '+data.cases.length+' total applications · '+data.total+' reserved names';
  el('feeds').textContent=data.feeds.map(x=>x.source+' — '+(x.updated?x.entries+' aliases checked on '+x.updated:'awaiting first successful import')).join(' · ')||'Awaiting imports';
  el('audit').textContent=data.audit.map(x=>'@'+x).join(', ')||'No matches';
  el('cases').replaceChildren();
  for(const item of data.cases){
    const article=document.createElement('article');
    article.dataset.state=item.state;
    article.dataset.search=[item.name,item.email,item.id].join(' ').toLowerCase();
    const add=(tag,value)=>{const node=document.createElement(tag);node.textContent=value;article.append(node)};
    add('h3','@'+item.name+' · '+item.state);
    add('p',item.email);
    add('small','Case '+item.id);
    for(const [key,label] of Object.entries({organization:'Organization',category:'Type',representative:'Applicant',role:'Role',website:'Website',phone:'Phone',jurisdiction:'Jurisdiction',registration:'Registration',evidence:'Supporting evidence'})){
      if(item.evidence[key])add('p',label+' — '+item.evidence[key]);
    }
    let actions=item.state==='pending'?['approve','reject','information']:['active','approved'].includes(item.state)?['revoke']:[];
    if(!item.notified&&item.state==='pending')actions.push('notify');
    for(const action of actions){
      const b=document.createElement('button');
      b.textContent=({approve:'Approve',reject:'Reject',information:'Request more information',revoke:'Revoke authorization',notify:'Resend missing notice'})[action];
      b.onclick=()=>decision(action,item.id,b.textContent+' for @'+item.name+' ('+item.email+')?');
      article.append(b);
    }
    if(item.id===params.get('review'))el('cases').prepend(article);else el('cases').append(article);
  }
  if(data.cases.some(x=>x.id===params.get('review')&&x.state!=='pending'))el('filter').value='';
  filterCases();
}
function filterCases(){
  const q=el('query').value.trim().replace(/^@/,'').toLowerCase();
  for(const row of el('cases').children)row.hidden=!!((el('filter').value&&el('filter').value!==row.dataset.state)||!row.dataset.search.includes(q));
}
el('query').oninput=el('filter').onchange=filterCases;
function decision(action,target,msg){
  if(confirm(msg))run(async()=>{
    const result=await api('/decision',{action,target},true);
    await loadCases();return result.message;
  });
}
el('sendReview').onclick=()=>run(async()=>{
  if(!el('key').reportValidity())return;
  await api('/review-code',{},true);
  el('second').hidden=false;
  el('reviewCode').focus();
  return 'Check support@vfvid.com for a six-digit code.';
});
el('load').onclick=()=>run(async()=>{
  reviewSession=(await api('/review-session',{code:el('reviewCode').value},true)).token;
  el('reviewCode').value='';
  setTimeout(()=>location.reload(),600000);
  await loadCases();
});
el('setup').onchange=()=>{
  el('key').value='';
  el('second').hidden=true;
  el('keyLabel').textContent=el('setup').checked?'Administrator key from Render (ADMIN_KEY)':'Reviewer password';
  el('key').autocomplete=el('setup').checked?'off':'current-password';
};
el('lock').onclick=async()=>{try{await api('/review-lock',{},true)}finally{location.reload()}};
el('savePass').onclick=()=>run(async()=>{
  if(el('newPass').value!==el('confirmPass').value)return 'Passwords do not match.';
  if(!/^[ -~]{16,256}$/.test(el('newPass').value))return 'Use 16–256 standard keyboard characters.';
  const out=await api('/review-password',{},true);
  alert(out.message);location.reload();
});
el('protect').onclick=()=>{const name=el('reserve').value.trim().replace(/^@/,'').toLowerCase();decision('reserve',name,'Protect @'+name+'?')};
