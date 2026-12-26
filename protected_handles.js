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
  if(admin)headers['X-VeriFYD-Admin-Key']=el('key').value;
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
  el('panel').hidden=false;
  el('audit').textContent=data.audit.map(x=>'@'+x).join(', ')||'No matches';
  el('cases').replaceChildren();
  for(const item of data.cases){
    const article=document.createElement('article');
    const text=document.createElement('pre');
    text.textContent='@'+item.name+' · '+item.state+' · '+item.id+'\n'+item.email+'\n'+JSON.stringify(item.evidence,null,2);
    article.append(text);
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
}
function decision(action,target,msg){
  if(confirm(msg))run(async()=>{
    const result=await api('/decision',{action,target},true);
    await loadCases();return result.message;
  });
}
el('sendReview').onclick=()=>run(async()=>{
  await api('/review-code',{},true);
  return 'Check support@vfvid.com for a six-digit code.';
});
el('load').onclick=()=>run(async()=>{
  reviewSession=(await api('/review-session',{code:el('reviewCode').value},true)).token;
  el('reviewCode').value='';
  setTimeout(()=>location.reload(),600000);
  await loadCases();
});
el('lock').onclick=()=>location.reload();
el('protect').onclick=()=>{const name=el('reserve').value.trim().replace(/^@/,'').toLowerCase();decision('reserve',name,'Protect @'+name+'?')};
