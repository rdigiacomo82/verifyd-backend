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
async function api(path,data,admin=false,signal){
  const headers={'Content-Type':'application/json'};
  if(admin && (!reviewSession || path==='/review-password')){
    headers[el('setup').checked?'X-VeriFYD-Admin-Key':'X-Review-Password']=el('key').value;
    if(path==='/review-password')headers['X-New-Review-Password']=el('newPass').value;
  }
  if(admin&&reviewSession)headers['X-Review-Session']=reviewSession;
  const res=await fetch(base+path,{method:data?'POST':'GET',headers,body:JSON.stringify(data),cache:'no-store',redirect:'error',signal});
  const out=await res.json();
  if(!res.ok){
    const error=Error(typeof out.detail==='string'?out.detail:out.detail?.message||'Check your information and permissions.');
    error.status=res.status;
    error.detail=out.detail;
    throw error;
  }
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
function setupApplication(){
  const send=el('code'), submit=el('submit'), receipt=el('receipt');
  const codeStatus=el('codeStatus'), submitStatus=el('submitStatus');
  const sendLabel=send.textContent, submitLabel=submit.textContent;
  const fields=Array.from(form.querySelectorAll('input, select, textarea'));
  const {handle,email,authorized,website}=form.elements;
  // The send button also has id="code", so form.elements.code is ambiguous.
  const otp=form.querySelector('input[name="code"]');
  const messages={
    handle:'Start with a letter and use 3–24 letters, numbers or underscores. The @ is optional.',
    email:'Enter a valid work email address, such as name@example.org.',
    organization:'Enter the legal name of the organization.',
    website:'Enter the official HTTPS website matching your work email, such as https://example.org.',
    representative:'Enter your full name.',
    role:'Enter your role at the organization.',
    phone:'Enter a business phone number.',
    jurisdiction:'Enter the country and jurisdiction.',
    evidence:'Describe your authority and provide supporting references.',
    authorized:'Confirm that you are 18 or older and authorized to represent this organization.',
    code:'Enter the six-digit code from your work email. Request a code if you need one.'
  };
  function feedback(node,text,kind=''){
    node.dataset.kind=kind;
    node.textContent=text;
  }
  function reveal(node){
    node.focus({preventScroll:true});
    node.scrollIntoView({block:'center'});
  }
  function clearError(field){
    el('error-'+field.name)?.remove();
    field.removeAttribute('aria-invalid');
    field.removeAttribute('aria-describedby');
  }
  function flag(field,message){
    clearError(field);
    const note=document.createElement('span');
    note.className='field-error';
    note.id='error-'+field.name;
    note.textContent=message;
    field.closest('label').after(note);
    field.setAttribute('aria-invalid','true');
    field.setAttribute('aria-describedby',note.id);
  }
  function validate(sending,status){
    handle.value=handle.value.trim();
    if(!sending){
      otp.value=otp.value.trim();
      // Allow a bare domain while keeping the HTTPS and domain checks on the server.
      if(website && /^[a-z0-9.-]+\.[a-z]{2,}(?:\/|$)/i.test(website.value)){
        website.value='https://'+website.value;
      }
    }
    const targets=sending?[handle,email]:fields;
    let first;
    for(const field of targets){
      clearError(field);
      const missing=field.required && !field.value.trim();
      const invalidEmail=field===email && !/^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$/i.test(email.value);
      const invalidSite=field.name==='website' && !/^https:\/\//i.test(field.value);
      if(missing || !field.validity.valid || invalidEmail || invalidSite){
        flag(field,messages[field.name] || field.validationMessage);
        first ||= field;
      }
    }
    if(!first)return true;
    feedback(status,sending?'Check the highlighted handle or work email.':'Please correct the highlighted fields and try again.','error');
    reveal(first);
    return false;
  }

  let busy=false, cooldownEmail='', retryAt=0, timer;
  function updateSend(){
    clearTimeout(timer);
    const seconds=Math.ceil((retryAt-Date.now())/1000);
    const resend=retryAt>0 && email.value.toLowerCase()===cooldownEmail;
    const waiting=seconds>0 && resend;
    send.disabled=busy || waiting;
    if(!busy)send.textContent=waiting?'Resend in '+seconds+'s':resend?'Resend work email code':sendLabel;
    if(waiting)timer=setTimeout(updateSend,1000);
  }
  function cooldown(){
    cooldownEmail=email.value.toLowerCase();
    retryAt=Date.now()+60000;
  }
  form.addEventListener('input',event=>{
    const field=event.target;
    clearError(field);
    if(!busy)feedback(submitStatus,'');
    if(field===email || field===handle){
      if(otp.value || codeStatus.dataset.kind==='success'){
        otp.value='';
        clearError(otp);
        feedback(codeStatus,'Use a code for the current handle and work email.');
      }else if(codeStatus.dataset.kind==='error'){
        feedback(codeStatus,'');
      }
      updateSend();
    }
  });

  async function perform(sending){
    if(busy || form.hidden || (sending && send.disabled))return;
    const button=sending?send:submit;
    const status=sending?codeStatus:submitStatus;
    if(sending)feedback(submitStatus,'');
    if(!validate(sending,status))return;
    const data=sending?{handle:handle.value,email:email.value,purpose}:
      {...Object.fromEntries(new FormData(form)),authorized:authorized.checked,purpose};
    const locked=sending?[handle,email,otp]:fields;
    busy=true;
    locked.forEach(field=>field.disabled=true);
    submit.disabled=send.disabled=true;
    button.setAttribute('aria-busy','true');
    button.textContent=sending?'Sending…':purpose==='activate'?'Activating…':'Submitting…';
    feedback(status,sending?'Sending your work email code…':purpose==='activate'?'Activating your handle…':'Submitting your application for review…');
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),30000);
    let focus;
    try{
      const out=await api(sending?'/code':'/submit',data,false,controller.signal);
      if(sending){
        if(out?.sent!==true)throw Error();
        cooldown();
        otp.value='';
        clearError(otp);
        feedback(status,'Code sent to '+email.value+'. Enter the six-digit code below within 10 minutes.','success');
        focus=otp;
      }else{
        if(typeof out?.message!=='string' || !out.message.trim())throw Error();
        const duplicate=out.message.includes('already open');
        const pending=out.message.includes('notice pending');
        feedback(receipt,out.message.replace('Contact support ','Contact support@vfvid.com '),duplicate || pending?'info':'success');
        receipt.hidden=false;
        form.reset();
        form.hidden=true;
        focus=receipt;
      }
    }catch(error){
      const detail=error.detail;
      let field, message=typeof detail==='string'?detail:detail?.message;
      if(Array.isArray(detail)){
        field=fields.find(f=>f.name===detail[0]?.loc?.at(-1));
        message=field && (messages[field.name] || 'Check this entry and try again.');
      }else if(message){
        if(/invalid or expired code/i.test(message)){
          field=otp;
          message='Invalid or expired code. Enter the latest six-digit code or request a new one.';
        }else if(/website/i.test(message)){
          field=website;
          if(/matching work email/i.test(message)){
            message='Use the official HTTPS website matching your work email domain ('+email.value.split('@')[1]+'), or change your work email and request a new code.';
          }
        }else if(/work address/i.test(message))field=email;
        else if(/handle/i.test(message))field=handle;
      }
      if(sending && (error.status===429 || error.status===503))cooldown();
      if(!message)message=sending?'We couldn’t confirm delivery. Check your inbox before requesting another code.':
        'We couldn’t confirm the result. Your entries are still here. Check with support@vfvid.com before trying again.';
      feedback(status,field && !sending?'Please correct the highlighted field and try again.':message,'error');
      if(field){
        flag(field,message);
        focus=field;
      }else{
        status.tabIndex=-1;
        focus=status;
      }
    }finally{
      clearTimeout(timeout);
      busy=false;
      locked.forEach(field=>field.disabled=false);
      button.removeAttribute('aria-busy');
      submit.disabled=false;
      submit.textContent=submitLabel;
      updateSend();
      if(focus)reveal(focus);
    }
  }
  send.onclick=()=>perform(true);
  form.onsubmit=event=>{event.preventDefault();perform(false)};
  // Validate inside the submit handler so invalid input always gets a persistent explanation.
  form.noValidate=true;
}
if(!params.has('review'))setupApplication();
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
