import React, {useState,useRef,useEffect,useCallback} from 'react';

const root='https://verifyd-backend.onrender.com/trust-voice';
const labels={handle:'Handle',safety:'Safety',classroom:'Classroom',therapy:'Therapy',circle:'Circle',shop:'Shop'};
const names={organizations:'Organization handles',schools:'School applications',administrators:'Administrator nominations',districts:'District applications',district_members:'District members',school_links:'School links',professionals:'Professional applications',teachers:'Teacher credentials',community:'Community moderation',rank_cards:'Rank cards',access:'Shop access',reservations:'Item requests'};
const reviewURL=root+'/organization?review=1';

async function request(path,headers,body,signal){
  const response=await fetch(root+path,{method:body?'POST':'GET',headers:body?{...headers,'Content-Type':'application/json'}:headers,
    body:body?JSON.stringify(body):undefined,signal,cache:'no-store',redirect:'error',credentials:'omit',referrerPolicy:'no-referrer'});
  const data=await response.json().catch(()=>null);
  if(!response.ok||!data){
    const error=new Error(typeof data?.detail==='string'?data.detail:'Request failed. Please try again.');
    error.status=response.status;
    throw error;
  }
  return data;
}

// Pass the verified in-memory dashboard key only while the owner is signed in.
export function useAdminReviews(key){
  const [report,setReport]=useState(null);
  const [state,setState]=useState('loading');
  const [tick,bump]=useState(0);
  const refresh=useCallback(()=>bump(n=>n+1),[]);
  useEffect(()=>{setReport(null);setState('loading')},[key]);
  useEffect(()=>{
    if(!key)return;
    let disposed=false,controller,alarm;
    async function load(){
      if(document.hidden||controller||disposed)return;
      controller=new AbortController();
      alarm=setTimeout(()=>controller?.abort(),15000);
      setState('loading');
      try{
        const data=await request('/admin/pending-reviews',{'X-VeriFYD-Admin-Key':key},null,controller.signal);
        if(!data.counts||!data.queues||!Array.isArray(data.incomplete)||!Number.isInteger(data.total))throw Error();
        if(!disposed){setReport(data);setState('ready')}
      }catch{
        if(!disposed){setReport(null);setState('error')}
      }finally{clearTimeout(alarm);controller=null}
    }
    load();
    const interval=setInterval(load,60000);
    window.addEventListener('focus',load);
    document.addEventListener('visibilitychange',load);
    return ()=>{disposed=true;clearInterval(interval);clearTimeout(alarm);controller?.abort();
      window.removeEventListener('focus',load);document.removeEventListener('visibilitychange',load)};
  },[key,tick]);
  return {report:key?report:null,state,refresh};
}

export function PendingBadge({app,reviews}){
  const r=reviews.report;
  const count=app?r?.counts?.[app]:r?.total;
  const partial=app?r?.incomplete.includes(app):r?.incomplete.length;
  if(!Number.isInteger(count)||count<1)return null;
  return <span className="inline-flex min-w-[1.5rem] h-6 px-1.5 ml-1 items-center justify-center rounded-full bg-red-700 text-white text-xs font-bold tabular-nums"
    aria-label={(partial?'At least ':'')+count+' pending '+(labels[app]||'reviews')}>{count}{partial?'+':''}</span>
}

const btn='rounded-lg border border-slate-300 bg-white text-slate-900 px-3 py-2 font-medium hover:bg-slate-100 focus-visible:ring-2 focus-visible:ring-teal-700 disabled:opacity-50 active:translate-y-0.5';
const primary='rounded-lg bg-teal-800 text-white px-4 py-2.5 font-semibold hover:bg-teal-900 focus-visible:ring-2 focus-visible:ring-teal-600 disabled:opacity-60 active:translate-y-0.5';
const frame='rounded-xl border border-slate-200 bg-white text-slate-900 p-4 my-4 text-left';
export function ReviewSummary({reviews,onOpen}){
  const {report:r,state,refresh}=reviews;
  const apps=Object.keys(labels).filter(app=>r?.counts[app]>0);
  return <section className={frame} aria-label="Pending reviews">
    <div className="flex flex-wrap justify-between items-center gap-2">
      <h2 className="font-semibold text-lg">Pending reviews <PendingBadge reviews={reviews}/></h2>
      <button type="button" className={btn} onClick={refresh} disabled={state==='loading'}>{state==='loading'?'Checking…':'Refresh'}</button>
    </div>
    <div role="status" className="text-sm text-slate-600">
      {state==='error'?'Review counts unavailable. Try Refresh.':r?<>{!apps.length&&!r.incomplete.length?'No pending reviews. ':''}
        {r.incomplete.length>0?'Some counts unavailable for '+r.incomplete.map(a=>labels[a]).join(', ')+'. ':''}
        Updated {new Date(r.generated_at).toLocaleTimeString()}</>: 'Checking review queues…'}
    </div>
    {apps.length>0&&<div className="flex flex-wrap gap-2 mt-3">{apps.map(app=><button key={app} type="button" className={btn}
      onClick={()=>onOpen(app)}>{labels[app]} <PendingBadge app={app} reviews={reviews}/>
      <span className="block text-xs text-slate-600 mt-1">{Object.entries(r.queues[app]||{}).filter(([,n])=>n>0).map(([q,n])=>names[q]+' ('+n+')').join(' · ')}</span>
    </button>)}</div>}
  </section>
}

const evidence={organization:'Legal name',category:'Type',website:'Website',representative:'Representative',role:'Role',phone:'Business phone',jurisdiction:'Jurisdiction',registration:'Registration',evidence:'Supporting records'};
const actions={approve:'Approve',information:'Request more information',reject:'Reject'};
const input='block w-full mt-1 px-3 py-2 rounded-lg border border-slate-400 bg-white text-slate-900 text-base';
export function HandleReviews({reviews}){
  const [unlocked,unlock]=useState(false),[sent,setSent]=useState(false);
  const [items,setItems]=useState(null),[message,say]=useState(''),[busy,setBusy]=useState('');
  const [filter,setFilter]=useState('');
  const feedback=useRef(null),secret=useRef(null),code=useRef(null),session=useRef(''),current=useRef(null),expires=useRef(null);
  function stop(){
    current.current?.abort();current.current=null;clearTimeout(expires.current);
    const token=session.current;session.current='';
    if(token)request('/organization/review-lock',{'X-Review-Session':token},{}).catch(()=>{});
  }
  function lock(note){
    stop();setItems(null);setFilter('');unlock(false);setSent(false);setBusy('');say(note);
  }
  useEffect(()=>()=>stop(),[]);
  async function run(label,fn){
    if(current.current)return;
    const ctrl=new AbortController();current.current=ctrl;setBusy(label);say('');
    if(label==='Saving decision…')feedback.current?.scrollIntoView({block:'center'});
    const timeout=setTimeout(()=>ctrl.abort(),25000);
    try{await fn(ctrl.signal)}
    catch(error){
      if(current.current!==ctrl)return;
      if(session.current && error.status===401)lock('Review session expired. Sign in again.');
      else if(!session.current)say(error.status?error.message:'Could not confirm sign-in. Check your inbox and try again.');
      else {
        if(label==='Saving decision…'){setItems(null);reviews.refresh()}
        say(error.status?error.message+' Refresh the queue.':'Result unconfirmed. Refresh the queue before retrying.');
      }
    }finally{clearTimeout(timeout);if(current.current===ctrl){current.current=null;setBusy('')}}
  }
  function api(path,body,signal){
    return request('/organization/'+path,session.current?{'X-Review-Session':session.current}:{'X-Review-Password':secret.current.value},body,signal);
  }
  async function load(signal){
    const data=await api('cases',null,signal);
    if(signal.aborted)return;
    setItems(data.cases.filter(item=>item.state==='pending'));
    reviews.refresh();
  }
  function signIn(event){
    event.preventDefault();
    if(!sent){
      run('Sending…',async signal=>{
        const result=await api('review-code',{},signal);
        if(signal.aborted)return;
        if(result.sent!==true)throw Error();
        setSent(true);say('Review code sent to support@vfvid.com. It expires in 10 minutes.');
      });
    }else{
      run('Opening…',async signal=>{
        const result=await api('review-session',{code:code.current.value.trim()},signal);
        if(signal.aborted)return;
        if(!result.token)throw Error();
        session.current=result.token;secret.current.value='';code.current.value='';
        expires.current=setTimeout(()=>lock('Review session expired. Sign in again.'),600000);
        unlock(true);await load(signal);
      });
    }
  }
  function decide(action,item){
    if(!window.confirm(actions[action]+' for @'+item.name+' ('+item.email+')?'))return;
    run('Saving decision…',async signal=>{
      const result=await api('decision',{action,target:item.id},signal);
      if(signal.aborted)return;
      if(!result.message)throw Error();
      setItems(prev=>prev.filter(i=>i.id!==item.id));
      say(result.message);reviews.refresh();
    });
  }
  const shown=items?.filter(i=>[i.name,i.email,i.id].some(v=>v.toLowerCase().includes(filter.trim().replace(/^@/,'').toLowerCase())));
  return <section className={frame} aria-label="Organization handle approvals">
    <h2 className="font-semibold text-xl">Organization handle approvals <PendingBadge reviews={reviews} app="handle"/></h2>
    <p className="text-sm my-2">Verify the organization and the representative’s authority independently before approval.</p>
    {!unlocked?<form onSubmit={signIn} className="space-y-3 max-w-md">
      <label className="block">Reviewer password<input ref={secret} type="password" autoComplete="current-password" required className={input} disabled={!!busy}/></label>
      {sent&&<label className="block">Six-digit review code<input ref={code} inputMode="numeric" pattern="[0-9]{6}" autoComplete="one-time-code" required className={input} disabled={!!busy}/></label>}
      <button className={primary} disabled={!!busy} type="submit">{busy||(sent?'Open review queue':'Send code to support@vfvid.com')}</button>
      {sent&&<button type="button" disabled={!!busy} className={btn} onClick={()=>{setSent(false);say('Request a new code after one minute.')}}>Start over</button>}
    </form>:<div className="flex gap-2 flex-wrap items-center">
      <button className={btn} type="button" disabled={!!busy} onClick={()=>run('Refreshing…',load)}>Refresh queue</button>
      <button className={btn} type="button" onClick={()=>lock('Review queue locked.')}>Lock</button>
    </div>}
    <p ref={feedback} className="my-2 font-medium break-words" role="status">{busy||message}</p>
    {unlocked&&items&&<>
      <label className="block">Find a pending request<input className={input} type="search" placeholder="Handle, email or case number" value={filter} onChange={e=>setFilter(e.target.value)}/></label>
      {!shown.length&&<p className="my-3">{items.length?'No matching requests.':'No pending organization handles.'}</p>}
      {shown.map(item=><article key={item.id} className="border-t border-slate-300 py-4 mt-3 [overflow-wrap:anywhere]">
        <h3 className="font-bold text-lg">@{item.name}</h3><p>{item.email}</p><p className="text-sm text-slate-600">Case {item.id}</p>
        <dl className="my-3">{Object.entries(evidence).map(([key,label])=>item.evidence?.[key]?<div key={key} className="mb-2">
          <dt className="font-semibold">{label}</dt><dd className="whitespace-pre-wrap">{item.evidence[key]}</dd></div>:null)}</dl>
        <div className="flex flex-wrap gap-2">{Object.entries(actions).map(([action,title])=>
          <button type="button" key={action} className={action==='approve'?primary:btn} disabled={!!busy} onClick={()=>decide(action,item)}>{title}</button>)}</div>
      </article>)}
    </>}
    <a className="block mt-3 text-teal-800 underline" href={reviewURL} target="_blank" rel="noopener noreferrer">Full reviewer tools and password setup</a>
  </section>
}
