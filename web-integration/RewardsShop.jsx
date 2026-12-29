import React, {useEffect, useRef, useState} from "react";
import "./RewardsShop.css";

// Parent supplies its existing verified identity session and trusted API base.
// Never read/write credentials in local storage, URL parameters, logs or drafts.
const fmt = n => new Intl.NumberFormat().format(n);
const labels = {requested:"Pending review",approved:"Approved",fulfilled:"Fulfilled",cancelled:"Cancelled — points returned",declined:"Declined — points returned"};

export function RewardsShop({identityKey, token, apiBase = "https://verifyd-backend.onrender.com", profileOnly = false}) {
  // Remount on account changes. Forget every cart, receipt and request key.
  return <ShopSession key={identityKey || "signed-out"} {...{identityKey,token,apiBase,profileOnly}} />;
}
function ShopSession({identityKey,token,apiBase,profileOnly}) {
  const [catalog,setCatalog] = useState(null);
  const [account,setAccount] = useState(null);
  const [cart,setCart] = useState({});
  const [notice,setNotice] = useState("");
  const [loading,setLoading] = useState(false);
  const [sending,setSending] = useState(false);
  const [uncertain,setUncertain] = useState(false);
  const [error,setError] = useState("");
  const pending=useRef(null);
  const busy=useRef(false);
  const generation=useRef(0);
  const live=useRef(false);
  const transport=useRef(null);
  const root=apiBase.replace(/\/$/,"")+"/trust-voice/ranks/shop";
  async function api(path,options={},signal) {
    const response=await fetch(root+path,{...options,signal,cache:"no-store",credentials:"omit",
      headers:{"Authorization":"Bearer "+token,"Content-Type":"application/json",...(options.headers||{})}});
    if (!response.ok) {
      let detail;
      try { detail=(await response.json()).detail?.error; } catch {}
      const e=new Error(detail||"request_failed"); e.status=response.status; throw e;
    }
    return response.json();
  }
  async function refresh() {
    if(!identityKey||!token) return;
    const n=++generation.current;
    transport.current?.abort();
    const controller=new AbortController();transport.current=controller;
    setLoading(true);setError("");
    try {
      const [data,me]=await Promise.all([profileOnly?Promise.resolve(null):api("/catalog",{},controller.signal),api("/me",{},controller.signal)]);
      if(live.current&&generation.current===n){setCatalog(data);setAccount(me);}
    } catch(e) {
      if(live.current&&generation.current===n&&e.name!=="AbortError"){
        setAccount(null);setCatalog(null);
        setError([403,404].includes(e.status)?"The rewards shop is not available for your account yet.":"Could not load rewards. Try again without signing out.");
      }
    } finally {if(live.current&&generation.current===n)setLoading(false);}
  }
  useEffect(()=>{
    live.current=true;refresh();
    const onFocus=()=>{if(!busy.current)refresh();};
    window.addEventListener("focus",onFocus);
    return ()=>{live.current=false;generation.current++;transport.current?.abort();window.removeEventListener("focus",onFocus);};
  },[token,root,profileOnly]); // key resets on account switch
  const products=catalog?.products||[];
  const count=Object.values(cart).reduce((a,b)=>a+b,0);
  const total=products.reduce((a,p)=>a+p.points*(cart[p.sku]||0),0);
  const enough=account&&total<=account.balance.points_available;
  function change(sku,delta){
    if(busy.current||pending.current)return;
    setCart(old=>{const q=(old[sku]||0)+delta;const next={...old};
      if(q<=0)delete next[sku];else if(q<=3&&Object.values(old).reduce((a,b)=>a+b,0)+delta<=(catalog?.cart_max||5))next[sku]=q;
      return next;});
  }
  async function submit(){
    if(busy.current||(!pending.current&&(!count||!enough||!catalog)))return;
    if(!pending.current)pending.current={request_key:crypto.randomUUID(),items:Object.entries(cart).map(([sku,quantity])=>({sku,quantity}))};
    busy.current=true;setSending(true);setNotice("");setUncertain(false);
    const g=generation.current;
    try {
      const data=await api("/requests",{method:"POST",body:JSON.stringify(pending.current)});
      if(!live.current||generation.current!==g)return;
      setNotice("Request received. "+fmt(data.request.points)+" points reserved. No payment was charged.");
      setCart({});pending.current=null;
      setAccount(v=>v?{...v,balance:data.balance}:v);
      await refresh();
    } catch(e){
      if(!live.current||generation.current!==g)return;
      if(e.status===409||e.status===422){
        pending.current=null;
        setNotice(e.message==="insufficient_points"?"Not enough available points.":e.message==="product_unavailable"?"One or more items are no longer available.":"Request could not be accepted. Check your balance and try again.");
        await refresh();
      }else{
        // Keep exact key and cart. Retrying can only return existing receipt or create once.
        setUncertain(true);setNotice("Request confirmation is unavailable. Check request history, or retry the same request safely.");
      }
    }finally{busy.current=false;if(live.current)setSending(false);}
  }
  async function cancel(id){
    if(busy.current||pending.current)return;
    busy.current=true;setSending(true);const g=generation.current;
    try{await api("/requests/"+id+"/cancel",{method:"POST"});if(live.current&&generation.current===g){setNotice("Request cancelled. Reserved points returned.");await refresh();}}
    catch(e){if(live.current&&generation.current===g){setNotice("Could not confirm cancellation. Refresh request history before retrying.");await refresh();}}
    finally{busy.current=false;if(live.current)setSending(false);}
  }
  if(!identityKey||!token)return null;
  return <section className="vfr-shop" aria-label={profileOnly?"Your reward points":"VeriFYD Rewards Shop"}>
    {!profileOnly&&<><h2>Rewards Shop</h2><p>Trade earned activity points for school supplies, creative activities and games. Your lifetime trust rank stays the same.</p></>}
    {loading&&<p role="status">Loading rewards…</p>}
    {error&&<p role="status">{error} <button onClick={refresh}>Refresh</button></p>}
    {account&&<div className="vfr-balances" aria-label="Your private reward balance">{[
      ["Earned",account.balance.points_earned],["Used",account.balance.points_used],["Available",account.balance.points_available],
      ["Reserved",account.balance.points_reserved],["Fulfilled",account.balance.points_spent]
    ].map(([label,n])=><div key={label}><span>{label}</span><strong>{fmt(n)}</strong></div>)}</div>}
    {!profileOnly&&catalog&&<><div className="vfr-products">{products.map(p=><article key={p.sku}>
      {p.image?<img src={new URL(p.image,apiBase).href} alt={p.name} loading="lazy"/>:<div className="vfr-photo-pending">Product photo pending approval</div>}
      <small>{p.category} · {p.grades}</small><h3>{p.name}</h3><p>{p.description}</p><strong>{fmt(p.points)} points</strong>
      <button disabled={!p.available||count>=catalog.cart_max||sending||uncertain||(cart[p.sku]||0)>=3}
        onClick={()=>change(p.sku,1)}>{p.available?"Add to cart":"Not yet available"}</button>
    </article>)}</div><aside className="vfr-cart"><h3>Your cart ({count})</h3>
      {!count&&<p>Add something you’d like to request.</p>}
      {products.filter(p=>cart[p.sku]).map(p=><div className="vfr-line" key={p.sku}><span>{p.name} × {cart[p.sku]}</span>
        <button aria-label={"Remove one "+p.name} disabled={sending||uncertain} onClick={()=>change(p.sku,-1)}>−</button></div>)}
      <p><strong>{fmt(total)} points</strong>{account&&" · "+fmt(Math.max(0,account.balance.points_available-total))+" left if requested"}</p>
      <p>Requests reserve points immediately. Fulfillment is subject to stock and manual approval. No payment or shipping details are collected here.</p>
      <button disabled={sending||(!uncertain&&(!count||!enough||loading))} onClick={submit}>{uncertain?"Retry same request":sending?"Submitting…":"Submit purchase request"}</button>
      <p role="status" aria-live="polite">{notice}</p></aside></>}
    {!profileOnly&&account&&<><h3>My requests</h3>{!account.requests.length&&<p>No requests yet.</p>}
      {account.requests.map(r=><article className="vfr-request" key={r.request_id}><strong>{labels[r.status]||r.status}</strong>
      <p>{r.items.map(x=>x.quantity+" × "+x.name).join(" · ")} · {fmt(r.points)} points</p>
      {r.status==="requested"&&<button disabled={sending||uncertain} onClick={()=>cancel(r.request_id)}>Cancel request</button>}</article>)}
      <button disabled={loading||sending} onClick={refresh}>Refresh balance and requests</button></>}
  </section>;
}
