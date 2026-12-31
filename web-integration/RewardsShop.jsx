import React, {useEffect, useRef, useState} from "react";
import "./RewardsShop.css";
import {ShippingFields,emptyShipping,validShipping} from "./ShippingFields.jsx";

// Parent supplies its existing verified identity session and trusted API base.
// Never read/write credentials in local storage, URL parameters, logs or drafts.
const fmt = n => new Intl.NumberFormat().format(n);
const easternDay = new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",dateStyle:"medium"});
const creditDate = iso => new Intl.DateTimeFormat("en-US",{timeZone:"UTC",dateStyle:"medium"}).format(new Date(iso+"T00:00:00Z"));
const labels = {requested:"Pending review",approved:"Approved",fulfilled:"Fulfilled",cancelled:"Cancelled — points returned",declined:"Declined — points returned"};

export function RewardsShop({identityKey, token, apiBase = "https://verifyd-backend.onrender.com", profileOnly = false, onOptOut}) {
  // Remount on account changes. Forget every cart, receipt and request key.
  return <ShopSession key={identityKey || "signed-out"} {...{identityKey,token,apiBase,profileOnly,onOptOut}} />;
}
function ShopSession({identityKey,token,apiBase,profileOnly,onOptOut}) {
  const [catalog,setCatalog] = useState(null);
  const [account,setAccount] = useState(null);
  const [cart,setCart] = useState({});
  const [shipping,setShipping]=useState(emptyShipping);
  const [notice,setNotice] = useState("");
  const [loading,setLoading] = useState(false);
  const [sending,setSending] = useState(false);
  const [uncertain,setUncertain] = useState(false);
  const [confirmOptOut,setConfirmOptOut]=useState(false);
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
    // A foreground session can cross a credit date without a focus event.
    let day=easternDay.format(new Date());
    const timer=window.setInterval(()=>{
      if(document.hidden||busy.current)return;
      const current=easternDay.format(new Date());
      if(current!==day){day=current;refresh();}
    },60000);
    return ()=>{live.current=false;generation.current++;transport.current?.abort();window.removeEventListener("focus",onFocus);window.clearInterval(timer);};
  },[token,root,profileOnly]); // key resets on account switch
  const products=catalog?.products||[];
  const count=Object.values(cart).reduce((a,b)=>a+b,0);
  const champion=account?.champion || catalog?.champion;
  const premiumInCart=products.some(p=>p.premium&&cart[p.sku]);
  const canAdd=p=>p.available&&!sending&&!uncertain&&catalog.shipping_available&&count<catalog.cart_max&&
    (p.premium ? count===0 : !premiumInCart&&(cart[p.sku]||0)<3);
  const total=products.reduce((a,p)=>a+p.points*(cart[p.sku]||0),0);
  const enough=account&&total<=account.balance.points_available;
  function change(sku,delta){
    if(busy.current||pending.current)return;
    const product=products.find(p=>p.sku===sku);
    if(delta>0&&(!product||!canAdd(product)))return;
    setCart(old=>{const q=(old[sku]||0)+delta;const next={...old};
      const otherPremium=products.some(p=>p.premium&&old[p.sku]);
      const oldCount=Object.values(old).reduce((a,b)=>a+b,0);
      if(q<=0)delete next[sku];else if(q<=(product?.premium?1:3)&&oldCount+delta<=(catalog?.cart_max||5)&&
        (delta<0||(!product?.premium&&!otherPremium)||(product?.premium&&oldCount===0)))next[sku]=q;
      return next;});
  }
  const minor=!!catalog?.guardian_review_required;
  const shippingReady=minor||validShipping(shipping);
  async function submit(){
    if(busy.current||(!pending.current&&(!count||!enough||!catalog?.shipping_available||!shippingReady)))return;
    if(!pending.current)pending.current={request_key:crypto.randomUUID(),items:Object.entries(cart).map(([sku,quantity])=>({sku,quantity})),...(minor?{}:{shipping:{...shipping}})};
    busy.current=true;setSending(true);setNotice("");setUncertain(false);
    const g=generation.current;
    try {
      const data=await api("/requests",{method:"POST",body:JSON.stringify(pending.current)});
      if(!live.current||generation.current!==g)return;
      setNotice("Request received. "+fmt(data.request.points)+" points reserved. No payment was charged.");
      setCart({});setShipping(emptyShipping());pending.current=null;
      setAccount(v=>v?{...v,balance:data.balance}:v);
      await refresh();
    } catch(e){
      if(!live.current||generation.current!==g)return;
      if(e.status===409||e.status===422){
        pending.current=null;
        setNotice(e.message==="insufficient_points"?"Not enough available points.":e.message==="product_unavailable"?"One or more items are no longer available.":e.message==="champion_milestone_locked"?"The Champion milestone is not yet unlocked.":e.message==="manual_wallet_request_pending"?"A previous reward request is still reserved in your wallet. Resolve it before creating another checkout request.":e.message==="daily_request_limit"?"Daily request limit reached. Try again after 24 hours.":e.message==="one_champion_reward_per_request"?"Request a Champion game set on its own.":"Request could not be accepted. Check your balance and try again.");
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
  async function optOut(){
    if(busy.current||pending.current)return;busy.current=true;setSending(true);
    try{await api("/k12/opt-out",{method:"POST"});if(live.current){setAccount(null);setCatalog(null);setCart({});setShipping(emptyShipping());setNotice("Participation stopped. Unfulfilled requests were released.");onOptOut?.();}}
    catch{if(live.current){setNotice("Could not confirm withdrawal. Refresh before retrying.");await refresh();}}
    finally{busy.current=false;if(live.current)setSending(false);}
  }
  if(!identityKey||!token)return null;
  return <section className="vfr-shop" aria-label={profileOnly?"Your reward points":"VeriFYD Rewards Shop"}>
    {!profileOnly&&<><h2>Rewards Shop</h2><p>Trade available points for school supplies, creative activities and games. Spending points keeps your lifetime activity rank intact.</p></>}
    {loading&&<p role="status">Loading rewards…</p>}
    {error&&<p role="status">{error} <button onClick={refresh}>Refresh</button></p>}
    {account&&<div className="vfr-balances" aria-label="Your private reward balance">{[
      ["Credited",account.balance.points_earned],["Used",account.balance.points_used],["Available",account.balance.points_available],
      ["Reserved",account.balance.points_reserved],["Fulfilled",account.balance.points_spent]
    ].map(([label,n])=><div key={label}><span>{label}</span><strong>{fmt(n)}</strong></div>)}</div>}
    {account?.balance.daily_limit>0&&<section className="vfr-credit" aria-label="Daily reward credits">
      <strong>{fmt(account.balance.pending_points)} Shop points pending</strong>
      {account.balance.next_credit_date&&<span>Next Shop credit on <time dateTime={account.balance.next_credit_date}>{creditDate(account.balance.next_credit_date)}</time></span>}
      <span>VeriFYD credits up to {fmt(account.balance.daily_limit)} points per weekday across all apps and Shop bonuses. Extra points and weekend earnings carry over to the next weekdays, Eastern time.</span>
      <small>{fmt(account.balance.credited_today)} points credited today across VeriFYD. Only available points can be spent.</small>
    </section>}
    {account&&champion&&<section className="vfr-champion" aria-label="Champion reward progress">
      <h3>Champion · final reward tier</h3>
      <p>Choose a full PaddleZlam or Spikeball set when you reach all three milestones. Every new set requires another journey.</p>
      <div className="vfr-progress-list">{[
        ["Available reward points",account.balance.points_available,champion.points_required],
        ["Qualifying weeks",champion.qualifying_weeks,champion.qualifying_weeks_required],
        ["Stretch weeks",champion.stretch_weeks,champion.stretch_weeks_required]
      ].map(([label,value,goal])=><div key={label}><label>{label}: {fmt(Math.min(value,goal))} / {fmt(goal)}</label>
        <progress aria-label={label} value={Math.min(value,goal)} max={goal}/></div>)}</div>
      <p><strong>{!champion.enabled?"Program not active yet":champion.ready?"Milestone reached — check stock":champion.unlocked?"Milestone reached — save your points":"Keep building your progress"}</strong></p>
      <p>Each qualifying week adds {fmt(champion.weekly_bonus)} Shop points to the same daily schedule. Complete 2 verified assignments and 1 verified game, or 3 verified assignments. A stretch week requires 2 assignments and an Explorer/Expert game, or 4 assignments.</p>
      <p>Weeks count after they finish. Breaks do not reset progress. Shop bonuses do not change your Nova or identity rank.{champion.therapy_practice_pilot&&" Eligible nonclinical Therapy practice assignments reviewed in the restricted adult test program also count."}</p>
      <small>Shop bonuses · {fmt(account.balance.shop_bonus_points||0)} credited · {fmt(account.balance.shop_bonus_pending||0)} pending</small>
    </section>}
    {!profileOnly&&catalog&&<><div className="vfr-products">{products.map(p=><article key={p.sku} className={p.premium?"vfr-premium":undefined}>
      {p.image?<img src={new URL(p.image,apiBase).href} alt={p.name} loading="lazy"/>:<div className="vfr-photo-pending">Product photo pending approval</div>}
      <small>{p.category} · {p.grades}</small><h3>{p.name}</h3><p>{p.description}</p><strong>{fmt(p.points)} points</strong>
      <button disabled={!canAdd(p)}
        onClick={()=>change(p.sku,1)}>{p.available?"Add to cart":p.premium&&!champion?.ready?"Champion reward locked":"Not yet available"}</button>
    </article>)}</div><aside className="vfr-cart"><h3>Your cart ({count})</h3>
      {!count&&<p>Add something you’d like to request.</p>}
      {products.filter(p=>cart[p.sku]).map(p=><div className="vfr-line" key={p.sku}><span>{p.name} × {cart[p.sku]}</span>
        <button aria-label={"Remove one "+p.name} disabled={sending||uncertain} onClick={()=>change(p.sku,-1)}>−</button></div>)}
      <p><strong>{fmt(total)} points</strong>{account&&" · "+fmt(Math.max(0,account.balance.points_available-total))+" left if requested"}</p>
      <p>Requests reserve points immediately. Fulfillment is subject to stock and manual approval. No payment is collected.</p>
      {!catalog.shipping_available?<p>Shipping is not available yet.</p>:minor?<p>Your verified guardian will enter their shipping details and approve this request. Do not enter your own address.</p>:count>0&&<ShippingFields value={shipping} onChange={setShipping} disabled={sending||uncertain}/>}
      <button disabled={sending||(!uncertain&&(!count||!enough||loading||!catalog.shipping_available||!shippingReady))} onClick={submit}>{uncertain?"Retry same request":sending?"Submitting…":"Submit purchase request"}</button>
      <p role="status" aria-live="polite">{notice}</p></aside></>}
    {!profileOnly&&account&&<><h3>My requests</h3>{!account.requests.length&&<p>No requests yet.</p>}
      {account.requests.map(r=><article className="vfr-request" key={r.request_id}><strong>{r.guardian_approval_required&&r.status==="requested"?"Awaiting guardian approval":labels[r.status]||r.status}</strong>
      <p>{r.items.map(x=>x.quantity+" × "+x.name).join(" · ")} · {fmt(r.points)} points</p>
      {r.status==="requested"&&<button disabled={sending||uncertain} onClick={()=>cancel(r.request_id)}>Cancel request</button>}</article>)}
      <button disabled={loading||sending} onClick={refresh}>Refresh balance and requests</button>
      {account.guardian_review_required&&<div><p>This program is optional and does not affect your schooling, care or rank.</p>{confirmOptOut?<><p>Stop participation and release all unfulfilled requests?</p><button disabled={sending||uncertain} onClick={optOut}>Confirm withdrawal</button> <button onClick={()=>setConfirmOptOut(false)}>Keep participating</button></>:<button disabled={sending||uncertain} onClick={()=>setConfirmOptOut(true)}>Stop participating</button>}</div>}</>}
  </section>;
}
