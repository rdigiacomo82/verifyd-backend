import React,{useEffect,useRef,useState} from "react";
import "./RewardsShop.css";
// Mount only inside the existing authenticated /admin shell after normal admin
// access checks. The backend additionally checks the explicit fulfillment role.
export function RewardsAdmin({token,identityKey,apiBase,enabled=false}) {
 const [access,setAccess]=useState(null);
 const eligible=enabled&&!!identityKey&&!!token&&!!apiBase;
 useEffect(()=>{setAccess(null);if(!eligible)return;let active=true;const c=new AbortController();fetch(apiBase.replace(/\/$/,"")+"/trust-voice/ranks/shop/operator/access",{headers:{Authorization:"Bearer "+token},cache:"no-store",credentials:"omit",signal:c.signal}).then(r=>r.ok?r.json():null).then(d=>{if(active&&d?.identity_id===identityKey&&d.role==="operator")setAccess({identityKey,token,apiBase});}).catch(()=>{});return()=>{active=false;c.abort();};},[eligible,identityKey,token,apiBase]);
 if(!eligible||access?.identityKey!==identityKey||access.token!==token||access.apiBase!==apiBase)return null;
 return <Orders key={identityKey} {...{token,apiBase}}/>;
}
function Orders({token,apiBase}) {
 const [status,setStatus]=useState("requested"),[orders,setOrders]=useState([]),[error,setError]=useState(""),[address,setAddress]=useState(null),[offset,setOffset]=useState(0),[loading,setLoading]=useState(false);
 const epoch=useRef(0),live=useRef(false),busy=useRef(false),transport=useRef(null);
 const base=apiBase.replace(/\/$/,"")+"/trust-voice/ranks/shop/operator";
 async function api(path,opts={},signal){const r=await fetch(base+path,{...opts,signal,cache:"no-store",credentials:"omit",headers:{Authorization:"Bearer "+token,"Content-Type":"application/json"}});if(!r.ok)throw Error("Access or request unavailable");return r.json();}
 async function refresh(){const g=++epoch.current;transport.current?.abort();const c=new AbortController();transport.current=c;setLoading(true);setAddress(null);setError("");setOrders([]);try{const d=await api("/requests?status="+status+"&limit=50&offset="+offset,{},c.signal);if(live.current&&g===epoch.current)setOrders(d.requests);}catch(e){if(live.current&&g===epoch.current&&e.name!=="AbortError")setError("Could not load shop orders. Verify fulfillment operator access.");}finally{if(live.current&&g===epoch.current)setLoading(false);}}
 useEffect(()=>{live.current=true;refresh();const clear=()=>{epoch.current++;transport.current?.abort();setAddress(null);setOrders([]);};const hide=()=>{if(document.hidden)clear();else if(!busy.current)refresh();};document.addEventListener("visibilitychange",hide);window.addEventListener("pagehide",clear);return()=>{live.current=false;epoch.current++;transport.current?.abort();document.removeEventListener("visibilitychange",hide);window.removeEventListener("pagehide",clear);};},[status,offset,token,base]);
 async function show(id){const g=++epoch.current;setAddress(null);setError("");try{const d=await api("/requests/"+id+"/shipping");if(live.current&&g===epoch.current)setAddress({id,...d.shipping});}catch{if(live.current&&g===epoch.current)setError("Delivery address is not available.");}}
 async function act(id,target){if(busy.current)return;busy.current=true;setAddress(null);setLoading(true);try{await api("/requests/"+id+(target==="alert"?"/alert":"/review"),{method:"POST",...(target!=="alert"?{body:JSON.stringify({status:target})}:{})});if(live.current)await refresh();}catch{if(live.current){await refresh();setError("Could not confirm the change. Check current status before attempting another action.");}}finally{busy.current=false;if(live.current)setLoading(false);}}
 return <section className="vfr-shop" aria-label="VeriFYD Shop administration"><h2>VeriFYD Shop</h2><p>Review orders, see authorized shipping details, and track fulfillment. Never ship without operator approval.</p>
 <label>Order status <select value={status} onChange={e=>{setStatus(e.target.value);setOffset(0);}}>{["requested","approved","fulfilled","declined","cancelled"].map(s=><option key={s}>{s}</option>)}</select></label>
 <button disabled={loading} onClick={refresh}>Refresh orders</button><p role="status">{error|| (loading?"Loading orders…":"")}</p>
 {orders.map(o=><article className="vfr-request" key={o.request_id}><h3>Order {o.request_id}</h3><p>{o.items.map(i=>i.quantity+" × "+i.name).join(" · ")} · {o.points} points</p><p>{o.status} · {o.guardian_approved?"Guardian approval satisfied or not required":"Awaiting guardian"} · Email: {o.alert_state}</p><p>Activity credits in 24 hours before request: {o.recent_awards} · Requests in that period: {o.recent_requests}</p>{(o.recent_awards>=12||o.recent_requests>=3)&&<p><strong>Review unusual activity before shipping.</strong> This is an indicator, not a finding of cheating.</p>}
 {o.shipping_ready&&<button onClick={()=>show(o.request_id)}>View shipping address</button>}
 {address?.id===o.request_id&&<div className="vfr-shipping"><strong>Protected delivery address</strong><p>{address.recipient}<br/>{address.address1}<br/>{address.address2&&<>{address.address2}<br/></>}{address.city}, {address.state} {address.postal_code}<br/>{address.country}</p><button onClick={()=>setAddress(null)}>Hide shipping details</button></div>}
 {o.alert_state==="pending"&&<button disabled={loading} onClick={()=>act(o.request_id,"alert")}>Dispatch pending email</button>}
 {o.alert_state==="uncertain"||o.alert_state==="sending"?<p>Check delivery status manually; do not resend an uncertain notification.</p>:null}
 {status==="requested"&&o.guardian_approved&&o.shipping_ready&&<button disabled={loading} onClick={()=>{if(window.confirm("Approve this order for manual fulfillment?"))act(o.request_id,"approved");}}>Approve</button>}
 {status==="approved"&&o.shipping_ready&&<button disabled={loading} onClick={()=>{if(window.confirm("Confirm you have actually shipped this order? Shipping details will be removed."))act(o.request_id,"fulfilled");}}>Mark shipped / fulfilled</button>}
 {["requested","approved"].includes(status)&&<button disabled={loading} onClick={()=>{if(window.confirm("Decline and return reserved points?"))act(o.request_id,"declined");}}>Decline</button>}</article>)}
 <button disabled={!offset||loading} onClick={()=>setOffset(Math.max(0,offset-50))}>Previous</button> <button disabled={orders.length<50||loading} onClick={()=>setOffset(offset+50)}>Next</button></section>;
}
