import React,{useEffect,useState} from "react";
import {RewardsShop} from "./RewardsShop.jsx";
import {GuardianRewards} from "./GuardianRewards.jsx";

// Embed this boundary inside the EXISTING authenticated layout of each app.
// app is a host-controlled name, not a URL. No token storage, copying or new login.
const allowedApps=new Set(["Therapy","Classroom","Circle"]);
export function useRewardsAccess({app,identityKey,token,apiBase,enabled=false}) {
  const [result,setResult]=useState(null);
  const eligible=enabled&&allowedApps.has(app)&&!!identityKey&&!!token&&!!apiBase;
  useEffect(()=>{
    setResult(null);if(!eligible)return;
    const controller=new AbortController();let active=true;
    fetch(apiBase.replace(/\/$/,"")+"/trust-voice/ranks/shop/access",{
      headers:{Authorization:"Bearer "+token},cache:"no-store",credentials:"omit",signal:controller.signal
    }).then(r=>r.ok?r.json():null).then(data=>{
      if(active&&data?.identity_id===identityKey&&["participant","guardian"].includes(data.role))
        setResult({app,identityKey,token,apiBase,role:data.role});
    }).catch(()=>{});
    return ()=>{active=false;controller.abort();};
  },[eligible,app,identityKey,token,apiBase]);
  // Hide synchronously on sign-out, changed identity, changed token, origin or app.
  return eligible&&result?.app===app&&result.identityKey===identityKey&&result.token===token&&result.apiBase===apiBase?result.role:null;
}
export function RewardsTab({role,active,onSelect}) {
  return role?<button type="button" aria-current={active?"page":undefined} onClick={onSelect}>{role==="guardian"?"Rewards approvals":"Shop"}</button>:null;
}
export function RewardsPane({role,identityKey,token,apiBase,onOptOut}) {
  if(!role||!identityKey||!token)return null;
  return role==="guardian"?<GuardianRewards key={identityKey} {...{token,apiBase}}/>:<RewardsShop {...{identityKey,token,apiBase,onOptOut}}/>;
}
export function RewardsProfile({role,identityKey,token,apiBase,ownProfile}) {
  return role==="participant"&&ownProfile?<RewardsShop {...{identityKey,token,apiBase}} profileOnly/>:null;
}
