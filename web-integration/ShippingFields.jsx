import React from "react";
export const emptyShipping=()=>({recipient:"",address1:"",address2:"",city:"",state:"",postal_code:"",country:"US"});
const states="AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split(" ");
export function validShipping(s){return !!s&&s.recipient.trim().length>=2&&s.address1.trim().length>=3&&s.city.trim().length>=2&&states.includes(s.state)&&/^[0-9]{5}(-[0-9]{4})?$/.test(s.postal_code.trim());}
export function ShippingFields({value,onChange,disabled=false}) {
 const fields=[["recipient","Recipient (adult)","shipping name",100],["address1","Street address","shipping address-line1",120],["address2","Apartment or unit (optional)","shipping address-line2",120],["city","City","shipping address-level2",80],["postal_code","ZIP code","shipping postal-code",10]];
 const input=(k,label,auto,max)=> <label key={k}>{label}<input value={value[k]} onChange={e=>onChange({...value,[k]:e.target.value})} autoComplete={auto} maxLength={max} required={k!=="address2"}/></label>;
 return <fieldset className="vfr-shipping" disabled={disabled}><legend>Shipping details</legend>
 <p>U.S. pilot delivery only. Enter an adult recipient and their authorized delivery address. Only designated fulfillment staff can access it. No payment is collected.</p>
 {fields.slice(0,4).map(x=>input(...x))}
 <label>State<select aria-label="State" value={value.state} onChange={e=>onChange({...value,state:e.target.value})} autoComplete="shipping address-level1" required><option value="">Choose state</option>{states.map(s=><option key={s}>{s}</option>)}</select></label>
 {input(...fields[4])}<p>Country: United States</p></fieldset>;
}
