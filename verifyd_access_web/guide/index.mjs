import {appForPath,resolveApp,names} from './routes.mjs'
import {library} from './knowledge.mjs'
import {search} from './search.mjs'
import cssText from './vera.css'

const localSheet = new URL('./vera.css',document.currentScript?.src || location.href).href
const element=(tag,text,attributes={})=>{
  const el=document.createElement(tag)
  if(text) el.textContent=text
  for(const [key,value] of Object.entries(attributes))el.setAttribute(key,value)
  return el
}
const button=(label,fn)=>{
  const b=element('button',label,{type:'button'})
  b.addEventListener('click',fn)
  return b
}
let current
function close(){
  current?.dispose()
}
function open(options={}){
  const {signal,onSupport}=options
  const app=resolveApp(location, options.app)
  if (!app||signal?.aborted||!document.body) return false
  window.dispatchEvent(new Event('verifyd:stop-listening'))
  if(current?.app===app){current.focus();return true}
  close()
  const path=location.pathname
  const trigger=document.activeElement
  const host=element('div',null,{'data-verifyd-help':app})
  const root=host.attachShadow({mode:'open'})
  const panel=element('section',null,{role:'dialog','aria-labelledby':'vera-name','aria-modal':'false'})
  const heading=element('header')
  const title=element('h2','Ask VERA',{id:'vera-name',tabindex:'-1'})
  title.append(element('br'),element('small',names[app]))
  const quit=button('Close',()=>dispose())
  heading.append(title,quit)
  const content=element('div')
  panel.append(heading,content)
  const notice=element('small','Ask about a feature. This guide works on your device. Leave out names, codes and private information.',{id:'notice'})
  if(app==='safety'||app==='circle')content.append(element('p','VERA cannot send alerts or contact emergency services.'))
  const form=element('form',null,{role:'search',autocomplete:'off'})
  const field=element('input',null,{placeholder:'Ask a question',type:'search',maxlength:'300',required:'',autocomplete:'off',spellcheck:'false','aria-label':'Ask about '+names[app],'aria-describedby':'notice'})
  const submit=element('button','Ask',{type:'submit'})
  form.append(field,submit)
  const results=element('article',null,{'aria-live':'polite','aria-atomic':'true'})
  const topics=element('nav',null,{'aria-label':'Help topics'})
  const footer=element('footer')
  content.append(notice,form,results,topics,footer)
  function contact(){
    footer.replaceChildren(element('a','Contact support',{href:'mailto:support@vfvid.com'}))
  }
  if(typeof onSupport==='function'){
    for(const [tab,label] of [['support','Contact support'],['track','Track case'],['guide','Site assistant']]){
      footer.append(button(label,()=>{
        if(location.pathname!==path)return dispose(false)
        try { onSupport(tab);dispose(false) }
        catch{ contact() }
      }))
    }
  } else contact()

  const all=library[app]
  function browse(list=all.slice(0,4),label='Common questions'){
    topics.replaceChildren(element('h3',label))
    for(const t of list)topics.append(button(t.title,()=>answer(t)))
    if(list!==all)topics.append(button('Browse all topics',()=>{
      results.replaceChildren()
      browse(all,'All topics')
      field.value=''
      content.scrollTop=0
      topics.querySelector('button')?.focus({preventScroll:true})
    }))
  }
  function answer(item,related=[]){
    field.value=''
    const head=element('h3',item?.title||'Try a feature name or choose a topic',{tabindex:'-1'})
    results.replaceChildren(head)
    if(item){
      const steps=element('ol')
      for(const step of item.steps)steps.append(element('li',step))
      results.append(steps)
    }else results.append(element('p','I couldn’t match that question in '+names[app]+'. You can also contact support below.'))
    if(related.length)browse(related.slice(0,2),'Related questions')
    else browse(all.filter(t=>t!==item).slice(0,3))
    content.scrollTop=0
    head.focus()
  }
  browse()
  form.addEventListener('submit',event=>{
    event.preventDefault()
    if(location.pathname!==path)return dispose(false)
    const [match,...related]=search(app,field.value)
    answer(match,related)
  })
  panel.addEventListener('keydown',event=>{
    if(event.key==='Escape'){event.preventDefault();event.stopPropagation();dispose()}
  })
  const leave=()=>dispose(false)
  function dispose(restore=true){
    if(current?.host!==host)return
    const focused=document.activeElement===host
    current=null
    field.value=''
    clearInterval(watch)
    window.removeEventListener('pagehide',leave)
    window.removeEventListener('popstate',leave)
    signal?.removeEventListener('abort',leave)
    host.remove()
    if(restore&&focused&&trigger?.isConnected)trigger.focus?.({preventScroll:true})
  }
  const focus=()=>title.focus({preventScroll:true})
  // React callers abort on route/unmount. This also covers host routers using pushState.
  const watch=setInterval(()=>{if(location.pathname!==path||!host.isConnected)leave()},250)
  current={host,app,dispose,focus,trigger}
  if(app==='docs'&&location.hostname==='localhost'){
    const sheet=element('link',null,{rel:'stylesheet',href:localSheet})
    sheet.onload=()=>{if(current?.host===host){root.append(panel);focus()}}
    sheet.onerror=()=>{if(current?.host===host){dispose();options.onError?.()}}
    root.append(sheet)
  }else root.append(element('style',cssText),panel)
  window.addEventListener('pagehide',leave)
  window.addEventListener('popstate',leave)
  signal?.addEventListener('abort',leave,{once:true})
  document.body.append(host)
  focus()
  return true
}

function mount(options={}){
  const {container,signal}=options
  if(!container?.append||!resolveApp(location,options.app)||signal?.aborted)return ()=>{}
  const b=button('Ask VERA',()=>open(options))
  b.setAttribute('aria-haspopup','dialog')
  container.append(b)
  function remove(){
    if(current?.trigger===b)close()
    b.remove()
    signal?.removeEventListener('abort',remove)
  }
  signal?.addEventListener('abort',remove,{once:true})
  return remove
}

window.VeriFYDHelper=Object.freeze({open,mount,close,appForPath,version:1})
