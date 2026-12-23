import {library} from './knowledge.mjs'

const stop=new Set('a are am and at can do does did for from get have how hey i in is it me my of on or please the this to use verifyd was were what when where which who why will with would you your about help find need want'.split(' '))
function words(text) {
  return [...new Set((text.toLowerCase().replace(/log(?:ged)?\s*in/g,'login').match(/[a-z0-9]+/g)||[]).filter(t=>t.length>1&&!stop.has(t)).map(t=>t.replace(/(.{3,})s$/,'$1')))]
}
export function search(app,question){
  const topics=library[app]
  const query=question.slice(0,300).trim()
  if (/\b(911|112|999|emergency|immediate danger|in danger|urgent help|fire|weapon|shoot\w*|gun|suicid\w*|overdose|self.?harm|kill\w*|hurt myself|help me now|can.t breathe)\b/i.test(query))
    return [{title:'For immediate danger',steps:['Contact local emergency services directly now. In the US, call 911. Follow your school or organization’s emergency plan where applicable.','VERA cannot see your location, send alerts or dispatch help. Do not wait here for a response.']}]
  if (/@|https?:|(?:\d[\s()-]*){6,}|\b(my (pin|password|code) is|date of birth|patient name|student name)\b/i.test(query))
    return [{title:'Ask without personal details',steps:['Leave out names, codes, addresses and private records. Ask about a feature or choose a topic below.']}]
  const terms=words(query)
  if (/vera/i.test(query)&&/call|listen|voice|confirm|cancel|speaker/i.test(query))terms.push('vera')
  if(/sign\s*in|log\s*in/i.test(query))terms.push('login')
  return topics.map(topic=>{
    const label=words(topic.title), tags=words(topic.phrases)
    let score=0
    for (const term of terms) {
      const frequency=topics.filter(other=>words(other.title+' '+other.phrases).includes(term)).length
      const weight=1+Math.log((1+topics.length)/(1+frequency))
      if(label.includes(term))score+=weight*1.4
      else if(tags.includes(term))score+=weight
      else if(term.length>=4&&[...tags,...label].some(t=>t.startsWith(term)))score+=weight*.44
    }
    return {topic,score}
  }).filter(v=>v.score>0).sort((a,b)=>b.score-a.score).map(v=>v.topic)
}
