import {strict as assert} from 'node:assert'
import {test} from 'node:test'
import {search} from './search.mjs'
import {appForPath,resolveApp,names} from './routes.mjs'
import {library} from './knowledge.mjs'

test('every routed app has curated instructions and matches its questions',()=>{
  assert.deepEqual(Object.keys(names).sort(), Object.keys(library).sort())
  for(const [app,topics] of Object.entries(library)){
    assert.ok(topics.length>=4)
    for(const topic of topics){
      assert.ok(topic.steps.length>=2)
      assert.equal(search(app,topic.title)[0],topic)
    }
  }
})
test('distinct media, conference, student and document contexts',()=>{
  for(const [path,expected] of Object.entries({
    '/circle':'circle','/voice':'circle','/Safety/district/setup':'safety','/Safety/student':'safety',
    '/classroom':'classroom','/voice/classroom':'classroom','/therapy/sign-in':'therapy','/apps/video':'video',
    '/upload':'video','/video':'group-video','/docs/certificate/abc':'docs','/trust-tools/trust-message':'trust-message',
    '/tools/ai-image-detector':'video','/trust-mail/simple':'trust-mail','/mail-shield':'mail-shield',
    '/lens':'lens','/trust-tools':'trust-tools','/trust-desk/intake':'trust-desk'
  })) assert.equal(appForPath(path),expected)
})
test('handle and unknown routes refuse even explicit app names',()=>{
  for(const pathname of ['/handle','/apps/handle','/apps/HANDLE/','/handle/a','/HANDLe','/voice/handle','/voice/%68andle','/%68andle','/apps/handle%2f','/admin','/','/foo','/voice/demo','/app-review/circle']){
    assert.equal(resolveApp({pathname,hostname:'vfvid.com'},'circle'),null)
  }
  assert.equal(resolveApp({pathname:'/voice',hostname:'vfvid.com'},'handle'),null)
  assert.equal(resolveApp({pathname:'/',hostname:'localhost'},'therapy'),'therapy')
})
test('ordinary questions receive scoped instructions',()=>{
  for(const [app,q,pattern] of [
    ['circle','reset my PIN',/distress/],['therapy','where do i find assignments',/assignments/],
    ['therapy','trouble hearing with microphone',/camera/],['therapy','how do I connect contacts',/contacts/],
    ['safety','student login',/student/],['safety','switch role',/dashboard/],
    ['safety','field trip audio',/trip/],['docs','how can I certify documents',/certify/],
    ['classroom','how to grade writing',/writing/],['circle','how do i log in',/sign in/],
    ['circle','add a friend',/Trust Circle/],['video','check a file hash',/SHA/],
  ]) assert.match(search(app,q)[0]?.title||'',pattern,q)
})
test('urgent and private queries receive local redirection',()=>{
  for(const app of Object.keys(names)){
    assert.match(search(app,'there is a fire')[0].title,/immediate/)
    assert.match(search(app,'my code is 111111')[0].title,/personal/)
    assert.match(search(app,'case@example.test')[0].title,/personal/)
    assert.deepEqual(search(app,'zzzzzzz'),[])
  }
})
