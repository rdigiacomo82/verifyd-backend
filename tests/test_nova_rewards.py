import unittest
import json
import os
from unittest.mock import MagicMock, patch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from cryptography.fernet import Fernet
import nova_rewards as nova


class Rewards(unittest.TestCase):
    def setUp(self):
        app=FastAPI()
        self.db=MagicMock()
        self.cur=self.db.return_value.__enter__.return_value.cursor.return_value
        self.cur.fetchone.side_effect=[dict(request_id='r',status='requested'),dict(request_id='r')]
        self.cards=['NOVA']
        def owner(token):
            if token!='Bearer test':
                raise HTTPException(401)
            return dict(id='owner')
        nova.install(app,owner,lambda uid,private:dict(eligible_cards=self.cards,points=getattr(self,'points',0),nova_coin=dict(earned=getattr(self,'earned',False))),self.db)
        self.client=TestClient(app,headers={'authorization':'Bearer test'})
        self.addr=dict(recipient='Test Recipient',line1='Example Lane',city='Test City',
                       postal_code='00000',country='Example',adult_role='guardian',consent=True)
        self.path='/me/cards/1/mailing'
        env=patch.dict(os.environ,NOVA_MAIL_KEY=Fernet.generate_key().decode())
        env.start()
        self.addCleanup(env.stop)

    def test_permissions(self):
        self.assertEqual(self.client.post(self.path,json=self.addr,headers={'authorization':''}).status_code,401)
        self.cards.clear()
        self.assertEqual(self.client.post(self.path,json=self.addr).status_code,403)
        self.db.assert_not_called()

    def test_consent(self):
        for bad in [dict(consent=False),dict(adult_role='child'),dict(line1=' '),dict(identity_id='other')]:
            res=self.client.post(self.path,json={**self.addr,**bad})
            self.assertEqual(res.status_code,422)
            self.assertNotIn('Example Lane',res.text)
        self.db.assert_not_called()

    def test_encrypted(self):
        res=self.client.post(self.path,json=self.addr)
        self.assertEqual(res.status_code,202)
        self.assertNotIn('Example Lane',res.text)
        self.assertNotIn('Example Lane',str(self.cur.execute.call_args_list))
        sealed=self.cur.execute.call_args_list[-2].args[1][1]
        self.assertEqual(json.loads(nova.cipher().decrypt(sealed.encode()))['line1'],'Example Lane')

    def test_duplicate(self):
        self.cur.fetchone.side_effect=[dict(request_id='r',status='requested'),None]
        self.assertEqual(self.client.post(self.path,json=self.addr).status_code,409)

    def test_disabled(self):
        del os.environ['NOVA_MAIL_KEY']
        self.assertEqual(self.client.post(self.path,json=self.addr).status_code,503)

    def test_coin(self):
        for values in [(4999,60,33),(0,0,0)]:
            self.assertFalse(nova.coin_status(*values)['earned'])
        self.assertTrue(nova.coin_status(5000,0,0)['earned'])
        for side in ['front','back']:
            self.assertEqual(self.client.get('/coin/'+side+'.webp').headers['content-type'],'image/webp')

    def test_alert(self):
        import nova_alerts
        with patch.dict(os.environ,RESEND_API_KEY='test'),patch('httpx.post') as post:
            post.return_value.status_code=200
            post.return_value.json.return_value={'id':'receipt'}
            self.assertEqual(nova_alerts.notify('abc',dict(self.addr,request_id='abc')),'receipt')
            self.assertEqual(post.call_count,2)
            opts=post.call_args_list[0].kwargs
            alert=post.call_args_list[1].kwargs
            self.assertEqual(alert['headers']['Idempotency-Key'],'nova-alert/abc')
            self.assertEqual(alert['json']['to'],['rdigiacomo82@gmail.com'])
            self.assertEqual(alert['json']['subject'],opts['json']['subject'])
            for value in ('Example Lane','Test Recipient','Test City','00000'):
                self.assertNotIn(value,str(alert['json']))
            self.assertEqual(opts['json']['to'],['support@vfvid.com'])
            self.assertIn('Example Lane',opts['json']['text'])
            self.assertNotIn('Example Lane',opts['json']['subject'])
            self.assertEqual(opts['headers']['Idempotency-Key'],'nova-card/abc')
            post.return_value.status_code=503
            with self.assertRaises(RuntimeError):
                nova_alerts.notify('abc',dict(self.addr,request_id='abc'))

    def test_queue(self):
        import nova_alerts
        self.client.post(self.path,json=self.addr)
        self.assertIn('INSERT INTO verifyd_nova_alerts',self.cur.execute.call_args.args[0])
        token=self.cur.execute.call_args_list[-2].args[1][1]
        self.cur.fetchone.side_effect=[dict(request_id='r',sealed=token,attempts=0,expired=False)]*2
        with patch.object(nova_alerts,'notify',side_effect=[TimeoutError(),'accepted']):
            nova_alerts.process_one(self.db)
            self.assertIn('next_attempt=CASE',self.cur.execute.call_args.args[0])
            nova_alerts.process_one(self.db)
            self.assertEqual(self.cur.execute.call_args.args[1],('accepted','r'))

    def test_all_physical_cards(self):
        for level,card in enumerate(['NOVA','PIXEL','ECHO','SPARK','LUNA'],1):
            self.cards=[card]
            self.cur.fetchone.side_effect=[dict(request_id='r',status='requested'),dict(request_id='r')]
            res=self.client.post(f'/me/cards/{level}/mailing',json=self.addr)
            self.assertEqual(res.status_code,202)
            self.assertEqual(self.cur.execute.call_args_list[-3].args[1],('owner',level))
            token=self.cur.execute.call_args_list[-2].args[1][1]
            self.assertEqual(json.loads(nova.cipher().decrypt(token.encode()))['card'],card)
        for level in [0,1,6,999]:
            self.assertEqual(self.client.post(f'/me/cards/{level}/mailing',json=self.addr).status_code,403)

    def test_points_ladder(self):
        import importlib.util
        from pathlib import Path
        spec=importlib.util.spec_from_file_location('rank_fixture',Path(nova.__file__).with_name('trust_voice_ranks.py'))
        rank=importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules',database=MagicMock(),trust_voice_messages=MagicMock()):
            spec.loader.exec_module(rank)
        rank._schema=lambda: None
        rank.get_db=self.db
        for i,(threshold,name) in enumerate(zip([0,100,250,500,1000,2500,5000],
                ['Bronze','Silver','Gold','Platinum','Diamond','Elite','Nova Master'])):
            if threshold:
                self.assertEqual(rank.tier_for(threshold-1,999,999)['level'],i-1)
            self.assertEqual(rank.tier_for(threshold,0,0)['name'],name)
            self.cur.fetchone.side_effect=[{},dict(points=threshold,unique_count=0,game_count=0),dict(used=0)]
            result=rank._snapshot('owner',True)
            self.assertEqual(result['eligible_cards'],list(nova.CARDS.values())[:i])
            self.assertEqual(result['next_tier'],nova.RULES[i+1] if i<6 else None)
            self.assertEqual(result['nova_coin']['earned'],i==6)
        self.cur.fetchone.side_effect=[{},dict(points=155,unique_count=6,game_count=1),dict(used=0)]
        result=rank._snapshot('owner',True)
        self.assertEqual(result['tier']['name'],'Silver')
        self.assertEqual(result['eligible_cards'],['NOVA'])
        self.assertEqual(result['next_tier']['min_points']-result['points'],95)

    def test_coin_mailing(self):
        import nova_alerts
        path='/me/cards/6/mailing'
        self.earned=True
        self.points=4999
        self.assertEqual(self.client.post(path,json=self.addr).status_code,403)
        self.points=5000
        self.assertEqual(self.client.post(path,json=self.addr).status_code,202)
        token=self.cur.execute.call_args_list[-2].args[1][1]
        details=json.loads(nova.cipher().decrypt(token.encode()))
        self.assertEqual(details['card'],'NOVA_COIN')
        with patch.dict(os.environ,RESEND_API_KEY='test'),patch('httpx.post') as post:
            post.return_value.status_code=200
            post.return_value.json.return_value={'id':'receipt'}
            nova_alerts.notify('r',details)
            msg=post.call_args_list[0].kwargs['json']
            self.assertEqual(post.call_args_list[1].kwargs['json']['to'],['rdigiacomo82@gmail.com'])
            self.assertEqual(msg['to'],['support@vfvid.com'])
            self.assertIn('Nova Coin',msg['subject'])
            self.assertIn('serial',msg['text'])
        self.cur.fetchone.side_effect=[dict(request_id='r',status='mailed')]
        self.assertEqual(self.client.post(path,json=self.addr).status_code,409)
