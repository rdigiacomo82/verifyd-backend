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
        nova.install(app,owner,lambda uid,private:dict(eligible_cards=self.cards),self.db)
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
        for values in [(4999,60,33),(5000,59,33),(5000,60,32)]:
            self.assertFalse(nova.coin_status(*values)['earned'])
        self.assertTrue(nova.coin_status(5000,60,33)['earned'])
        for side in ['front','back']:
            self.assertEqual(self.client.get('/coin/'+side+'.webp').headers['content-type'],'image/webp')

    def test_alert(self):
        import nova_alerts
        with patch.dict(os.environ,RESEND_API_KEY='test'),patch('httpx.post') as post:
            post.return_value.status_code=200
            post.return_value.json.return_value={'id':'receipt'}
            self.assertEqual(nova_alerts.notify('abc',dict(self.addr,request_id='abc')),'receipt')
            opts=post.call_args.kwargs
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
