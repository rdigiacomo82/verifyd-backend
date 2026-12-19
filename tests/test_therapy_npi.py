import os
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
import importlib.util
import pathlib
import sys
import types
import unittest


def load_api():
    path = pathlib.Path(__file__).resolve().parents[1]/'trust_voice_therapy_professionals.py'
    spec = importlib.util.spec_from_file_location('registry_under_test',path)
    api = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name:api,'database':types.SimpleNamespace(get_db=None),
                                  'trust_voice_messages':types.SimpleNamespace(_identity_from_bearer=None)}):
        spec.loader.exec_module(api)
    return api


class RegistryTests(unittest.TestCase):
    def test_registry_check(self):
        api = load_api()
        app = FastAPI()
        app.include_router(api.router)
        client = TestClient(app)
        url = '/trust-voice/therapy-professionals/check-npi'
        inputs = dict(npi='0000000000',display_name=' Alex  Sample ')
        basic = dict(first_name='ALEX',last_name='Sample',middle_name='Lee',status='A')
        row = dict(number=inputs['npi'],enumeration_type='NPI-1',basic=basic)
        data = dict(result_count=1,results=[row])
        with patch.dict(os.environ, VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED='1'), \
             patch.object(api,'_identity_from_bearer') as identity, \
             patch.object(api,'_npi_window',[]), patch.object(httpx,'stream') as request:
            identity.return_value = {}
            assert client.post(url,json=inputs).status_code == 401
            identity.return_value = dict(status='active',id='sample')
            assert client.post(url,json=dict(inputs,extra='bad')).status_code == 422
            assert client.post(url,json=dict(inputs,npi='abcdefghij')).status_code == 422
            request.assert_not_called()
    
            def check(expected):
                request.return_value.__enter__.return_value = httpx.Response(200,json=data)
                result = client.post(url,json=inputs)
                assert result.headers['cache-control'] == 'no-store'
                assert result.json() == {'status':expected}
    
            check('match')
            assert request.call_args.kwargs['params'] == dict(version='2.1',number='0000000000')
            assert 'Sample' not in str(request.call_args)
            inputs['display_name']='Alex Lee Sample'
            check('match')
            inputs['display_name']='Alex Other Sample'
            check('different')
            basic['status']='D'
            check('inactive')
            row['enumeration_type']='NPI-2'
            check('organization')
            row['number']='1111111111'
            check('unavailable')
            data = dict(result_count=0, results=[])
            check('not_found')
            request.side_effect=httpx.ReadTimeout('error')
            assert client.post(url,json=inputs).json()=={'status':'unavailable'}
            api._npi_window *= 2
            assert client.post(url,json=inputs).status_code==429
