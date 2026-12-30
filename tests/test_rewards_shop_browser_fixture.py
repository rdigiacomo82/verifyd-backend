"""Loopback-only fixture for the three-layout React integration browser test.
Actual shop endpoints and disposable PostgreSQL; no production auth or data.
Never import this fixture in an application server.
"""
if __name__ != '__main__':
    raise RuntimeError('Standalone browser test fixture only')
import importlib.util, pathlib, sys
from fastapi.responses import FileResponse
import uvicorn
here=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('rewards_shop_browser_fixture',here/'test_rewards_shop_k12_pg.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
f.Tests.setUpClass()
try:
    t=f.Tests('test_k12_consent_redemption_isolation');t.setUp();t.enroll();t.consent();t.earn()
    with f.db() as conn:
        cur=conn.cursor()
        cur.execute("UPDATE verifyd_circle_rank_awards SET created_at=NOW()-INTERVAL '1 week' WHERE identity_id='a'")
        cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
            VALUES('a',20,'therapy:studio:fixture','challenge','studio:fixture:a')""")
        f.shop.credits.schedule(cur,'a','rank','therapy:studio:fixture',20)
        cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
            VALUES('a',5,'classroom:queued','challenge','classroom-review:queued:a')""")
        f.shop.credits.schedule(cur,'a','rank','classroom:queued',5)
    dist=here.parent/'web-integration'/'.test-dist'
    @f.app.get('/fixture.js')
    def js():return FileResponse(dist/'fixture.js',media_type='application/javascript')
    @f.app.get('/fixture.css')
    def css():return FileResponse(dist/'fixture.css',media_type='text/css')
    @f.app.get('/')
    def index():return FileResponse(dist/'index.html',media_type='text/html')
    uvicorn.run(f.app,host='127.0.0.1',port=55579,log_level='warning')
finally:f.Tests.tearDownClass()
