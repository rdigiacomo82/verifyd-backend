"""Local-only browser fixture; no app account, production endpoint or notification."""
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from functools import partial
import unittest
import os
from playwright.sync_api import sync_playwright

class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args): pass

class BrowserFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),partial(Quiet,directory=str(Path(__file__).parent)))
        Thread(target=cls.server.serve_forever,daemon=True).start()
        cls.p=sync_playwright().start()
        binary = os.environ.get("CHROMIUM_EXECUTABLE")
        cls.browser=cls.p.chromium.launch(executable_path=binary) if binary else cls.p.chromium.launch()
    @classmethod
    def tearDownClass(cls):
        cls.browser.close();cls.p.stop();cls.server.shutdown();cls.server.server_close()
    def setUp(self):
        self.page=self.browser.new_page(viewport={"width":390,"height":844})
        self.external=[]
        # Do not permit any remote network requests from the fixture.
        self.page.route("**/*",lambda route:route.continue_() if route.request.url.startswith(f"http://127.0.0.1:{self.server.server_port}/") else (self.external.append(route.request.url),route.abort()))
        self.page.goto(f"http://127.0.0.1:{self.server.server_port}/distress-sound-browser-fixture.html")
        self.page.wait_for_function("window.fixture && !document.querySelector('select').disabled")
    def tearDown(self):
        self.assertEqual(self.external,[])
        self.page.close()
    def state(self): return self.page.evaluate("fixture.state")
    def select(self,id): self.page.get_by_role("combobox").select_option(id)
    def preview(self): self.page.get_by_role("button",name="Test sound locally").click()
    def stop(self): self.page.get_by_role("button",name="Stop test").click()
    def save(self): self.page.get_by_role("button",name="Save school preference").click()
    def test_original_default_delegated_and_no_request(self):
        self.assertEqual(self.page.get_by_role("combobox").input_value(),"original")
        self.assertEqual(self.page.locator("option").count(),5)
        self.preview();self.page.wait_for_function("fixture.state.sounds.length===1")
        self.assertTrue(self.state()["sounds"][0]["original"])
        self.stop();self.assertEqual(len(self.state()["records"]),1)
    def test_four_distinct_local_patterns_no_network(self):
        expected={"double_pulse":2,"rising_sweep":1,"triple_pulse":3,"alternating_tone":4}
        for name,count in expected.items():
            self.page.evaluate("fixture.state.sounds=[]")
            self.select(name);self.preview()
            self.page.wait_for_function("fixture.state.sounds.length===%s"%count)
            self.stop()
            self.assertEqual(len(self.state()["sounds"]),count)
        self.assertEqual(len(self.state()["records"]),1)
    def test_selection_requires_explicit_save_and_persists(self):
        self.select("rising_sweep")
        self.assertEqual(self.state()["values"]["school-a"],"original")
        self.save();self.page.wait_for_function("fixture.state.values['school-a']==='rising_sweep'")
        self.assertEqual(self.state()["records"][-1]["body"],{"sound_id":"rising_sweep"})
        self.page.evaluate("fixture.mount()")
        self.assertEqual(self.page.get_by_role("combobox").input_value(),"rising_sweep")
    def test_nonprincipal_cannot_change(self):
        self.page.evaluate("fixture.mount({role:false})")
        self.assertTrue(self.page.get_by_role("combobox").is_disabled())
        self.assertTrue(self.page.get_by_role("button",name="Save school preference").is_disabled())
        self.assertTrue(self.page.get_by_role("button",name="Test sound locally").is_disabled())
        self.assertTrue(all(r["method"]=="GET" for r in self.state()["records"]))
    def test_school_change_stops_and_loads_separate_preference(self):
        self.select("double_pulse");self.preview();self.page.wait_for_function("fixture.state.sounds.length===2")
        self.page.evaluate("fixture.mount({school:'school-b'})")
        self.assertGreater(self.state()["stops"],0)
        self.assertEqual(self.page.get_by_role("combobox").input_value(),"triple_pulse")
        self.assertIn("/school-b/",self.state()["records"][-1]["path"])
        self.assertEqual(self.state()["values"]["school-a"],"original")
    def test_failed_save_disables_retry(self):
        self.page.evaluate("fixture.state.failSave=true")
        self.select("double_pulse");self.save()
        self.page.get_by_text("Save not verified.",exact=False).wait_for()
        self.assertTrue(self.page.get_by_role("button",name="Save school preference").is_disabled())
        self.assertEqual(self.state()["values"]["school-a"],"original")
    def test_missing_original_is_not_synthesized(self):
        self.page.evaluate("fixture.mount({original:false})")
        self.assertTrue(self.page.get_by_role("button",name="Test sound locally").is_disabled())
        self.assertEqual(self.state()["sounds"],[])
    def test_missing_scope_fails_closed(self):
        self.page.evaluate("fixture.mount({school:'other-school'})")
        self.assertTrue(self.page.get_by_role("combobox").is_disabled())
        self.page.get_by_text("Settings unavailable.",exact=False).wait_for()
    def test_desktop_and_mobile_no_horizontal_overflow(self):
        for w,h in [(390,844),(1280,800)]:
            self.page.set_viewport_size({"width":w,"height":h})
            self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
    def test_unmount_removes_ui_and_stops_audio(self):
        self.select("alternating_tone");self.preview();self.page.wait_for_function("fixture.state.sounds.length===4")
        self.page.evaluate("fixture.destroy()")
        self.assertEqual(self.page.get_by_role("combobox").count(),0)
        self.assertGreater(self.state()["stops"],0)

if __name__=="__main__": unittest.main(verbosity=2)
