"""No live process, database, credentials or Apple requests."""
import os
import asyncio
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch, MagicMock
from fastapi import FastAPI, APIRouter
import circle_apple_schedule as jobs


class TestSchedule(unittest.TestCase):
    def test_defaults_and_shutdown_with_included_router(self):
        async def run():
            with patch.dict(os.environ, {}, clear=True), patch.object(jobs.threading,"Thread") as thread:
                app = FastAPI()
                app.include_router(APIRouter(lifespan=jobs.lifespan))
                async with app.router.lifespan_context(app):
                    thread.assert_not_called()
                os.environ[jobs.P+"RECONCILE_ENVIRONMENT"]="Sandbox"
                os.environ[jobs.P+"RECONCILE_MODE"]="check"
                async with app.router.lifespan_context(app):
                    thread.return_value.start.assert_called_once()
                    signal = thread.call_args.kwargs["args"][0]
                    self.assertFalse(signal.is_set())
                self.assertTrue(signal.is_set())
        asyncio.run(run())

    def test_invalid_environment_or_run_disabled(self):
        for env, run in (("Production","with spaces"),("LocalTesting","test"),("","test")):
            with patch.dict(os.environ,{jobs.P+"RECONCILE_ENVIRONMENT":env,
                                       jobs.P+"TEST_NOTIFICATION_RUN":run},clear=True):
                with self.assertRaises(ValueError):
                    jobs._settings()

    def test_one_shot_test_does_not_require_checkout_or_start_reconcile(self):
        app=MagicMock()
        with patch.object(jobs,"_reserve",side_effect=[True,False]),patch.object(jobs,"_invoke") as inv:
            for _ in range(2):
                jobs._tick(app,("Sandbox","off","synthetic"))
            inv.assert_called_once_with("circle_apple_probe",150,"--send-test")
            app._schema.assert_not_called()

    def test_does_not_run_production_while_held(self):
        app=MagicMock()
        app._verification_environments.return_value=("Sandbox",)
        with patch.object(jobs,"_reserve",return_value=True),patch.object(jobs,"_invoke") as inv:
            with self.assertRaises(ValueError):
                jobs._tick(app,("Production","apply",""))
            inv.assert_not_called()

    def test_subprocess_output_is_filtered(self):
        for body in ("private-token","circle_apple_probe Sandbox secret",
                     "circle_apple_reconcile Production check checked=2 written=0 failed=0"):
            with patch.object(jobs.subprocess,"run",return_value=Obj(stdout=body,returncode=0)), \
                 self.assertLogs(jobs.log,level="INFO") as output:
                jobs._invoke("circle_apple_reconcile",10)
                self.assertNotIn("secret",str(output.output))
                self.assertNotIn("private",str(output.output))
                self.assertIn("checked=2" if "checked=2" in body else "incomplete",str(output.output))
