import unittest
from trust_voice_audio_diagnostics import parse_report,valid_call_id

class AudioDiagnosticsTests(unittest.TestCase):
    def sample(self):
        return dict(type="call_audio_diagnostic",call_id="tvcall_"+"a"*32,
          stage="sample",connection="connected",playback="playing",
          inbound_packets=20,outbound_packets=30,inbound_bytes=500,outbound_bytes=600,
          remote_track=True,track_muted=False,local_track_enabled=True,remote_energy=True)
    def test_valid_report(self):
        call,summary=parse_report(self.sample())
        self.assertTrue(valid_call_id(call))
        self.assertIn("inbound_packets=20",summary)
        self.assertIn("playback=playing",summary)
    def test_does_not_log_arbitrary_fields(self):
        report=self.sample()
        report.update(sdp="PRIVATE_SDP",token="SECRET_TOKEN",candidate="PRIVATE_ICE")
        self.assertNotIn("PRIVATE",parse_report(report)[1])
        self.assertNotIn("SECRET",parse_report(report)[1])
    def test_invalid_fields(self):
        for key,value in [("call_id","untrusted\nlog"),("stage","unknown"),("connection",{}),("playback",None),
            ("inbound_packets",-1),("outbound_bytes",2**31),("inbound_bytes",True),("remote_track",1),("remote_energy","true")]:
            report=self.sample();report[key]=value
            self.assertIsNone(parse_report(report),(key,value))
    def test_missing_fields(self):
        for key in ("call_id","stage","playback","remote_track","outbound_packets"):
            report=self.sample();del report[key]
            self.assertIsNone(parse_report(report))
