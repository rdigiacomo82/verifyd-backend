"""Privacy-minimized, client-reported audio transport diagnostics.
No audio, SDP, ICE, IPs, or tokens. Not proof of physical playback.
"""
import re

def valid_call_id(value):
    return isinstance(value,str) and re.fullmatch(r"tvcall_[a-f0-9]{32}",value) is not None

def parse_report(message):
    if not isinstance(message,dict) or not valid_call_id(message.get("call_id")):
        return None
    stage=message.get("stage")
    if stage not in ("connected","sample","manual","track","blocked"):
        return None
    connection=message.get("connection")
    if connection not in ("new","connecting","connected","disconnected","failed","closed","unknown"):
        return None
    playback=message.get("playback")
    if playback not in ("playing","paused","missing","blocked"):
        return None
    fields=[]
    for name in ("inbound_packets","outbound_packets","inbound_bytes","outbound_bytes"):
        value=message.get(name)
        if type(value) is not int or not 0<=value<=2147483647:
            return None
        fields.append(f"{name}={value}")
    for name in ("remote_track","track_muted","local_track_enabled","remote_energy"):
        value=message.get(name)
        if type(value) is not bool:
            return None
        fields.append(f"{name}={str(value).lower()}")
    return message["call_id"]," ".join([f"stage={stage}",f"connection={connection}",f"playback={playback}",*fields])
