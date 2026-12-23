"""Owner-only Nova fulfillment. Never return mailing information via HTTP."""
import json
import nova_alerts
import nova_coins
import os
import unicodedata
import uuid
from pathlib import Path
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse

# Canonical server ladder. The coin is a milestone, a separate physical reward at mailing level 6.
RULES = [
    dict(level=i, name=name, color=color, card=card, min_points=points,
         min_unique=0, min_games=0, reward=reward)
    for i,(name,color,card,points,reward) in enumerate([
        ("Bronze","#CD925E",None,0,"Digital recognition"),
        ("Silver","#CBD5E1","NOVA",100,"Nova Trust Card"),
        ("Gold","#FACC15","PIXEL",250,"Pixel Trust Card"),
        ("Platinum","#BAE6FD","ECHO",500,"Echo Trust Card"),
        ("Diamond","#67E8F9","SPARK",1000,"Spark Trust Card"),
        ("Elite","#F0ABFC","LUNA",2500,"Luna Trust Card"),
        ("Nova Master","#FDE68A",None,5000,"Nova Coin"),
    ])
]
CARDS = {r["level"]: r["card"] for r in RULES if r["card"]}
COIN = dict(min_points=RULES[-1]["min_points"], min_unique=0, min_games=0)


def coin_status(points, unique, games):
    return dict(COIN, earned=points >= COIN["min_points"])


def cipher():
    try:
        key = os.environ["NOVA_MAIL_KEY"]
        from cryptography.fernet import Fernet
        return Fernet(key.encode("ascii"))
    except (KeyError, ValueError, TypeError):
        return None


def migrate(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS verifyd_nova_mail (
            request_id TEXT PRIMARY KEY REFERENCES verifyd_circle_rank_card_requests(request_id)
                ON DELETE CASCADE,
            sealed TEXT NOT NULL,
            consented_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    cur.execute("""

        CREATE TABLE IF NOT EXISTS verifyd_nova_legacy (
            identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS verifyd_nova_migrations (version INTEGER PRIMARY KEY)
    """)
    nova_alerts.migrate(cur)
    nova_coins.migrate(cur)
    cur.execute("INSERT INTO verifyd_nova_migrations VALUES (1) ON CONFLICT DO NOTHING RETURNING version")
    if cur.fetchone():
        cur.execute("""
            INSERT INTO verifyd_nova_legacy(identity_id)
            SELECT identity_id FROM verifyd_circle_rank_awards GROUP BY identity_id
            HAVING SUM(points)>=150 AND COUNT(*)>=3 AND COUNT(*) FILTER(WHERE kind='game')>=2
            ON CONFLICT DO NOTHING
        """)


def validate(data):
    fields = {'recipient','line1','line2','city','region','postal_code','country'}
    if (not isinstance(data, dict) or data.keys() - fields - {'adult_role','consent'}
            or data.get('adult_role') not in ('self','guardian') or data.get('consent') is not True):
        raise ValueError
    result = {'adult_role': data['adult_role'], 'consent': True}
    for field in fields:
        value = data.get(field, '')
        if not isinstance(value, str) or any(unicodedata.category(c) in ('Cc','Cs','Cf') for c in value):
            raise ValueError
        value = value.strip()
        if len(value) > (20 if field == 'postal_code' else 100) or (
                not value and field not in ('line2','region')):
            raise ValueError
        result[field] = value
    return result


def save(cur, identity_id, data, box, level):
    cur.execute("""INSERT INTO verifyd_circle_rank_card_requests(request_id,identity_id,level)
                   VALUES (%s,%s,%s) ON CONFLICT(identity_id,level) DO NOTHING""",
                (str(uuid.uuid4()),identity_id,level))
    cur.execute("""SELECT request_id,status FROM verifyd_circle_rank_card_requests
                   WHERE identity_id=%s AND level=%s FOR UPDATE""",(identity_id,level))
    row = cur.fetchone()
    if not row or row['status'] not in ('requested','review'):
        raise HTTPException(409, detail='request_closed')
    rid = row['request_id']
    payload = json.dumps(dict(data, request_id=rid, card='NOVA_COIN' if level==6 else CARDS[level]),ensure_ascii=False).encode()
    cur.execute("""INSERT INTO verifyd_nova_mail(request_id,sealed) VALUES (%s,%s)
                   ON CONFLICT DO NOTHING RETURNING request_id""",
                (rid,box.encrypt(payload).decode()))
    if not cur.fetchone():
        raise HTTPException(409, detail='already_submitted')
    cur.execute("INSERT INTO verifyd_nova_alerts(request_id) VALUES (%s)", (rid,))
    return dict(level=level,status=row['status'],mailing_address_submitted=True)


def install(router, owner, snapshot, db):
    @router.get('/coin/{side}.webp', include_in_schema=False)
    def coin_image(side: str):
        if side not in ('front','back'):
            raise HTTPException(404)
        return FileResponse(Path(__file__).parent / 'nova_assets' / (side+'.webp'),
                            media_type='image/webp',headers={'Cache-Control':'public,max-age=3600'})

    from fastapi import Header
    from starlette.concurrency import run_in_threadpool

    @router.post('/me/cards/{level}/mailing', status_code=202)
    async def mailing(level: int, request: Request, authorization: str = Header(default=None)):
        uid = (await run_in_threadpool(owner,authorization))['id']
        box = cipher()
        if box is None:
            raise HTTPException(503,detail='mailing_unavailable')
        rank = await run_in_threadpool(snapshot,uid,True)
        if level == 6:
            if not rank.get('nova_coin',{}).get('earned') or rank.get('points',0)<COIN['min_points']:
                raise HTTPException(403,detail='coin_locked')
        elif level not in CARDS or CARDS[level] not in rank['eligible_cards']:
            raise HTTPException(403,detail='card_locked')
        if request.headers.get('content-type','').split(';')[0].strip().lower() != 'application/json':
            raise HTTPException(415)
        body = bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>8192:
                raise HTTPException(413)
            body.extend(chunk)
        try:
            address = validate(json.loads(body))
        except (ValueError,RecursionError):
            raise HTTPException(422,detail='invalid_mailing_details') from None

        def submit():
            with db() as conn:
                return save(conn.cursor(),uid,address,box,level)
        return await run_in_threadpool(submit)
