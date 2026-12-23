"""Physical serial registry. Only the private fulfillment tool can issue or transfer."""
import re


def serial_key(raw):
    value = raw.strip()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9 ./_-]{0,79}',value):
        raise ValueError("Enter the printed serial using letters, numbers and common separators")
    return re.sub('[^A-Z0-9]', '', value.upper())


def migrate(cur):
    cur.execute("INSERT INTO verifyd_nova_migrations VALUES (2) ON CONFLICT DO NOTHING RETURNING version")
    if cur.fetchone():
        cur.execute("""ALTER TABLE verifyd_circle_rank_card_requests
            DROP CONSTRAINT IF EXISTS verifyd_circle_rank_card_requests_level_check,
            ADD CONSTRAINT verifyd_circle_rank_card_requests_level_check CHECK(level BETWEEN 1 AND 6)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_nova_coins(
        serial_key TEXT PRIMARY KEY,
        serial TEXT NOT NULL,
        request_id TEXT UNIQUE REFERENCES verifyd_circle_rank_card_requests(request_id) ON DELETE SET NULL,
        owner_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
        issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""")
    cur.execute("CREATE INDEX IF NOT EXISTS nova_coins_owner ON verifyd_nova_coins(owner_id)")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_nova_coin_history(
        event_id BIGSERIAL PRIMARY KEY,
        serial_key TEXT NOT NULL REFERENCES verifyd_nova_coins(serial_key),
        action TEXT NOT NULL CHECK(action IN ('issued','transferred')),
        from_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
        to_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
        review_ref TEXT UNIQUE,
        recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""")


def issue(cur,rid,serial):
    key=serial_key(serial)
    cur.execute("""INSERT INTO verifyd_nova_coins(serial_key,serial,request_id,owner_id)
        SELECT %s,%s,request_id,identity_id FROM verifyd_circle_rank_card_requests
        WHERE request_id=%s AND level=6 AND status IN ('requested','review','approved')
        ON CONFLICT DO NOTHING RETURNING owner_id""",(key,serial.strip(),rid))
    row=cur.fetchone()
    if not row:
        raise ValueError("Duplicate serial, already issued, or invalid coin request")
    cur.execute("""INSERT INTO verifyd_nova_coin_history(serial_key,action,to_id)
        VALUES(%s,'issued',%s)""",(key,row['owner_id']))


def transfer(cur,serial,source,target,review):
    key=serial_key(serial)
    if source==target or not source or not target or not re.fullmatch('[A-Za-z0-9_-]{3,80}',review):
        raise ValueError("Provide distinct account IDs and a unique approval ticket")
    cur.execute("""UPDATE verifyd_nova_coins SET owner_id=%s, updated_at=now()
        WHERE serial_key=%s AND owner_id=%s AND
        (SELECT COUNT(*) FROM verifyd_identities WHERE id IN (%s,%s) AND status='active')=2
        RETURNING serial_key""",(target,key,source,source,target))
    if not cur.fetchone():
        raise ValueError("Owner mismatch, inactive accounts or unknown coin")
    cur.execute("""INSERT INTO verifyd_nova_coin_history(serial_key,action,from_id,to_id,review_ref)
        VALUES(%s,'transferred',%s,%s,%s)""",(key,source,target,review))


def owned(cur,uid):
    cur.execute("""SELECT serial,issued_at,updated_at FROM verifyd_nova_coins
                   WHERE owner_id=%s ORDER BY issued_at""",(uid,))
    return [dict(row) for row in cur.fetchall()]
