"""Shared Trust Points calendar. Only call schedule for a new verified receipt.

Award rows retain full value for proof, replay protection and eligibility.
The calendar is append-only. Due credits become usable by date, even after
days offline, without a worker, a login grant or a second copy of the award.
"""
from datetime import timedelta

DAILY_LIMIT = 20
TIME_ZONE = 'America/New_York'
# Use one PostgreSQL transaction date for reads and awards. Local calendar
# dates, unlike consecutive 24-hour intervals, survive daylight saving changes.
TODAY = "(CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York')::date"


def migrate(cur):
    # Multiple server processes can initialize the calendar simultaneously.
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd:trust-credit-schema'))")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS verifyd_trust_point_credits (
            identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
            source TEXT NOT NULL CHECK (source IN ('rank','champion')),
            ref TEXT NOT NULL,
            credit_on DATE NOT NULL CHECK (EXTRACT(ISODOW FROM credit_on) <= 5),
            points INTEGER NOT NULL CHECK (points BETWEEN 1 AND 20),
            PRIMARY KEY (identity_id, source, ref, credit_on)
        )
    """)
    cur.execute("""CREATE INDEX IF NOT EXISTS idx_trust_credits_calendar
                   ON verifyd_trust_point_credits(identity_id, credit_on)""")


def _weekday(day):
    return day if day.weekday() < 5 else day + timedelta(days=7-day.weekday())


def installments(today, last_day, used, points):
    """Oldest earned points get first use of the next available weekday."""
    day = _weekday(max(today, last_day))
    if day != last_day:
        used = 0
    while points:
        portion = min(points, max(0, DAILY_LIMIT - used))
        if portion:
            yield day, portion
            points -= portion
        day = _weekday(day + timedelta(days=1))
        used = 0


def _legacy_today(cur, identity_id, exclude=None):
    # Receipts created before deployment have no calendar rows. Keep them in
    # full, but count credits already granted today against today's allowance.
    cur.execute(f"""
        SELECT COALESCE(SUM(a.points),0) AS used FROM verifyd_circle_rank_awards a
        WHERE a.identity_id=%s AND (a.created_at AT TIME ZONE 'America/New_York')::date={TODAY}
          AND a.challenge_id IS DISTINCT FROM %s
          AND NOT EXISTS (SELECT 1 FROM verifyd_trust_point_credits c
              WHERE c.identity_id=a.identity_id AND c.source='rank' AND c.ref=a.challenge_id)
    """, (identity_id, exclude))
    return int(cur.fetchone()['used'])


def lock(cur, identity_id):
    # All producers share this transaction-scoped per-user lock. Acquire it
    # before the first receipt in a batch to avoid cross-grant deadlocks.
    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                ('verifyd:trust-points:' + identity_id,))


def schedule(cur, identity_id, source, ref, points):
    """Append a new grant inside the producer's transaction. Return (now, queued)."""
    if source not in ('rank','champion') or not identity_id or not ref or type(points) is not int or not 1 <= points <= 1000:
        raise ValueError('Invalid credit receipt')
    lock(cur, identity_id)
    cur.execute(f"""
        SELECT {TODAY} AS today, COALESCE(t.credit_on,{TODAY}) AS last_day,
               COALESCE(t.used,0) AS used,
               EXISTS(SELECT 1 FROM verifyd_trust_point_credits
                 WHERE identity_id=%s AND source=%s AND ref=%s) AS duplicate
          FROM (SELECT 1) AS anchor
          LEFT JOIN (SELECT credit_on,SUM(points) AS used
                     FROM verifyd_trust_point_credits
                     WHERE identity_id=%s AND credit_on >= {TODAY}
                     GROUP BY credit_on ORDER BY credit_on DESC LIMIT 1) t ON TRUE
    """, (identity_id, source, ref, identity_id))
    row = cur.fetchone()
    if row['duplicate']:
        return 0, 0
    today, day, used = row['today'], row['last_day'], int(row['used'])
    if day == today and today.weekday() < 5:
        used += _legacy_today(cur, identity_id, ref if source == 'rank' else None)
    plan = list(installments(today, day, used, points))
    cur.execute("""
        INSERT INTO verifyd_trust_point_credits(identity_id,source,ref,credit_on,points)
        SELECT %s,%s,%s,credit_on,amount
        FROM unnest(%s::date[],%s::int[]) AS p(credit_on,amount)
    """, (identity_id, source, ref, [d for d, _ in plan], [n for _, n in plan]))
    now = plan[0][1] if plan[0][0] == today else 0
    return now, points - now


def pending(cur, identity_id):
    cur.execute(f"""SELECT source,ref,SUM(points) AS remaining
        FROM verifyd_trust_point_credits
        WHERE identity_id=%s AND credit_on>{TODAY} GROUP BY source,ref""", (identity_id,))
    return {(r['source'],r['ref']): int(r['remaining']) for r in cur.fetchall()}


def summary(cur, identity_id, eligible_keys=None):
    """Owner only. The daily allowance is shared, even across Shop-only bonuses."""
    cur.execute(f"""SELECT source,ref,
        SUM(CASE WHEN credit_on={TODAY} THEN points ELSE 0 END) AS posted,
        SUM(CASE WHEN credit_on>{TODAY} THEN points ELSE 0 END) AS remaining,
        MIN(credit_on) FILTER (WHERE credit_on>{TODAY}) AS next_date
        FROM verifyd_trust_point_credits WHERE identity_id=%s AND credit_on>={TODAY}
        GROUP BY source,ref""", (identity_id,))
    entries = cur.fetchall()
    used = sum(int(r['posted']) for r in entries) + _legacy_today(cur, identity_id)
    visible = [r for r in entries if (r['source']=='rank' if eligible_keys is None else
                                      (r['source'],r['ref']) in eligible_keys)]
    next_day = min((r['next_date'] for r in visible if r['next_date']), default=None)
    return dict(daily_limit=DAILY_LIMIT, credited_today=used,
                pending_points=sum(int(r['remaining']) for r in visible),
                next_credit_date=next_day.isoformat() if next_day else None,
                time_zone=TIME_ZONE, weekend_credits=False)


def scores(cur, identity_ids):
    """One statement for a class. Pending amounts must never unlock a game."""
    ids = list(identity_ids)
    if not ids:
        return {}
    cur.execute(f"""
        SELECT a.identity_id, SUM(a.points-COALESCE(q.held,0)) AS credited
        FROM verifyd_circle_rank_awards a
        LEFT JOIN (
            SELECT identity_id,ref,SUM(points) AS held FROM verifyd_trust_point_credits
            WHERE identity_id=ANY(%s) AND source='rank' AND credit_on>{TODAY}
            GROUP BY identity_id,ref
        ) q ON a.identity_id=q.identity_id AND a.challenge_id=q.ref
        WHERE a.identity_id=ANY(%s) GROUP BY a.identity_id
    """, (ids, ids))
    return {r['identity_id']:int(r['credited']) for r in cur.fetchall()}


def score(cur, identity_id):
    return scores(cur, [identity_id]).get(identity_id, 0)
