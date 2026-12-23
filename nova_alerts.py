"""Transactional Nova notifications. Only newly submitted mailing requests enter this queue."""
import json
import logging
import os
import threading

log = logging.getLogger(__name__)


def migrate(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_nova_alerts(
        request_id TEXT PRIMARY KEY REFERENCES verifyd_nova_mail(request_id) ON DELETE CASCADE,
        attempts INTEGER NOT NULL DEFAULT 0,
        first_attempt TIMESTAMPTZ,
        next_attempt TIMESTAMPTZ DEFAULT NOW(),
        provider_id TEXT,
        accepted_at TIMESTAMPTZ
    )""")


def notify(rid, details):
    if details.get('request_id') != rid or details.get('consent') is not True:
        raise ValueError('invalid notification')
    labels = [('recipient','Recipient'),('line1','Address'),('line2','Unit'),
              ('city','City'),('region','State or region'),('postal_code','Postal code'),
              ('country','Country')]
    from nova_rewards import CARDS
    card = details.get("card", "NOVA")  # requests predating the expanded ladder
    if card != 'NOVA_COIN' and card not in CARDS.values():
        raise ValueError("unknown card")
    reward = 'Nova Coin' if card=='NOVA_COIN' else card.title()+' Trust Card'
    lines = [f'A physical {reward} request is ready for manual review.',
             'Request ID: '+rid, '', 'Shipping details supplied by the requester:']
    lines.extend(label+': '+details[key] for key,label in labels if details.get(key))
    lines.extend(['', 'Submitted by: '+('Parent or legal guardian' if details['adult_role']=='guardian' else 'Adult requester'),
                  'Verify the request before mailing. Use this information only for fulfillment.',
                  'Remove the shipping details from your inbox when no longer needed.'])
    if card=='NOVA_COIN':
        lines.append('Record the unique printed coin serial in the fulfillment tool when marking mailed.')
    subject = f'{reward} request for review · ' + rid[:8]
    receipt = _send('support@vfvid.com', subject, '\n'.join(lines), 'nova-card/'+rid)
    # The consented shipping address stays in the fulfillment mailbox.
    _send('rdigiacomo82@gmail.com', subject,
          f'A {reward} shipping request is ready for review.\n'
          f'Reference: {rid[:8]}\n'
          'Open the matching message in support@vfvid.com for fulfillment details. '
          'This is an alert for the same request. Process it only once.',
          'nova-alert/'+rid)
    return receipt


def _send(recipient, subject, text, key):
    import httpx
    result = httpx.post('https://api.resend.com/emails',
            headers={'Authorization':'Bearer '+os.environ['RESEND_API_KEY'],
                     'Idempotency-Key':key},
            json={'from':'VeriFYD <noreply@vfvid.com>', 'to':[recipient],
                  'subject':subject,
                  'text':text},timeout=8,follow_redirects=False)
    if result.status_code not in (200,201,202):
        raise RuntimeError('provider rejected notification')
    provider_id = result.json().get('id')
    if not provider_id:
        raise ValueError('missing provider receipt')
    return provider_id


def process_one(db):
    from nova_rewards import cipher
    with db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT a.request_id,m.sealed,a.attempts,
                a.first_attempt < NOW()-INTERVAL '23 hours' AS expired
            FROM verifyd_nova_alerts a JOIN verifyd_nova_mail m USING(request_id)
            JOIN verifyd_circle_rank_card_requests r USING(request_id)
            WHERE a.accepted_at IS NULL AND a.next_attempt<=NOW()
              AND r.status IN ('requested','review') AND r.level BETWEEN 1 AND 6
            ORDER BY a.next_attempt LIMIT 1 FOR UPDATE OF a,m SKIP LOCKED""")
        row=cur.fetchone()
        if not row:
            return False
        rid=row['request_id']
        try:
            if row['expired']:
                raise ValueError('review required')
            payload=json.loads(cipher().decrypt(row['sealed'].encode()))
            receipt=notify(rid,payload)
        except Exception:
            stop=bool(row['expired'] or row['attempts']>=11)
            log.warning('Nova notification %s', 'requires manual review' if stop else 'deferred')
            cur.execute("""UPDATE verifyd_nova_alerts SET attempts=attempts+1,
                first_attempt=COALESCE(first_attempt,NOW()),
                next_attempt=CASE WHEN %s THEN NULL ELSE NOW()+%s*INTERVAL '1 minute' END
                WHERE request_id=%s""",(stop,min(120,2**row['attempts']),rid))
        else:
            cur.execute("""UPDATE verifyd_nova_alerts SET accepted_at=NOW(),provider_id=%s,
                attempts=attempts+1,next_attempt=NULL WHERE request_id=%s""",(receipt,rid))
        return True


def start_worker():
    stop=threading.Event()
    if not os.getenv('RESEND_API_KEY') or not os.getenv('NOVA_MAIL_KEY'):
        return stop

    def run():
        from database import get_db
        from trust_voice_ranks import _schema, enabled
        while not stop.wait(15):
            try:
                if enabled():
                    _schema()
                    for _ in range(10):
                        if stop.is_set() or not process_one(get_db):
                            break
            except Exception:
                log.warning('Nova notification queue unavailable')

    threading.Thread(target=run,name='nova-fulfillment-alerts',daemon=True).start()
    return stop
