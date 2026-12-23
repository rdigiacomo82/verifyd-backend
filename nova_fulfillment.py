"""Run only from an authorized private backend terminal.
python nova_fulfillment.py list
python nova_fulfillment.py show REQUEST_UUID
python nova_fulfillment.py mailed REQUEST_UUID  # removes encrypted details
python nova_fulfillment.py cancelled REQUEST_UUID
Never redirect address output into logs. Verify guardian authority before shipping.
"""
import argparse
import json
import sys
import uuid
from database import get_db
from nova_rewards import cipher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list','show','mailed','cancelled'])
    parser.add_argument('request_id', type=uuid.UUID, nargs='?')
    args = parser.parse_args()
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        parser.error('private interactive terminal required')
    with get_db() as conn:
        cur = conn.cursor()
        query = """SELECT r.request_id, r.level, r.status, m.consented_at
                   FROM verifyd_nova_mail m JOIN verifyd_circle_rank_card_requests r
                   USING(request_id) WHERE r.level BETWEEN 1 AND 5"""
        if args.action == 'list':
            cur.execute(query+' ORDER BY m.consented_at')
            for row in cur.fetchall():
                print(dict(row))
            return
        if not args.request_id:
            parser.error('request UUID required')
        rid=str(args.request_id)
        cur.execute(query+' AND r.request_id=%s FOR UPDATE',(rid,))
        if not cur.fetchone():
            parser.error('no pending details')
        if args.action == 'show':
            cur.execute('SELECT sealed FROM verifyd_nova_mail WHERE request_id=%s',(rid,))
            payload=json.loads(cipher().decrypt(cur.fetchone()['sealed'].encode()))
            if payload.pop('request_id') != rid:
                raise ValueError('request mismatch')
            print(json.dumps(payload,ensure_ascii=False,indent=2))
            return
        if input('Erase mailing details and mark '+args.action+'? Type YES: ')!='YES':
            return
        cur.execute('UPDATE verifyd_circle_rank_card_requests SET status=%s,updated_at=now() WHERE request_id=%s',(args.action,rid))
        cur.execute('DELETE FROM verifyd_nova_mail WHERE request_id=%s',(rid,))


if __name__ == '__main__':
    main()
