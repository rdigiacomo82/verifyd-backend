"""Run only from an authorized private backend terminal.
python nova_fulfillment.py list
python nova_fulfillment.py show REQUEST_UUID
python nova_fulfillment.py mailed REQUEST_UUID  # removes encrypted details
python nova_fulfillment.py cancelled REQUEST_UUID
For a coin, enter the actual serial twice at the mailed prompt.
python nova_fulfillment.py history
python nova_fulfillment.py transfer
Transfers require verified handover and both parties' consent recorded in a support ticket.
Never redirect address output into logs. Verify guardian authority before shipping.
"""
import argparse
import nova_coins
import json
import sys
import uuid
from database import get_db
from nova_rewards import cipher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list','show','mailed','cancelled','history','transfer'])
    parser.add_argument('request_id', type=uuid.UUID, nargs='?')
    args = parser.parse_args()
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        parser.error('private interactive terminal required')
    with get_db() as conn:
        cur = conn.cursor()
        if args.action in ('history','transfer'):
            serial=input('Printed serial: ').strip()
            key=nova_coins.serial_key(serial)
            if args.action=='history':
                cur.execute("SELECT * FROM verifyd_nova_coin_history WHERE serial_key=%s ORDER BY event_id",(key,))
                for row in cur.fetchall():
                    print(dict(row))
                return
            source=input('Verified current owner account ID: ').strip()
            target=input('Verified recipient account ID: ').strip()
            review=input('Unique approval ticket ID (no names or addresses): ').strip()
            if input('Both parties verified, consent recorded and physical coin handed over? Type YES: ')!='YES':
                return
            nova_coins.transfer(cur,serial,source,target,review)
            return
        query = """SELECT r.request_id, r.level, r.status, m.consented_at
                   FROM verifyd_nova_mail m JOIN verifyd_circle_rank_card_requests r
                   USING(request_id) WHERE r.level BETWEEN 1 AND 6"""
        if args.action == 'list':
            cur.execute(query+' ORDER BY m.consented_at')
            for row in cur.fetchall():
                print(dict(row))
            return
        if not args.request_id:
            parser.error('request UUID required')
        rid=str(args.request_id)
        cur.execute(query+' AND r.request_id=%s FOR UPDATE',(rid,))
        row=cur.fetchone()
        if not row:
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
        if row['level']==6 and args.action=='mailed':
            serial=input('Printed coin serial: ').strip()
            if input('Repeat printed serial: ').strip()!=serial:
                parser.error('serial mismatch')
            nova_coins.issue(cur,rid,serial)
        cur.execute('UPDATE verifyd_circle_rank_card_requests SET status=%s,updated_at=now() WHERE request_id=%s',(args.action,rid))
        cur.execute('DELETE FROM verifyd_nova_mail WHERE request_id=%s',(rid,))


if __name__ == '__main__':
    main()
