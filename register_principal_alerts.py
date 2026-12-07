"""Run in a current backend checkout, with the principal-alert module copied in.
Default is dry-run. Only applies exact, checked anchors; never pushes/deploys.
"""
from pathlib import Path
import argparse
import ast

IMPORT = 'from trust_voice_school_incident_chat import router as school_incident_chat_router'
ADD_IMPORT = 'from trust_voice_school_principal_alerts import router as school_principal_alerts_router'
INCLUDE = 'app.include_router(school_incident_chat_router)'
ADD_INCLUDE = 'app.include_router(school_principal_alerts_router)'
WORKER = '                    log.warning("School incident delivery unavailable (%s)",type(_incident_exc).__name__)'
ADD_WORKER = '''            # Separate operational principal-alert delivery; no student-report mutation.
            if os.getenv("VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED", "0").lower() in ("1", "true", "yes", "on"):
                try:
                    from trust_voice_school_principal_alerts import dispatch_principal_pending_once
                    dispatch_principal_pending_once()
                except Exception as _principal_alert_exc:
                    log.warning("Principal school alert delivery unavailable (%s)",type(_principal_alert_exc).__name__)'''
COORDINATED_WORKER = ADD_WORKER.replace(
    "                    dispatch_principal_pending_once()",
    '                    run_coordinated("principal-alert", dispatch_principal_pending_once)',
)
OLD_PUSH = 'is_incoming_call = notification_type in {"call_incoming", "school_safety_test_alert"}'
NEW_PUSH = 'is_incoming_call = notification_type in {"call_incoming", "school_safety_test_alert", "school_safety_principal_alert"}'


def patch_main(s):
    existing = [s.count(ADD_IMPORT), s.count(ADD_INCLUDE),
                s.count(ADD_WORKER) + s.count(COORDINATED_WORKER)]
    if existing == [1,1,1]:
        ast.parse(s);return s
    if any(existing) or any(s.count(x)!=1 for x in (IMPORT,INCLUDE,WORKER)):
        raise ValueError('main.py anchors changed or principal-alert registration is partial; no changes written')
    updated = s.replace(IMPORT,IMPORT+'\n'+ADD_IMPORT,1).replace(INCLUDE,INCLUDE+'\n'+ADD_INCLUDE,1).replace(WORKER,WORKER+'\n'+ADD_WORKER,1)
    ast.parse(updated)
    return updated


def patch_push(s):
    if ('category = notice_class(notification_type, data)' in s
            and 'high_urgency = notification_type == "call_incoming" or category == "urgent"' in s):
        ast.parse(s)
        return s
    if s.count(NEW_PUSH)==1 and OLD_PUSH not in s:
        ast.parse(s);return s
    if s.count(OLD_PUSH)!=1 or NEW_PUSH in s:
        raise ValueError('trust_voice_push.py urgency anchor changed; no changes written')
    updated=s.replace(OLD_PUSH,NEW_PUSH,1)
    ast.parse(updated);return updated


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');args=p.parse_args()
    targets={Path('main.py'):patch_main,Path('trust_voice_push.py'):patch_push}
    module=Path('trust_voice_school_principal_alerts.py')
    if not module.is_file() or not all(x.is_file() for x in targets):
        raise SystemExit('Run from the current backend repository root after adding the new module.')
    ast.parse(module.read_text(encoding='utf-8'))
    # Validate everything before modifying either existing file.
    changes={path:func(path.read_text(encoding='utf-8')) for path,func in targets.items()}
    if args.apply:
        for path,new in changes.items():path.write_text(new,encoding='utf-8')
        print('Registered principal-alert router, delivery worker and high-urgency push. Review git diff before merging.')
    else:
        print('Dry run passed: exact anchors and resulting Python validated. Use --apply to write changes.')
