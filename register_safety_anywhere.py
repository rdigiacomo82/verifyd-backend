"""Run from a fresh backend checkout; defaults to dry-run. Does not push or deploy."""
import argparse
import ast
from pathlib import Path

IMPORT='from trust_voice_school_demo_location import router as school_demo_location_router'
ADD_IMPORT='from trust_voice_school_safety_anywhere import router as school_safety_anywhere_router'
INCLUDE='app.include_router(school_demo_location_router)'
ADD_INCLUDE='app.include_router(school_safety_anywhere_router)'

def register(text):
    if ADD_IMPORT in text or ADD_INCLUDE in text:
        if text.count(ADD_IMPORT)==1 and text.count(ADD_INCLUDE)==1:
            ast.parse(text);return text
        raise SystemExit('Partial/duplicate registration found. Review manually.')
    if text.count(IMPORT)!=1 or text.count(INCLUDE)!=1:
        raise SystemExit('Existing integration anchors changed. Review manually; no write performed.')
    result=text.replace(IMPORT,IMPORT+'\n'+ADD_IMPORT,1).replace(INCLUDE,INCLUDE+'\n'+ADD_INCLUDE,1)
    ast.parse(result);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    main=Path('main.py');module=Path('trust_voice_school_safety_anywhere.py')
    if not main.is_file() or not module.is_file():raise SystemExit('Run from backend repository root after copying the new module.')
    old=main.read_text(encoding='utf-8');new=register(old)
    if new==old:print('Already registered; nothing changed.')
    elif args.apply:main.write_text(new,encoding='utf-8');print('Registered Safety Anywhere; review git diff and run tests before deployment.')
    else:print('Dry run: both anchors matched and resulting Python parsed. Use --apply to write.')
