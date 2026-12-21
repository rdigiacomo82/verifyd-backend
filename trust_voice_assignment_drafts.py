"""Adult-only, opt-in draft generator. Neither saves nor assigns content."""
import json
import os
import re
from datetime import datetime, timezone
from typing import Literal

import httpx
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from database import get_db

router = APIRouter(prefix="/trust-voice", tags=["Assignment drafts"])
SUBJECTS = {
    "classroom": {
        "Math": ["Fractions", "Equivalent fractions", "Adding fractions", "Decimals", "Multiplication", "Division", "Percentages", "Geometry", "Algebra"],
        "Language arts": ["Reading comprehension", "Vocabulary", "Grammar", "Creative writing", "Sequencing"],
        "Science": ["Life cycles", "Ecosystems", "Weather", "Space", "Forces"],
        "Social studies": ["Geography", "Communities", "Civics", "History"],
    },
    "therapy": {
        "Communication": ["Making choices", "Asking for help", "Taking turns", "Everyday vocabulary", "Conversation starters"],
        "Storytelling": ["Sequencing", "Describing objects", "Retelling a story"],
        "Daily routines": ["Planning a day", "Sorting objects", "Following directions"],
        "Social practice": ["Greetings", "Expressing preferences", "Recognizing feelings"],
        "Everyday math": ["Counting", "Fractions", "Telling time", "Comparing quantities"],
    },
}
LEVELS = {"classroom": ["K-2", "Grades 3-5", "Grades 6-8", "Grades 9-12"],
          "therapy": ["Extra support", "Some support", "Independent"]}
FORMATS = ["Short answer", "Multiple choice", "Everyday scenarios"]
SUPPORTS = ["Plain language", "One step at a time", "Include a worked example"]
COUNTS = [3, 5, 8]


class Criteria(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    subject: str = Field(max_length=40)
    topic: str = Field(max_length=50)
    level: str = Field(max_length=32)
    format: str = Field(max_length=32)
    support: str = Field(max_length=40)
    count: StrictInt
    difficulty: Literal["Introductory", "Standard", "Challenge"]


def validate(area, data):
    if (data.topic not in SUBJECTS[area].get(data.subject, [])
            or data.level not in LEVELS[area] or data.format not in FORMATS
            or data.support not in SUPPORTS or data.count not in COUNTS):
        raise HTTPException(422, "Choose one of the available options.")


def authorize(area, group, authorization):
    if area == "classroom":
        from trust_voice_classrooms import _identity, _schema, _teacher as owner
    else:
        from trust_voice_therapy_practice import _identity, _schema, _owner as owner
    user = _identity(authorization)
    _schema()
    with get_db() as conn:
        owner(conn.cursor(), group, user)
    return user


def configured():
    return (os.getenv("VERIFYD_AI_ASSIGNMENT_DRAFTS_ENABLED") == "1"
            and bool(os.getenv("OPENAI_API_KEY", "").strip()))


def reserve(user):
    # Both apps share the same atomic daily cap. No assignments or people
    # selected for sharing are stored here. Failed attempts count against it.
    day = datetime.now(timezone.utc).date()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_assignment_draft_usage(
            day DATE NOT NULL, bucket TEXT NOT NULL, used INTEGER NOT NULL,
            PRIMARY KEY(day,bucket))""")
        cur.execute("DELETE FROM verifyd_assignment_draft_usage WHERE day < %s", (day,))
        for bucket, limit in (("global", 50), ("owner:"+user, 10)):
            cur.execute("""INSERT INTO verifyd_assignment_draft_usage(day,bucket,used)
                VALUES (%s,%s,1) ON CONFLICT(day,bucket) DO UPDATE SET
                used=verifyd_assignment_draft_usage.used+1 WHERE verifyd_assignment_draft_usage.used < %s
                RETURNING used""", (day,bucket,limit))
            if not cur.fetchone():
                raise HTTPException(429, "Daily AI limit reached. You can still write your own activity.")


def request_body(area, criteria):
    validate(area, criteria)
    context = ("Write an academic assignment appropriate to the selected grade band."
               if area == "classroom" else
               "Write a nonclinical, age-neutral practice activity. Use fictional examples. "
               "Allow pointing, typing or speaking. Permit skipping. Never assess health or prescribe treatment.")
    prompt = (context + " Write directly to the learner in English. Provide a short title, clear directions "
              "and the requested number of distinct self-contained, solvable prompts. Supply any needed passage. "
              "For multiple choice include three choices inline per question. Use plain text, no numbering, "
              "markdown, links, grading, answer keys or point values. A worked example uses different values. "
              "No unsafe tasks, private information, diagnosis, medical advice or requests for personal experiences.")
    schema = {"type":"object", "additionalProperties":False, "required":["title","directions","items"],
              "properties":{"title":{"type":"string"}, "directions":{"type":"string"},
                            "items":{"type":"array","items":{"type":"string"}}}}
    return {"model":"gpt-5.4-mini", "store":False, "max_completion_tokens":1200,
            "messages":[{"role":"system","content":prompt},
                        {"role":"user","content":json.dumps(criteria.model_dump())}],
            "response_format":{"type":"json_schema","json_schema":{
                "name":"assignment","strict":True,"schema":schema}}}


def render(output, count):
    if not isinstance(output,dict) or set(output) != {"title","directions","items"}:
        raise ValueError()
    items = output["items"]
    if not isinstance(items,list) or len(items) != count:
        raise ValueError()
    parts = [output["title"],output["directions"],*items]
    for part in parts:
        if (not isinstance(part,str) or not part.strip() or len(part)>2000
                or re.search(r"https?://|www\.|@|[<>\x00-\x08\x0b-\x1f]|\b(?:answer key|correct answer)\b",part,re.I)):
            raise ValueError()
    title = output["title"].strip()
    instructions = output["directions"].strip()+"\n\n"+"\n\n".join(
        f"{i}. {v.strip()}" for i,v in enumerate(items,1))
    if not 3 <= len(title) <= 160 or len(instructions)>11500 or len({v.strip().casefold() for v in items})!=count:
        raise ValueError()
    return {"title":title,"instructions":instructions}


def generate(area, group, data, response, auth):
    response.headers["Cache-Control"]="private, no-store"
    user=authorize(area,group,auth)
    body=request_body(area,data)
    if not configured():
        raise HTTPException(503,"AI drafting unavailable. Manual creation is still available.")
    reserve(user)
    try:
        result=httpx.post("https://api.openai.com/v1/chat/completions",json=body,
                          headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"]},timeout=35)
        result.raise_for_status()
        choice=result.json()["choices"][0]
        if choice["finish_reason"]!="stop" or choice["message"].get("refusal"):
            raise ValueError()
        draft=render(json.loads(choice["message"]["content"]),data.count)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise HTTPException(503,"Could not generate a draft. Your existing work is unchanged.") from None
    if authorize(area,group,auth)!=user:
        raise HTTPException(403,"Access changed.")
    return draft


@router.get("/assignment-drafts/options/{area}")
def options(area:Literal["classroom","therapy"], response:Response):
    response.headers["Cache-Control"]="no-store"
    return {"enabled":configured(),"subjects":SUBJECTS[area],"levels":LEVELS[area],"formats":FORMATS,
            "supports":SUPPORTS,"counts":COUNTS,"difficulties":["Introductory","Standard","Challenge"]}


@router.post("/classroom/classes/{class_id}/ai-draft")
def lesson(class_id:str,data:Criteria,response:Response,authorization:str=Header(None)):
    return generate("classroom",class_id,data,response,authorization)


@router.post("/therapy-practice/programs/{program_id}/ai-draft")
def practice(program_id:str,data:Criteria,response:Response,authorization:str=Header(None)):
    return generate("therapy",program_id,data,response,authorization)
