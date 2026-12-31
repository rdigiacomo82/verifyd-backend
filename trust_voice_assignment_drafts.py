"""Adult-only, opt-in draft generator. Only private draft keys persist. Never assigns content."""
import json
import os
import re
from datetime import datetime, timezone
from typing import Literal

import httpx
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from database import get_db
from learning_reviews import remember_generated, router as grading_router
from learning_games import router as learning_games_router
from verifyd_learning import POINTS, audience_bands, curriculum, learning_catalog

router = APIRouter(prefix="/trust-voice", tags=["Assignment drafts"])
router.include_router(learning_games_router)
router.include_router(grading_router)
LEGACY_SUBJECTS = {
    "classroom": {
        "Math": ["Fractions", "Equivalent fractions", "Adding fractions", "Decimals", "Multiplication", "Division", "Percentages", "Geometry", "Algebra", "Number lines", "Place value", "Addition", "Subtraction", "Ratios", "Probability", "Area and perimeter", "Measurement", "Patterns", "Data and graphs", "Negative numbers"],
        "Language arts": ["Reading comprehension", "Vocabulary", "Grammar", "Creative writing", "Sequencing", "Main idea", "Character traits", "Poetry", "Making inferences", "Fact and opinion", "Persuasive writing", "Punctuation", "Compare and contrast"],
        "Science": ["Life cycles", "Ecosystems", "Weather", "Space", "Forces", "Plants", "Food webs", "Animal adaptations", "Cells", "Solar system", "Light and sound", "Water cycle", "Energy", "Magnets", "States of matter", "Habitats"],
        "Social studies": ["Geography", "Communities", "Civics", "History", "Map skills", "Timelines", "Primary sources", "Local government", "World cultures", "Landmarks"],
        "Early literacy": ["Rhyming", "Beginning sounds", "Ending sounds", "Syllables", "Letter recognition", "Word families", "Blending sounds", "Compound words"],
        "Computer science": ["Algorithms", "Loops", "Debugging", "Conditionals", "Binary numbers", "Decomposition", "Pattern recognition", "Events"],
        "Money skills": ["Needs and wants", "Saving goals", "Budgeting", "Making change", "Comparing prices", "Income and expenses"],
        "Visual arts": ["Line", "Shape", "Color", "Texture", "Space", "Balance", "Perspective", "Symmetry"],
        "Music": ["Rhythm", "Beat", "Pitch", "Tempo", "Dynamics", "Instrument families", "Musical patterns"],
        "Study skills": ["Planning projects", "Taking notes", "Setting priorities", "Organizing supplies", "Breaking down tasks", "Checking work"],
    },
    "therapy": {
        "Communication": ["Making choices", "Asking for help", "Taking turns", "Everyday vocabulary", "Conversation starters", "Yes and no", "Requesting a break", "Clarifying a message", "Using a communication board", "Expressing needs", "Asking questions"],
        "Storytelling": ["Sequencing", "Describing objects", "Retelling a story", "Beginning middle and end", "Predicting what comes next", "Story characters", "Cause and effect", "Finding the main idea"],
        "Daily routines": ["Planning a day", "Sorting objects", "Following directions", "Packing a bag", "Using a calendar", "Making a shopping list", "Time order", "Organizing a workspace"],
        "Social practice": ["Greetings", "Expressing preferences", "Recognizing feelings", "Joining a conversation", "Respecting boundaries", "Polite disagreement", "Offering help", "Ending a conversation"],
        "Everyday math": ["Counting", "Fractions", "Telling time", "Comparing quantities", "Reading prices", "Making change", "Simple addition", "Matching amounts", "Measuring"],
        "Word finding": ["Categories", "Opposites", "Synonyms", "Object functions", "Describing features", "Word associations", "Naming by clues", "Which does not belong"],
        "Planning and attention": ["Finding patterns", "Ordering steps", "Spotting differences", "Remembering a list", "Switching rules", "Setting priorities", "Finding missing steps", "Matching pairs"],
        "Reading for life": ["Reading signs", "Reading a menu", "Following written steps", "Short messages", "Reading a timetable", "Finding key details"],
        "Self advocacy": ["Choosing a response method", "Asking for more time", "Saying no", "Requesting repetition", "Explaining a preference", "Changing a choice"],
        "Sound and word play": ["Rhyming pairs", "Syllable patterns", "First sounds", "Last sounds", "Word families", "Compound words"],
    },
}

# Keep existing draft selections valid while exposing the same subject/topic
# pairs as the built-in activities. Validate pairs, not two unrelated lists.
CURRICULUM = {area: curriculum(area) for area in LEGACY_SUBJECTS}
AGE_BANDS = {area: audience_bands(area) for area in LEGACY_SUBJECTS}


def _topics(area):
    merged = {subject: topics.copy() for subject, topics in LEGACY_SUBJECTS[area].items()}
    for subject, topics in CURRICULUM[area].items():
        merged[subject] = list(dict.fromkeys([*merged.get(subject, []), *topics]))
    return merged


SUBJECTS = {area: _topics(area) for area in LEGACY_SUBJECTS}

# Further reading is editorial, never a model-generated citation.
READING = {
    "Math": "OpenStax · Prealgebra 2e",
    "Everyday math": "OpenStax · Prealgebra 2e",
    "Language arts": "OpenStax · Writing Guide with Handbook",
    "Social studies": "Library of Congress · Getting Started with Primary Sources",
    "Early literacy": "Reading Rockets · Phonological and Phonemic Awareness",
    "Computer science": "Code.org · Computer Science Fundamentals",
    "Money skills": "Consumer.gov · Making a Budget",
    "Visual arts": "National Gallery of Art · The Elements of Art",
    "Music": "Carnegie Hall · Music Educators Toolbox",
    "Study skills": "Understood · What is executive function?",
    "Communication": "ASHA · Augmentative and Alternative Communication (AAC)",
    "Storytelling": "Reading Rockets · Story Maps",
    "Daily routines": "Reading Rockets · Teaching Sequence",
    "Social practice": "CAST · Optimize choice and autonomy",
    "Word finding": "Reading Rockets · Semantic Feature Analysis",
    "Planning and attention": "Understood · What is executive function?",
    "Reading for life": "Reading Rockets · Visual Imagery",
    "Self advocacy": "CAST · Optimize choice and autonomy",
    "Sound and word play": "Reading Rockets · Phonological and Phonemic Awareness",
}


def further_reading(criteria):
    if criteria.subject == "Communication & AAC" or criteria.topic in (
            "AAC & Communication Boards", "AAC · Requests"):
        return READING["Communication"]
    if criteria.topic == "Executive Function" or criteria.subject == "Executive Function":
        return READING["Planning and attention"]
    if "fractions" in criteria.topic.lower():
        return "OpenStax · Prealgebra 2e, Chapter 4, Introduction to Fractions"
    if criteria.subject == "Science" and criteria.topic in ("Solar system", "Space", "Astronomy"):
        return "NASA Science · Solar System"
    if criteria.subject == "Science" and criteria.topic in ("Weather", "Water cycle", "Earth science"):
        return "NASA Space Place · Earth"
    if criteria.subject == "Science" and criteria.topic in (
            "Biology", "Ecology", "Life cycles", "Ecosystems", "Plants", "Food webs", "Animal adaptations",
            "Cells", "Habitats"):
        return "OpenStax · Concepts of Biology"
    if criteria.subject == "Science" and criteria.topic in (
            "Physics", "Forces", "Light and sound", "Energy", "Magnets", "States of matter"):
        return "OpenStax · College Physics 2e"
    if criteria.topic in ("Sequencing", "Ordering steps", "Following written steps", "Sequencing · Daily routines"):
        return "Reading Rockets · Teaching Sequence"
    if criteria.topic in ("Articulation & Sounds", "Sound awareness · Syllables") or criteria.topic.startswith("Articulation · "):
        return READING["Sound and word play"]
    return READING.get(criteria.subject, f"Ask your activity leader for a reading about {criteria.topic}.")


LEVELS = {"classroom": ["K-2", "Grades 3-5", "Grades 6-8", "Grades 9-12", "Adult", "Custom"],
          "therapy": ["Extra support", "Some support", "Independent"]}
FORMATS = ["Short answer", "Multiple choice", "Everyday scenarios"]
SUPPORTS = ["Plain language", "One step at a time", "Include a worked example"]
COUNTS = [3, 5, 8, 10, 12, 15, 20]
TASK_DESIGN = {
    "Introductory": "Use a model to guide one-step identification or matching, then a close example.",
    "Standard": "Have the learner apply one rule to a different example and choose a reason.",
    "Advanced": "Link two decisions, compare alternatives and use a clue to justify the result.",
    "Challenge": "Combine several clues, test a change to one condition and explain or select why the answer changes.",
}


class Criteria(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    subject: str = Field(max_length=40)
    topic: str = Field(max_length=50)
    level: str = Field(max_length=32)
    age_band: str | None = Field(default=None, max_length=64)
    format: str = Field(max_length=32)
    support: str = Field(max_length=40)
    count: StrictInt
    difficulty: Literal["Introductory", "Standard", "Advanced", "Challenge"]


def validate(area, data):
    if (data.topic not in SUBJECTS[area].get(data.subject, [])
            or (data.age_band is not None and data.age_band not in AGE_BANDS[area])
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
    if area == "classroom":
        context = ("Write an academic assignment using the selected grade level for prerequisite knowledge. "
                   "Custom means teach any prerequisite before using it. For science use observations or "
                   "supplied data only, with no lab procedures.")
    else:
        context = ("Write a nonclinical practice activity with fictional scenarios only. "
                   "Use the selected support level independently of age. Allow pointing, typing, "
                   "speaking or skipping. No assessment, diagnosis, exercises requiring movement, "
                   "or treatment recommendations.")
    if criteria.age_band is not None and criteria.age_band != "Custom":
        context += (" Match examples and reading load to age_band. Use concrete picture or word choices "
                    "that can be read aloud for early learners. Give teens and adults age-respectful "
                    "scenarios at all support levels. Never ask for age or personal details.")
    elif area == "therapy" or criteria.level == "Custom":
        context += " Use age-neutral examples."
    context += (" Focus on the exact topic within its subject. Keep all requested supports at every "
                "difficulty. Increase reasoning rather than speed, motor demands or reading burden. "
                + TASK_DESIGN[criteria.difficulty])
    prompt = (context + " Create a mini textbook page in English for this level. Open with an intriguing concrete "
              "scene, teach one concept accurately in a few sentences. Provide a figure with three SHORT "
              "meaningful connected labels in order (a process or concept path), plus a caption explaining "
              "the connection. Model a worked example using different values, then directions, exactly count "
              "distinct solvable questions progressing from recognition to application, one short non-spoiler "
              "hint per item and a memorable takeaway. Keep every prompt self-contained or supply a passage "
              "in the big idea. Multiple choice must include A) ... B) ... C) ... inline with one valid choice. "
              "Use one line per field. No numbering, markdown, angle brackets, links, citations, grades, "
              "answer keys or points in visible content. Only in each separate private_answer field, "
              "give a concise answer (letter for choices), or just ? for written, ambiguous, "
              "subjective, reflective or clinical prompts. No unsafe tasks, private information, diagnosis, medical advice or requests "
              "for personal experiences. Limit each label to 45 characters, each prompt to 240, each hint to 100, "
              "each other section to 450. Keep it accessible and concise.")
    def record(properties):
        return {"type":"object", "additionalProperties":False, "required":list(properties),
                "properties":properties}

    string = {"type":"string"}
    schema = record({**{name:string for name in SECTIONS},
                     "items":{"type":"array","items":record({"question":string,"hint":string,"private_answer":string})}})
    return {"model":"gpt-5.4-mini", "store":False, "max_completion_tokens":1100 + 125*criteria.count,
            "messages":[{"role":"system","content":prompt},
                        {"role":"user","content":json.dumps(criteria.model_dump(exclude_none=True))}],
            "response_format":{"type":"json_schema","json_schema":{
                "name":"assignment","strict":True,"schema":schema}}}


SECTIONS = ("title", "discover", "big_idea", "figure_title", "step_a", "step_b", "step_c",
            "caption", "worked_example", "directions", "remember")


def clean(value, limit):
    if (not isinstance(value, str) or not value.strip() or len(value)>limit
            or re.search(r"https?://|www\.|@|[<>\x00-\x08\x0b-\x1f]|\b(?:answer key|correct answer)\b", value, re.I)):
        raise ValueError()
    return " ".join(value.split())


def render(output, criteria):
    if not isinstance(output,dict) or set(output) != {*SECTIONS, "items"}:
        raise ValueError()
    items = output["items"]
    if not isinstance(items,list) or len(items) != criteria.count:
        raise ValueError()
    fields = {name:clean(output[name], 900) for name in SECTIONS}
    title = fields["title"]
    if not 3 <= len(title) <= 160:
        raise ValueError()
    blocks = [f"Field guide · {criteria.subject} · {criteria.topic}",
              "Discover\n{discover}", "Big idea\n{big_idea}",
              "Figure 1 · {figure_title}\nA. {step_a}\nB. {step_b}\nC. {step_c}\n{caption}",
              "Worked example\n{worked_example}", "Your turn\n{directions}"]
    blocks = [block.format(**fields) for block in blocks]
    seen = set()
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or set(item) != {"question", "hint"}:
            raise ValueError()
        question = clean(item["question"], 650)
        hint = clean(item["hint"], 300)
        if question.casefold() in seen:
            raise ValueError()
        seen.add(question.casefold())
        blocks.append(f"{i}. {question}\nHint · {hint}")
    blocks.extend(["Remember\n"+fields["remember"], "Further reading\n"+further_reading(criteria)])
    instructions = "\n\n".join(blocks)
    if len(instructions.encode("utf-16-le"))//2 > 11500:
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
                          headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"]},timeout=55)
        result.raise_for_status()
        choice=result.json()["choices"][0]
        if choice["finish_reason"]!="stop" or choice["message"].get("refusal"):
            raise ValueError()
        output=json.loads(choice["message"]["content"])
        private = [row.pop("private_answer", None) for row in output["items"]]
        draft=render(output,data)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise HTTPException(503,"Could not generate a draft. Your existing work is unchanged.") from None
    if authorize(area,group,auth)!=user:
        raise HTTPException(403,"Access changed.")
    # Never embed a proposed key in the authoring response or learner content.
    if all(isinstance(v, str) and 0 < len(v.strip()) <= 500 and len(v.splitlines()) == 1
           for v in private):
        try:
            remember_generated(user,area,group,draft["instructions"],private)
        except Exception:
            # A cache miss must not discard a completed draft or cause another paid request.
            import logging
            logging.getLogger(__name__).warning("Private key unavailable. Manual approval still available.")
    return draft


@router.get("/learning-catalog/{area}")
def catalog(area:Literal["classroom","therapy"]):
    """Public educational content only. No group, participant or provider state."""
    return learning_catalog(area)


@router.get("/assignment-drafts/options/{area}")
def options(area:Literal["classroom","therapy"], response:Response):
    response.headers["Cache-Control"]="no-store"
    return {"enabled":configured(),"subjects":SUBJECTS[area],"levels":LEVELS[area],"formats":FORMATS,
            "supports":SUPPORTS,"counts":COUNTS,"difficulties":list(POINTS),
            "curriculum":CURRICULUM[area],"age_bands":AGE_BANDS[area],"difficulty_points":POINTS}


@router.post("/classroom/classes/{class_id}/ai-draft")
def lesson(class_id:str,data:Criteria,response:Response,authorization:str=Header(None)):
    return generate("classroom",class_id,data,response,authorization)


@router.post("/therapy-practice/programs/{program_id}/ai-draft")
def practice(program_id:str,data:Criteria,response:Response,authorization:str=Header(None)):
    return generate("therapy",program_id,data,response,authorization)


@router.get("/learning-catalog/{area}/activities")
def built_in_activities(area:Literal["classroom","therapy"], subject:str, topic:str,
                        age_band:str, difficulty:str):
    from verifyd_learning import activities
    try:
        return activities(area=area,subject=subject,topic=topic,age_band=age_band,difficulty=difficulty)
    except ValueError:
        raise HTTPException(422, "Choose one of the available options.") from None
