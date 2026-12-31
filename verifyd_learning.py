"""Original, non-clinical learning materials shared by both assignment composers.

No account data, records, instructions from a user or model output enter these
builders. A band controls reading load, never account permissions or points.
"""
import json
from pathlib import Path
from random import SystemRandom

POINTS = {"Introductory": 1, "Standard": 2, "Advanced": 3, "Challenge": 5}
GAMES = {"match": "Clue hunt", "reverse": "Reverse match",
         "repair": "Spot the mix-up", "code": "Crack the code"}
ACTIVITIES = ["Solve the clues", "Make a clue book", "Fix the mix-ups", "Build a puzzle"]
BANDS = {
    "classroom": ["K-2", "3-5", "6-8", "9-12", "Adult", "Custom"],
    "therapy": ["Early childhood (3–5)", "School age (6–12)", "Teens (13–17)", "Adults (18+)", "Older adults"],
}
# Retain age filters already used by the shared games browser as well.
GAME_BANDS = ["4–6", "7–9", "10–13", "14–17", "18+"]
_DATA = {a: json.loads(Path(__file__).with_name(f"learning_{a}.json").read_text(encoding="utf-8"))
         for a in BANDS}
_RNG = SystemRandom()


def curriculum(area):
    return {subject: list(topics) for subject, topics in _DATA[area].items()}


def audience_bands(area):
    return list(BANDS[area])


def learning_catalog(area):
    return {"subjects": curriculum(area), "age_bands": audience_bands(area),
            "game_bands": GAME_BANDS, "difficulty_points": POINTS, "games": GAMES,
            "activities": ACTIVITIES, "total_steps": 4, "pass_threshold": 3}


def _deck(area, subject, topic, age_band, difficulty):
    if area not in BANDS or difficulty not in POINTS:
        raise ValueError("Unknown curriculum or difficulty")
    if age_band not in BANDS[area] and age_band not in GAME_BANDS:
        raise ValueError("Unknown learning band")
    pairs = _DATA[area].get(subject, {}).get(topic)
    if not pairs:
        raise ValueError("Unknown subject or topic")
    tier = list(POINTS).index(difficulty)
    # Never assume that older adults want more or less assistance.
    index = (GAME_BANDS if age_band in GAME_BANDS else BANDS[area]).index(age_band)
    if age_band in ("Adults (18+)", "Older adults", "Adult", "18+"):
        index = 3
    if age_band == "Custom":
        index = 1
    # Vary vocabulary, number of linked ideas, and reasoning independently of speed.
    high = min(6, 3 + index + (tier >= 2 and index > 0))
    low = min(high-3, max(0, index-1))
    return pairs[low:high], tier, index


def _question(deck, mode, tier, anchor):
    remaining = [item for item in deck if item != anchor]
    b, c = _RNG.sample(remaining, 2)
    triple = [anchor, b, c]
    terms = [p[0] for p in triple]
    hints = [p[1] for p in triple]
    # Two different traps. All three options are generated from distinct cards.
    if mode == "match":
        if tier == 0:
            prompt, choices = f"Which card fits this clue?\n{hints[0]}", terms[:]
        elif tier == 1:
            prompt = f"Rule out the card for “{hints[1]}”. Which card fits “{hints[0]}”?"
            choices = terms[:]
        elif tier == 2:
            prompt = f"Match the two clues in order.\n1. {hints[0]}\n2. {hints[1]}"
            choices = [f"{terms[i]} → {terms[j]}" for i, j in [(0,1),(1,0),(0,2)]]
        else:
            prompt = f"Read these clues, then give the answers in reverse order.\n1. {hints[1]}\n2. {hints[2]}\n3. {hints[0]}"
            choices = [" → ".join(terms[i] for i in order) for order in [(0,2,1),(1,2,0),(0,1,2)]]
    elif mode == "reverse":
        if tier == 0:
            prompt = f"Find the clue for “{terms[0]}”."
        elif tier == 1:
            prompt = f"The card changed from “{terms[1]}” to “{terms[0]}”. Which clue belongs on the new card?"
        elif tier == 2:
            stack = _RNG.sample(terms, 3)
            prompt = f"Cards: {' / '.join(stack)}. Remove “{terms[2]}” and “{terms[1]}”. Which clue is left?"
        else:
            # Vary which position is requested, independently of answer order.
            seq = _RNG.choice([(0,1,2),(2,0,1),(1,2,0)])
            wanted = ('last', 'first', 'middle')[seq.index(0)]
            prompt = ("Start in order: " + " | ".join(terms[i] for i in seq) +
                      f". Swap the first two, then swap the last two. Which clue fits the {wanted} card?")
        choices = hints[:]
    elif mode == "repair":
        if tier == 0:
            prompt = f"The label “{terms[1]}” is wrong. Replace it.\n{hints[0]}"
            choices = terms[:]
        elif tier == 1:
            # Shuffle card positions so a displayed position cannot reveal the answer.
            order = _RNG.sample(range(3),3)
            labels = [1,0,2]
            prompt = ("Two labels have been swapped. What label belongs on the first card?\n" +
                      "\n".join(f"{n+1}. {terms[labels[j]]} — {hints[j]}" for n,j in enumerate(order)))
            choices = [terms[j] for j in order]
        elif tier == 2:
            prompt = "Only one pair is correct. Which one?"
            choices = [f"{terms[i]} — {hints[j]}" for i, j in [(0,0),(1,2),(2,1)]]
        else:
            wrong = _RNG.choice([(0,1), (0,2), (1,2)])
            order = list(range(3))
            i, j = wrong
            order[i], order[j] = j, i
            prompt = "Swap two labels to fix all three cards. Which two?\n" + "\n".join(
                f"{k+1}. {terms[k]} — {hints[order[k]]}" for k in range(3))
            choices = [f"{i+1} and {j+1}" for i,j in [wrong]+[ij for ij in [(0,1),(0,2),(1,2)] if ij != wrong]]
    else:
        digits = _RNG.sample(range(1, 10), 3)
        key = "   ".join(f"{terms[i]} = {digits[i]}" for i in _RNG.sample(range(3), 3))
        order = [0,1,2][:min(tier+1,3)]
        _RNG.shuffle(order)
        rule = "Use the key in order." if tier < 3 else "Use the key, then move the first digit to the end."
        prompt = f"{rule}\n{key}\n" + "\n".join(f"• {hints[i]}" for i in order)
        if tier == 3:
            order = order[1:] + order[:1]
        if tier == 0:
            choices = [str(d) for d in digits]
        else:
            x,y = order[:2]
            choices = [" ".join(str(digits[i]) for i in seq) for seq in
                       [order,[y,x]+order[2:], [x,2] if tier == 1 else [x,order[2],y]]]
    answer = choices[0]
    _RNG.shuffle(choices)
    # Do not reveal a three-card deck to the player before round two.
    explanation = "Correct choice: " + answer + "."
    return {"prompt":prompt, "choices":choices, "correct":choices.index(answer), "explanation":explanation}


def game_rounds(*, area, subject, topic, age_band, difficulty, game):
    if game not in GAMES:
        raise ValueError("Unknown game")
    deck, tier, _ = _deck(area, subject, topic, age_band, difficulty)
    picks = _RNG.sample(deck, min(4,len(deck)))
    questions = [_question(deck, game, tier, anchor) for anchor in picks]
    if len(picks) < 4:
        # Review a small deck from another angle. Repair a clue rather
        # than choosing the same correctly labelled pair a second time.
        mode = {"reverse": "match", "match": "reverse",
                "repair": "reverse", "code": "code"}[game]
        recap = _question(deck, mode, tier, picks[0])
        recap["prompt"] = "Bonus review · " + recap["prompt"]
        questions.append(recap)

    # The same problem with shuffled choices is still the same problem.
    # Conversely, a generic prompt may introduce entirely different pairs.
    def signature(q):
        return q["prompt"].removeprefix("Bonus review · "), tuple(sorted(q["choices"]))

    seen = set()
    for n, question in enumerate(questions):
        for _ in range(8):
            if signature(question) not in seen:
                break
            question = _question(deck, game, tier, picks[n % len(picks)])
        if signature(question) in seen:
            # Deterministic fallback for symmetrical swaps or repeated codes.
            # Each anchor yields a distinct clue even for a three-card deck.
            for anchor in picks:
                question = _question(deck, "match", tier, anchor)
                if signature(question) not in seen:
                    question["prompt"] = "Bonus review · " + question["prompt"]
                    break
        questions[n] = question
        seen.add(signature(question))
    return questions


def _choice(values):
    return " ".join(f"{chr(65+i)}) {value}" for i,value in enumerate(values))


def activities(*, area, subject, topic, age_band, difficulty):
    """Four stable, ready-to-assign Field guides with in-book answer controls."""
    deck, tier, band = _deck(area, subject, topic, age_band, difficulty)
    terms = [t for t,_ in deck]
    sample, clue = deck[0]
    framing = ("Listen to a clue. Point, speak or choose a card." if band == 0 else
               "Help a partner solve a card puzzle. Look for the detail that matters." if band == 1 else
               "Check a set of study cards for a partner. Notice which details change the answer." if band == 2 else
               "Prepare a clear reference guide for someone new to the topic. Check every link.")
    scaffold = ("Use the example and the cards.", "Use the clues to explain a choice.",
                "Connect two clues and check another possible answer.",
                "Compare alternatives. Change a clue and explain what changes.")[tier]
    access = " Use speech, text, pointing or a communication board. You can skip a prompt." if area == "therapy" else ""
    if age_band == "Older adults":
        framing = "Create a collection of clues to share at a community activity. Check each description for clarity."
    if age_band == "Custom":
        framing = "Choose a way to show how the clues and cards fit together. Work at your own pace."
    if age_band == "9-12":
        framing = "Peer review a study set. Look for clues that separate similar answers."
    assignments = []
    for k, label in enumerate(ACTIVITIES):
        blocks = [f"Field guide · {subject} · {topic}", f"Discover\n{framing}",
                  f"Big idea\nEach clue goes with a card. Here is the card bank: {' • '.join(terms)}.",
                  f"Worked example\n“{clue}” goes with “{sample}”.",
                  "Your turn\n" + ("Choose the card that fits each clue.",
                  "Create clues in your own words, pictures or symbols.",
                  "Find the mistakes in the labels and repair them.",
                  "Make a puzzle for someone else to solve.")[k] + " " + scaffold + access]

        def add(q, hint):
            blocks.append(f"{len(blocks)-4}. {q}\nHint · {hint}")

        for n in range(min(2 + (band >= 2) + (tier >= 1), len(deck)-1)):
            i = n+1
            t,h = deck[i]
            other = terms[(i+1) % len(terms)]
            wrong = terms[i-1]
            options = [t,wrong,other]
            shift = (k+i+tier) % 3
            choices = _choice(options[shift:]+options[:shift])
            if k==0:
                add(f"Which card fits “{h}”? {choices}", "Check each option against the clue.")
            elif k==1:
                add(f"Give a clue for “{t}” without using its name.", f"Try a different way to show “{h}”.")
            elif k==2:
                add(f"Someone put “{wrong}” on “{h}”. Which label fits instead? {choices}",
                    "Look at the two remaining labels.")
            else:
                add(f"Make a two-choice puzzle. Use “{t}” and “{other}”. Give a clue for just one.",
                    f"Use this detail as a starting point: {h}")
        a, b = deck[1], deck[2]
        if tier >= 1:
            add(f"Show one difference between “{a[0]}” and “{b[0]}”.", "Point out a detail in one clue.")
        if tier >= 2:
            add(f"Which goes first for these clues in order: “{b[1]}”, then “{a[1]}”? Explain why the reverse order fails.",
                "Test both orders against both clues.")
        if tier >= 3:
            add(f"Change the clue “{a[1]}” so it selects “{b[0]}” instead. What is the smallest useful change?",
                "Keep only the parts that still fit the new answer.")
            add("Give someone a tempting wrong answer. Show how to rule it out.", "Use a clue as evidence.")
        blocks.append("Remember\nCheck each card against its clue. You may revise a choice before submitting.")
        assignments.append({"title":f"{topic} · {label} · {difficulty}", "instructions":"\n\n".join(blocks),
                            "rank_points":POINTS[difficulty], "difficulty":difficulty})
    return {"activities":assignments}
