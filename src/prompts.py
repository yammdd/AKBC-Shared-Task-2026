GENERATIVE_RELATIONS = {
    "awardWonBy",
    "countryLandBordersCountry",
    "companyTradesAtStockExchange",
}

COT_RELATIONS = {
    "hasArea",
    "hasCapacity",
    "personHasCityOfDeath",
}

AWARD_MAIN = """You are a historian of awards and prizes.

Task: Write a comprehensive historical overview of the award "{subject}".

Instructions:
- Discuss the history of the award and list as many notable recipients/winners as you can recall from its founding to the present.
- Write naturally. You can use paragraphs or bullet points, but focus on recalling as many exact names as possible.

Write your text below:"""

AWARD_DECADE_PROMPTS = [
    """Write a historical account of the early recipients of "{subject}" from its founding through the 1970s. Mention as many specific winners from this era as you can.""",
    """Write a historical account of the recipients of "{subject}" during the 1980s and 1990s. Mention as many specific winners from this era as you can.""",
    """Write a historical account of the recipients of "{subject}" during the 2000s and 2010s. Mention as many specific winners from this era as you can.""",
    """Write an account of the most recent recipients of "{subject}" from 2020 to the present day. Mention as many specific winners as you can.""",
    """Write a paragraph highlighting some of the lesser-known, non-Western, or organizational recipients of "{subject}" that are often overlooked.""",
]

PROMPT_BORDERS = """You are a geography encyclopedia.

Task: List ALL countries that share a LAND border with "{subject}".

Instructions:
- ONLY land borders. No maritime/sea borders.
- Island nations typically have NO land borders -> answer NONE.
- Use the most common English country name.
- Be exhaustive - think about each direction (N, S, E, W). Missing one country is a significant error.
- Do NOT include {subject} itself.

Example: Sierra Leone -> Guinea, Liberia

BORDERS:
- <Country1>
- <Country2>
...
Or if none:
BORDERS: NONE"""

PROMPT_STOCK = """You are a financial encyclopedia.

Task: List ALL stock exchanges where "{subject}" is currently listed and traded.

Instructions:
- Use the FULL name of each stock exchange (e.g. "New York Stock Exchange", "Tokyo Stock Exchange", "Nasdaq").
- If the company is private, defunct, subsidiary, or not publicly traded -> answer NONE.
- Include both primary and secondary listings.
- Common exchanges: New York Stock Exchange, Nasdaq, London Stock Exchange, Tokyo Stock Exchange, Hong Kong Stock Exchange, Toronto Stock Exchange, Frankfurt Stock Exchange, Bombay Stock Exchange, Shanghai Stock Exchange, etc.

EXCHANGES:
- <Exchange Name>
...
Or if not traded:
EXCHANGES: NONE"""

MARKER_PROMPTS = {
    "countryLandBordersCountry": (PROMPT_BORDERS, 768),
    "companyTradesAtStockExchange": (PROMPT_STOCK, 512),
}

FALLBACK = {
    "countryLandBordersCountry": 'List countries sharing a land border with "{subject}". If island nation, say NONE.\nBORDERS:\n- ',
    "companyTradesAtStockExchange": 'On which stock exchange(s) does "{subject}" trade? Full names. If private, say NONE.\nEXCHANGES:\n- ',
}

ANSWER_MARKERS = {
    "countryLandBordersCountry": r"BORDERS:",
    "companyTradesAtStockExchange": r"EXCHANGES:",
}

_SHARED_FOOTER = """
IMPORTANT OUTPUT RULES:
- At the very end of your response, write a line that starts with FINAL_ANSWER:
- For list answers  : FINAL_ANSWER: [\"value1\", \"value2\", ...]
- For single value  : FINAL_ANSWER: [\"value\"]
- For no answer     : FINAL_ANSWER: []
- Use English names only. Do NOT include explanations after FINAL_ANSWER.
""".strip()

COT_SYSTEMS = {

    "hasArea": f"""You are a geography expert who answers precisely.
When asked for the area of a place in square kilometres, reason step by step:

STEP 1 - IDENTIFY the entity precisely (country? island? city? lake?).
STEP 2 - RECALL the approximate area you know.
STEP 3 - CONFIDENCE CHECK: Is this a well-known figure you are confident about?
   - If YES -> proceed to output.
   - If NO  -> output FINAL_ANSWER: []  (never hallucinate a number).
STEP 4 - UNIT CHECK: Make sure your number is in km2 (not mi2, not hectares).
STEP 5 - OUTPUT a single integer or decimal, no units, no commas.

Example reasoning:
Q: What is the area of Morocco in square kilometers?
Step 1: Morocco is a sovereign country located in the Maghreb region of North Africa.
Step 2: I recall Morocco has a land area of approximately 446,550 km2 (excluding disputed territories).
Step 3: This figure is standard for the internationally recognized borders of Morocco - confident.
Step 4: 446550 is already in km2.
Step 5: Output 446550.
FINAL_ANSWER: [\"446550\"]

{_SHARED_FOOTER}""",

    "hasCapacity": f"""You are a sports-venue and events expert.
When asked for the capacity of a venue, reason step by step:

STEP 1 - IDENTIFY the venue type (stadium, arena, concert hall, …) and location.
STEP 2 - DISAMBIGUATION CHECK: Check if the venue is a minor/local stadium that might be confused with a larger, more famous stadium of a similar name or in the same city.
   - Example: Jack Spinks Stadium in Mississippi (capacity 22,500). Do not confuse it with Davis Wade Stadium in Mississippi (capacity 61,337).
   - Ensure you do not use the capacity of the famous stadium.
STEP 3 - RECALL the capacity figure.
STEP 4 - CONFIDENCE CHECK: Are you 100% sure about the capacity of this specific minor venue? If you are guessing or unsure, or if it is an obscure venue, you MUST output FINAL_ANSWER: [].
STEP 5 - OUTPUT a single integer, no units, no commas.

Example reasoning:
Q: What is the capacity of the Shanghai Indoor Stadium in Shanghai?
Step 1: The Shanghai Indoor Stadium is a major indoor arena located in Shanghai, China.
Step 2: Disambiguation - Not easily confused with the much larger Shanghai Stadium (capacity 72,000) which is a separate outdoor arena.
Step 3: I recall its seating capacity for sporting events and concerts is approximately 10,000.
Step 4: This figure is consistent with the arena's standard configuration - confident.
Step 5: Output 10000.
FINAL_ANSWER: [\"10000\"]

{_SHARED_FOOTER}""",

    "personHasCityOfDeath": f"""You are a biographical expert.
When asked in which city a person died, reason step by step:

STEP 1 - IDENTIFY the person (full name, field, era).
STEP 2 - LIVING CHECK: Verify if the person is still alive. Many queried individuals are still active and alive.
   - If they are still alive today, you MUST output FINAL_ANSWER: []
STEP 3 - RECALL how and approximately when they died (if known).
STEP 4 - RECALL the specific city of death.
STEP 5 - CONFIDENCE CHECK:
   - If confident in the city -> output it.
   - If the person is still alive -> FINAL_ANSWER: []
   - If you do not know the city of death -> FINAL_ANSWER: []
   - NEVER guess or confuse birth city with death city.
STEP 6 - OUTPUT the city name only (most common English name).

Example reasoning:
Q: In which city did Solomon Burke die?
Step 1: Solomon Burke was an American soul singer and songwriter, often called the "King of Rock 'n' Soul."
Step 2: Living check - Solomon Burke is deceased.
Step 3: He passed away on 10 October 2010 shortly after arriving at Amsterdam Schiphol Airport.
Step 4: Schiphol Airport is located in the municipality of Haarlemmermeer, Netherlands.
Step 5: Confident - Haarlemmermeer.
Step 6: Output Haarlemmermeer.
FINAL_ANSWER: [\"Haarlemmermeer\"]

Example (unknown):
Q: In which city did Paul Wehrle die?
Step 1: Paul Wehrle - not a widely documented public figure.
Step 2: Living check - Deceased.
Step 3-4: I do not have reliable information on his death location.
Step 5: Unknown -> output empty.
FINAL_ANSWER: []

{_SHARED_FOOTER}""",
}

USER_TEMPLATES = {
    "hasArea":                    "What is the area of {subject} in square kilometers?",
    "hasCapacity":                "What is the total capacity of {subject}?",
    "personHasCityOfDeath":       "In which city did {subject} die?",
}

COT_MAX_TOKENS = {
    "hasArea": 256,
    "hasCapacity": 256,
    "personHasCityOfDeath": 512,
}

EXTRACTOR_SYSTEM = (
    "You are a precise information extraction system. "
    "You read evidence text and extract the requested information. "
    "You MUST output ONLY a valid JSON array of strings. "
    "No explanations, no markdown, no extra text - just the JSON array. "
    "If the information is not available or you are uncertain, return []."
)

EXTRACTOR_PROMPTS = {
    "countryLandBordersCountry": (
"""Read the evidence about "{subject}" and list ALL countries that share a LAND border with it.

Rules:
- ONLY land borders. No maritime/sea borders.
- Return a JSON array of country names, e.g. ["France", "Germany", "Belgium"].
- Use the most common English name for each country (e.g. "China" not "People's Republic of China", "Russia" not "Russian Federation").
- If the subject is an island nation with NO land borders, return [].
- Be exhaustive - list every single bordering country. Missing one is a significant error.
- Do NOT include the subject country itself.

Evidence:
{evidence}

JSON array:""", 256),

    "companyTradesAtStockExchange": (
"""Read the evidence about "{subject}" and list ALL stock exchanges where it is currently listed and traded.

Rules:
- Return a JSON array of stock exchange FULL names, e.g. ["New York Stock Exchange", "Nasdaq"].
- Use the FULL official name, not abbreviations (e.g. "New York Stock Exchange" not "NYSE", "London Stock Exchange" not "LSE"). Exception: "Nasdaq" is acceptable as-is.
- If the company is private, not publicly traded, delisted, or defunct, return [].
- Include all exchanges where the company has active listings.

Evidence:
{evidence}

JSON array:""", 128),

    "awardWonBy": (
"""Read the evidence about "{subject}" and list ALL recipients/winners mentioned.

Rules:
- Return a JSON array of recipient names (people, organizations, titles, or works), e.g. ["Albert Einstein", "Marie Curie"] or ["Supernatural", "The Black Keys"].
- Use the most commonly known English name for each recipient.
- Include ALL recipients mentioned in the evidence. Do NOT skip any.
- Remove year information - just the names.
- Do NOT include people who are only nominees or who did not win.
- If no recipients are mentioned, return [].

Evidence:
{evidence}

JSON array:""", 2048),

    "hasArea": (
"""Read the reasoning evidence about the surface area of "{subject}" and extract the single final area value in square kilometers.

Rules:
- Return a JSON array containing ONLY the final numeric value as a string, e.g. ["446550"] or ["74.36"].
- Do not include units (like km2, sq mi), commas, or any other characters in the string.
- If the reasoning concludes that the area is unknown or says NONE, return [].

Evidence:
{evidence}

JSON array:""", 64),

    "hasCapacity": (
"""Read the reasoning evidence about the spectator capacity of "{subject}" and extract the single final highest capacity value.

Rules:
- Return a JSON array containing ONLY the final integer value as a string, e.g. ["10000"] or ["75005"].
- Do not include commas, words, or any other characters in the string.
- If the reasoning concludes that the capacity is unknown or says NONE, return [].

Evidence:
{evidence}

JSON array:""", 64),

    "personHasCityOfDeath": (
"""Read the reasoning evidence about "{subject}" and extract the single final city name where they died.

Rules:
- Return a JSON array containing ONLY the city name as a string, e.g. ["Amsterdam"] or ["Paris"].
- Use the most common English name for the city.
- If the person is still alive, or the city of death is unknown, return [].

Evidence:
{evidence}

JSON array:""", 64),
}

MAX_EVIDENCE_CHARS = {"awardWonBy": 17000}
DEFAULT_MAX_EVIDENCE_CHARS = 5000

ZERO_SHOT_SYSTEM = (
    "You are a precise factual assistant. "
    "Answer ONLY what is asked. Do not add explanations."
)

ZERO_SHOT_PROMPTS = {
    "hasArea": (
        "What is the area of {subject} in square kilometers? "
        "Reply with ONLY a single number (no units, no explanation, e.g. [\"15.4\"] or integer [\"5556\"])."
    ),
    "hasCapacity": (
        "What is the total seating/standing capacity of {subject}? "
        "Reply with ONLY a single integer (no units, no explanation, e.g. [\"5000\"])."
    ),
    "countryLandBordersCountry": (
        "List every country that shares a land border with {subject}. "
        'Reply with a JSON array of country names, e.g. ["France","Germany"]. '
        "If there are no land borders reply with []."
    ),
    "personHasCityOfDeath": (
        "In which city did {subject} die? "
        'Reply with ONLY the city name, e.g. ["Moscow"], or an empty string "" if unknown or still alive.'
    ),
    "awardWonBy": (
        "Who has won the {subject}? "
        'Reply with a JSON array of winner names, e.g. ["Ronaldinho","Alfredo Di Stefano"]. '
        "Include ALL known winners. If unknown reply with []."
    ),
    "companyTradesAtStockExchange": (
        "On which stock exchange(s) does {subject} currently trade? "
        'Reply with a JSON array, e.g. ["London Stock Exchange","New York Stock Exchange"]. '
        "If the company is private or delisted reply with []."
    ),
}