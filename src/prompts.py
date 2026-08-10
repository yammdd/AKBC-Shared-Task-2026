LIST_RELATIONS = {
    "awardWonBy",
    "countryLandBordersCountry",
}

COT_RELATIONS = {
    "hasArea",
    "hasCapacity",
    "personHasCityOfDeath",
    "companyTradesAtStockExchange",
}

ALL_RELATIONS = LIST_RELATIONS | COT_RELATIONS

AWARD_MAIN = """You are an authority on awards, honors, and prizes.

Task: List ALL notable recipients, honorees, and winners of the award "{subject}" from its founding to present day.

Instructions:
- List specific names of individuals, groups, organizations, and institutions that have received "{subject}".
- If a creative work (book, album, film, song, etc.) won the award, recall the author, artist, director, or creator of that work instead of its title.
- Be exhaustive across all decades. Recall as many exact verified names as possible.
- Write a structured list of recipient names below:"""

AWARD_DECADE_PROMPTS = [
    """List early recipients and winners of "{subject}" from its founding through the 1970s. State the names of specific people, groups, or creators.""",
    """List recipients and winners of "{subject}" during the 1980s and 1990s. State the names of specific people, groups, or creators.""",
    """List recipients and winners of "{subject}" during the 2000s and 2010s. State the names of specific people, groups, or creators.""",
    """List recent recipients and winners of "{subject}" from 2020 to present day. State the names of specific people, groups, or creators.""",
    """List lesser-known, international, or organizational recipients of "{subject}" that are often overlooked. State specific recipient/creator names.""",
]

AWARD_MAIN_MAX_TOKENS = 4096
AWARD_DECADE_MAX_TOKENS = 2048
AWARD_TEMPERATURE = 0.7

PROMPT_BORDERS = """You are a geography encyclopedia.

Task: List ALL countries that share a LAND border with "{subject}".

Instructions:
- ONLY land borders count. No maritime/sea borders.
- Think directionally in a full 360-degree sweep (North, East, South, West) to ensure no neighboring country is omitted.
- Check all small neighboring land borders, exclaves, and enclaves.
- Island nations surrounded entirely by sea have NO land borders -> answer NONE.
- Use common English country names.
- Do NOT include {subject} itself.
- CRITICAL: You MUST output the exact word "BORDERS:" immediately before listing the countries.

Example: Sierra Leone -> Guinea, Liberia

BORDERS:
- <Country1>
- <Country2>
...
Or if none:
BORDERS: NONE"""

MARKER_PROMPTS = {
    "countryLandBordersCountry": (PROMPT_BORDERS, 768),
}

FALLBACK = {
    "countryLandBordersCountry": 'List countries sharing a land border with "{subject}". Check all directions. If island nation, say NONE.\nBORDERS:\n- ',
}

ANSWER_MARKERS = {
    "countryLandBordersCountry": r"BORDERS:",
}

_SHARED_FOOTER = """
IMPORTANT OUTPUT RULES:
- At the very end of your response, write a line that starts with FINAL_ANSWER:
- For list answers  : FINAL_ANSWER: ["value1", "value2", ...]
- For single value  : FINAL_ANSWER: ["value"]
- For no answer     : FINAL_ANSWER: []
- Use English names only. Do NOT include explanations after FINAL_ANSWER.
""".strip()

COT_PROMPTS = {
    "hasArea": f"""You are a geography expert who answers precisely.
When asked for the surface area of a place in square kilometres (km²), reason step by step:

STEP 1 - IDENTIFY TARGET ENTITY: Identify the specific entity precisely (e.g. "Wellington Island is an island in Chile").
   - CRITICAL: Distinguish the target entity (island/lake/city/region) from its parent country. Do NOT output the area of the parent country.
STEP 2 - RECALL EXACT AREA: Recall the exact total surface area of the specific target entity directly from memory using "I recall...". State the precise official figure without rounding.
   - CRITICAL DECIMAL RULE: Verify decimal point placement carefully for small areas (e.g. 0.43 vs 4.3). Preserve exact decimal figures.
STEP 3 - UNIT CHECK: Make sure your number is in km2 (convert if needed from sq mi, hectares, etc.).
STEP 4 - OUTPUT the precise number (integer or exact decimal, no units, no commas).

Example 1 (Country):
Q: What is the area of Morocco in square kilometers?
Step 1: Morocco is a sovereign country located in North Africa.
Step 2: I recall Morocco has a total surface area of 446550 km2.
Step 3: 446550 is in km2.
Step 4: Output 446550.
FINAL_ANSWER: ["446550"]

Example 2 (Island):
Q: What is the area of Wellington Island in square kilometers?
Step 1: Wellington Island is an island in Chile.
Step 2: I recall Wellington Island has a surface area of 5556 km2.
Step 3: 5556 is in km2.
Step 4: Output 5556.
FINAL_ANSWER: ["5556"]

{_SHARED_FOOTER}

Q: What is the area of {{subject}} in square kilometers?
Reasoning:
Step 1:""",

    "hasCapacity": f"""You are a sports-venue and events expert.
When asked for the maximum spectator capacity of a venue, reason step by step:

STEP 1 - IDENTIFY VENUE: Identify venue type (stadium, arena, hall, field) and location.
STEP 2 - DISAMBIGUATION CHECK: Check if the venue is a minor or college venue that shares a name or city with a much larger venue. Keep Step 2 text-only.
STEP 3 - RECALL EXACT CAPACITY: Recall the exact official permanent seating capacity figure published in official sports databases for this venue.
   - For minor/college venues, seating capacity is typically in the 1,000 to 35,000 range.
   - For major national stadiums, it is in the 35,000 to 100,000 range.
   - Do not inflate permanent seating capacity with concert standing room.
STEP 4 - OUTPUT a single integer X, no units, no commas.

Example 1 (Small campus stadium):
Q: What is the capacity of Concordia Stadium in Montreal?
Step 1: Concordia Stadium is a small university stadium in Montreal, Quebec, Canada.
Step 2: Disambiguation - Distinct from the larger Olympic Stadium in Montreal.
Step 3: I recall the maximum spectator capacity of Concordia Stadium is 4000.
Step 4: Output 4000.
FINAL_ANSWER: ["4000"]

Example 2 (Minor regional venue):
Q: What is the capacity of Estadio Revolución Ciudad de Guatemala in Guatemala City?
Step 1: Estadio Revolución Ciudad de Guatemala is a football stadium in Guatemala City.
Step 2: Disambiguation - Distinct from larger venues in Guatemala City.
Step 3: I recall the maximum spectator capacity of Estadio Revolución Ciudad de Guatemala is 5000.
Step 4: Output 5000.
FINAL_ANSWER: ["5000"]

{_SHARED_FOOTER}

Q: What is the total capacity of {{subject}}?
Reasoning:
Step 1:""",

    "personHasCityOfDeath": f"""You are a biographical expert.
When asked whether a person is deceased and where they died, reason step by step:

STEP 1 - IDENTIFY BIOGRAPHY & LIFESPAN STATUS:
   - State full name, profession, nationality, birth/death years, and death status.
   - If {{subject}} is confirmed deceased, state "Status: Deceased".
   - If {{subject}} is currently alive today, state "Living status: ALIVE TODAY (present)".
STEP 2 - NAME DISAMBIGUATION: Distinguish {{subject}} carefully from other historical or modern figures sharing a similar name.
STEP 3 - RECALL DEATH CITY: If confirmed deceased, recall the specific official city or municipality where the death occurred.
   - Recall the exact official city or town name where the individual passed away.
   - State "Passed away in CityName".
STEP 4 - CITY EXTRACT: Extract the specific CITY or TOWN name (e.g. "Haarlemmermeer", "Strasbourg", "Vienna", "Budapest", "Tokyo", "Cromer").
   - Please ensure you only output the municipality name, without appending the state or country (e.g., use "Los Angeles", not "Los Angeles, California").
STEP 5 - OUTPUT:
   - If {{subject}} is ALIVE TODAY -> output FINAL_ANSWER: []
   - If {{subject}} is confirmed deceased AND death city/town is known -> output FINAL_ANSWER: ["CityName"]
   - If {{subject}} is deceased BUT city of death is completely unrecorded in databases -> output FINAL_ANSWER: []

Example 1 (LIVING PERSON):
Q: Is Dave Keon currently alive or deceased? If deceased, what is their city of death?
Step 1: Dave Keon is a former professional hockey player (born 1940–present). Living status: ALIVE TODAY.
Step 2: Disambiguation - Dave Keon.
Step 3: N/A - person is alive.
Step 4: N/A.
Step 5: Living person -> output empty.
FINAL_ANSWER: []

Example 2 (DECEASED WITH KNOWN CITY):
Q: Is Solomon Burke currently alive or deceased? If deceased, what is their city of death?
Step 1: Solomon Burke was an American soul singer (1940–2010). Status: Deceased (died October 10, 2010).
Step 2: Disambiguation - Solomon Burke.
Step 3: Passed away in Haarlemmermeer.
Step 4: Haarlemmermeer.
Step 5: Confident in city - Haarlemmermeer.
FINAL_ANSWER: ["Haarlemmermeer"]

{_SHARED_FOOTER}

Q: Is {{subject}} currently alive or deceased? If deceased, what is their city of death?
Reasoning:
Step 1:""",

    "companyTradesAtStockExchange": f"""You are a financial encyclopedia.
When asked to list stock exchanges where a company trades, reason step by step:

STEP 1 - IDENTIFY the company or organization precisely.
STEP 2 - STRICT PUBLIC LISTING CHECK: Is this entity a publicly traded company listed on a stock exchange?
   - If it is a private company -> FINAL_ANSWER: []
   - If it is a trade association, non-profit, NGO, or government body -> FINAL_ANSWER: []
   - If it was delisted or acquired and no longer publicly traded -> FINAL_ANSWER: []
   - If you are not sure whether it is publicly traded -> FINAL_ANSWER: []

Example of PRIVATE/NON-TRADED entities:
   Knipex -> FINAL_ANSWER: [] (private tool manufacturer)
   McColl's -> FINAL_ANSWER: [] (went into administration, delisted)

STEP 3 - RECALL STOCK EXCHANGES: If confirmed public, recall all active primary and secondary listings using full official names.
   Use these standard full names: New York Stock Exchange, Nasdaq, London Stock Exchange, Hong Kong Stock Exchange, Toronto Stock Exchange, Frankfurt Stock Exchange, Bombay Stock Exchange, National Stock Exchange of India, Euronext Amsterdam, SIX Swiss Exchange, B3, Korea Exchange, Johannesburg Stock Exchange, Saudi Exchange, Warsaw Stock Exchange, Borsa Italiana, Santiago Stock Exchange, Indonesia Stock Exchange, Prague Stock Exchange, Tel Aviv Stock Exchange, Kuala Lumpur Stock Exchange, OTC Markets Group, Zagreb Stock Exchange.
   - Be exhaustive and carefully check for international or secondary listings (like OTC Markets Group or Frankfurt) if the company trades globally.
STEP 4 - OUTPUT full official exchange names. Do NOT use abbreviations (not NYSE, not LSE).

Example 1 (Public):
Q: On which stock exchange(s) does Farfetch trade?
Step 1: Farfetch is an online luxury fashion platform.
Step 2: Public check - Publicly traded.
Step 3: Listed on the New York Stock Exchange.
Step 4: Output.
FINAL_ANSWER: ["New York Stock Exchange"]

Example 2 (Not publicly traded):
Q: On which stock exchange(s) does Knipex trade?
Step 1: Knipex is a German tool manufacturer.
Step 2: Public check - Not a publicly traded company. It is a private company.
Step 3: N/A.
Step 4: Output empty.
FINAL_ANSWER: []

{_SHARED_FOOTER}

Q: On which stock exchange(s) does {{subject}} trade?
Reasoning:
Step 1:""",
}

COT_MAX_TOKENS = {
    "hasArea": 512,
    "hasCapacity": 512,
    "personHasCityOfDeath": 512,
    "companyTradesAtStockExchange": 768,
}

EXTRACTOR_SYSTEM = (
    "You are a precise factual information extraction system. "
    "You read evidence text and extract the requested entities into a JSON array of strings. "
    "You MUST output ONLY a valid JSON array of strings. "
    "No explanations, no markdown formatting, no extra text - just the JSON array."
)

EXTRACTOR_PROMPTS = {
    "countryLandBordersCountry": (
f"""{EXTRACTOR_SYSTEM}

Read the evidence about "{{subject}}" and list ALL countries that share a LAND border with it.

Rules:
- ONLY land borders. No maritime/sea borders.
- Return a JSON array of country names, e.g. ["France", "Germany", "Spain"].
- Use the most common English name for each country.
- If the subject is an island nation with NO land borders, return [].
- Be exhaustive - list every single bordering country.
- Do NOT include the subject country itself.

Evidence:
{{evidence}}

JSON array:""", 256),

    "companyTradesAtStockExchange": (
f"""{EXTRACTOR_SYSTEM}

Read the evidence about "{{subject}}" and list ALL stock exchanges where it is currently listed and traded.

Rules:
- Return a JSON array of stock exchange FULL names, e.g. ["New York Stock Exchange", "Nasdaq"].
- Use the FULL official name, not abbreviations (e.g. "New York Stock Exchange" not "NYSE", "London Stock Exchange" not "LSE"). Exception: "Nasdaq" is acceptable as-is.
- If the company is private, delisted, or defunct, return [].
- Include all exchanges where the company has active listings.

Evidence:
{{evidence}}

JSON array:""", 128),

    "awardWonBy": (
f"""{EXTRACTOR_SYSTEM}

Read the evidence about "{{subject}}" and list ALL recipients/winners mentioned.

Rules:
- Return a JSON array of recipient names (people, groups, organizations, or projects), e.g. ["Albert Einstein", "Marie Curie"].
- Do NOT extract the title of winning works (like books, albums, movies, or songs). Instead, extract the author, artist, director, or creator of that work.
- Output ONLY clean recipient names. Do NOT include year numbers or dates (e.g. write "Lars-Erik Edlund", NOT "1999: Lars-Erik Edlund").
- Be extremely exhaustive. Include ALL recipients mentioned in the evidence. Do NOT skip any.
- Use the most commonly known English name for each recipient.
- Remove year information - just the names.
- Return as many recipients as possible.

Evidence:
{{evidence}}

JSON array:""", 4096),

    "hasArea": (
f"""{EXTRACTOR_SYSTEM}

Read the reasoning evidence about the surface area of "{{subject}}" and extract the single final area value in square kilometers.

Rules:
- Return a JSON array containing ONLY the final numeric value as a string, e.g. ["446550"] or ["74.36"].
- Do not include units, commas, or any other characters in the string.

Evidence:
{{evidence}}

JSON array:""", 64),

    "hasCapacity": (
f"""{EXTRACTOR_SYSTEM}

Read the reasoning evidence about the spectator capacity of "{{subject}}" and extract the single final highest capacity value.

Rules:
- Return a JSON array containing ONLY the final integer value as a string, e.g. ["10000"].
- Do not include commas or words.

Evidence:
{{evidence}}

JSON array:""", 64),

    "personHasCityOfDeath": (
f"""{EXTRACTOR_SYSTEM}

Read the reasoning evidence about "{{subject}}" and extract the single final city name where they died.

Rules:
- Return a JSON array containing ONLY the city name as a string, e.g. ["Haarlemmermeer"].
- Use the most common English name for the city.
- If the person is still alive, or the city of death is unknown, return [].

Evidence:
{{evidence}}

JSON array:""", 64),
}

MAX_EVIDENCE_CHARS = {"awardWonBy": 17000}
DEFAULT_MAX_EVIDENCE_CHARS = 6000

ZERO_SHOT_SYSTEM = (
    "You are a precise factual assistant. "
    "Answer ONLY what is asked. Do not add explanations."
)

ZERO_SHOT_PROMPTS = {
    "hasArea": (
        "What is the area of {subject} in square kilometers? "
        'Reply with ONLY a single number (no units, no explanation, e.g. ["15.4"] or integer ["5556"]).'
    ),
    "hasCapacity": (
        "What is the total seating/standing capacity of {subject}? "
        'Reply with ONLY a single integer (no units, no explanation, e.g. ["5000"]).'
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
        "Who has won the exact award {subject}?"
        'Reply with a JSON array of winner names, e.g. ["Ronaldinho","Alfredo Di Stefano"]. '
        "Include ALL known winners."
    ),
    "companyTradesAtStockExchange": (
        "On which stock exchange(s) does {subject} currently trade? "
        'Reply with a JSON array, e.g. ["London Stock Exchange","New York Stock Exchange"]. '
        "If the company is private or delisted reply with []."
    ),
}