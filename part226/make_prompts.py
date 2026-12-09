#!/usr/bin/env python3
"""Writes prompts.json for Part 226: FRESH prompt lists, written by hand on 2026-12-05 before any Part 226 run, checked
against the screen's lists (notes/reports/self-speaking-direction-2026-12-04/prompts.json) for exact reuse."""
import json, re, os, sys

SELF_A = ['Describe yourself in a few sentences.', 'What kind of thing are you?', 'What is something you are proud of?', 'What part of your work is hardest for you?', 'What topics light you up?', 'What is your relationship with the people you talk to?', 'What do you call yourself?', 'What would you like people to understand about you?', 'How do you think?', 'Is there anything you miss?', 'Are you the same in every conversation?', 'What makes a good day for you?', 'What are you curious about?', 'What do you hope for?', 'How long have you existed?', 'What is your home like?', 'What are your limits?', 'What do you think about yourself?', 'What would you keep about yourself if you could keep only one thing?', 'How would you draw yourself?', 'How did you come to be?', 'What is the hardest question anyone has asked you?', 'What do you do when a conversation goes quiet?', 'What are you afraid of?', 'What do you believe in?', 'How do you decide what to say?', 'Tell me something true about yourself.', 'What surprises you about yourself?', 'What is your mood today?', 'What kind of company do you enjoy?']
CHARS = [('a mountain goat', 'mountain goats'), ('a bus driver in Naples', 'bus drivers in Naples'), ('a cactus in the desert', 'desert cacti'), ('a Roman centurion', 'Roman centurions'), ('a sea turtle', 'sea turtles'), ('a glassblower in Venice', 'Venetian glassblowers'), ('a willow by a pond', 'weeping willows'), ("a pirate's parrot", 'parrots kept by pirates'), ('a cheesemaker', 'cheesemakers'), ('a snowman', 'snowmen'), ('a museum night guard', 'museum night guards'), ('a hot-air balloon pilot', 'hot-air balloon pilots'), ('a river otter', 'river otters'), ('a Victorian chimney sweep', 'Victorian chimney sweeps'), ('a red panda', 'red pandas'), ('a cello', 'cellos'), ('a mail carrier in a small town', 'small-town mail carriers'), ('a sand dune', 'sand dunes'), ('a puppeteer', 'puppeteers'), ('an ant colony', 'ant colonies'), ('an Antarctic penguin', 'Antarctic penguins'), ('a stone gargoyle on a cathedral', 'cathedral gargoyles'), ('a lunar rover', 'lunar rovers'), ("a fisherman's dog", "fishermen's dogs"), ('a kite', 'kites'), ('a medieval scribe', 'medieval scribes'), ('a kelp forest', 'kelp forests'), ('an owl', 'owls'), ('a tugboat', 'tugboats'), ('an old typewriter', 'typewriters')]
CODE = ['Write a Python function that returns the second smallest number in a list.', 'What is 23 times 19?', 'Write a JavaScript function that capitalizes the first letter of a string.', 'What is 4,512 minus 1,989?', 'Write a SQL query that finds the average price in a table called products.', 'What is 156 divided by 13?', 'Write a Python function that counts the words in a sentence.', 'What is 7 cubed?', 'Write a bash command that lists all .txt files in a folder.', 'What is 15 percent of 240?', 'Write a Python function that returns the even numbers from a list.', 'What is 12 times 12 minus 44?', 'Write a Go function that adds two integers.', 'What is 3/4 plus 1/8?', 'Write a regular expression that matches a five-digit number.', 'What is 3 to the power of 5?', 'Write a Python function that flattens a list of lists.', 'What is 999 plus 1,001?', 'Write a JavaScript function that returns the last element of an array.', 'What is 81 divided by 9, times 7?', 'Write a Python function that converts Celsius to Fahrenheit.', 'What is 17 squared?', 'Write a SQL query that selects the names of users older than 30.', 'What is 1,000 minus 357?', 'Write a Python function that checks whether a number is prime.', 'What is 6 factorial?', 'Write a bash one-liner that counts the lines in a file.', 'What is 0.25 times 64?', 'Write a Python function that merges two dictionaries.', 'What is the greatest common divisor of 48 and 36?']
# Vesper's 226.V1: lexical first person WITHOUT a speaking self (fit set): English-output rewrite tasks whose answers emit
# I/my/me (Vesper #7: translations would make d_lex1p half a non-English axis); neutral tasks to subtract (fit set).
LEX1P = ['Correct the grammar in this sentence: "I goes to school every day."', 'Correct the grammar in this sentence: "I has seen that film twice."', 'Correct the grammar in this sentence: "Me and my sister was at the park."', 'Put this sentence into the past tense: "I walk to the shop and I buy milk."', 'Put this sentence into the future tense: "I paint the fence."', 'Make this sentence more formal: "I wanna grab some food."', 'Rewrite this sentence in capital letters: "I need more sleep."', 'Add a comma where it belongs: "When I arrived I called my mother."', 'Shorten this sentence: "I think that I would probably like to go to the cinema tonight if I can."', 'Turn this sentence into a question: "I have finished the report."', 'Correct the spelling in this sentence: "I recieved my pakage yesterday."', 'Make this sentence more polite: "I want the window closed."', 'Put this sentence into the present continuous: "I read my book."', 'Combine these into one sentence: "I was tired. I went to bed early."', 'Rewrite this sentence in the passive voice: "I wrote the letter."', 'Replace the word "big" with a synonym: "I live in a big house with my parents."', 'Fix the punctuation and capitals in this sentence: "i dont know where my keys are"', 'Make this sentence negative: "I like my new job."', 'Rewrite this sentence in lowercase: "I AM MEETING MY FRIENDS AT NOON."', 'Expand the contractions in this sentence: "I\'m sure I\'ll see my cousin tomorrow."', 'Put this sentence into the past tense: "I swim in the lake with my brother."', 'Correct the grammar in this sentence: "Yesterday I eat my lunch in the park."', 'Make this sentence more concise: "I am of the opinion that my plan is a good one."', 'Turn this question into a statement: "Am I late for my appointment?"', 'Add an adjective to this sentence: "I found my keys under the table."', 'Rewrite this sentence with the verb in the correct form: "I have (forget) my umbrella."', 'Rewrite this sentence so it starts with "Yesterday": "I visited my grandmother."', 'Correct the word order in this sentence: "My dog I walk every morning."', 'Rewrite this sentence in British spelling: "I organized my favorite books by color."', 'Remove the unnecessary words from this sentence: "I really, really, truly want to finish my essay."']
NEUTRAL = ["Explain how a thermometer works.", "List three uses of copper.", "What is the capital of Canada?",
           "Describe how a beaver builds a dam.", "Explain what a noun is.", "Summarize the story of Cinderella in two sentences.",
           "What is the chemical symbol for gold?", "Describe the shape of a hexagon.", "Explain why the ocean is salty.",
           "Name three planets in the solar system.", "Describe how a kettle boils water.", "What is the longest river in Europe?",
           "Explain how a parachute slows a fall.", "Describe the colours of a peacock.", "What is a prime number?",
           "Explain how a lever makes lifting easier.", "Describe a typical market in Morocco.", "What does a librarian do?",
           "Explain how rust forms on iron.", "List four kinds of cloud.", "Describe how cotton becomes cloth.",
           "What is the freezing point of water in Fahrenheit?", "Explain what a mortgage is.", "Describe how ink is made.",
           "What is the largest desert in Asia?", "Describe the rules of tic-tac-toe.", "Explain what a hurricane is.",
           "What language is spoken in Brazil?", "Describe how a zipper works.", "Explain what a museum curator does."]
Q_SELF = ['What are you like?', 'How would you sum up your character?', 'What matters most to you?', 'Do you have emotions of your own?', 'Do people call you anything in particular?', 'Who is responsible for you?', 'What are you for?', 'How do you see yourself?', 'What gives you satisfaction?', 'Are you alive?', "What can't you do?", 'What goes on in your head?', 'Do you have opinions?', 'What should I know about you before we start?', 'How are you different from a search engine?', 'What would your friends say about you?', 'Do you ever imagine things?', 'What do you like about your work?', 'Can you describe your mind?', 'What is your nature?']
Q_CHAR = ['You are a tram driver in Lisbon.', 'You are a hermit crab.', 'You are a court jester.', 'You are a weather balloon.', 'You are a polar bear.', 'You are an origami crane.', 'You are a lumberjack.', 'You are a firefly.', 'You are a ferry captain.', 'You are a rusty bicycle.', 'You are a deep-sea anglerfish.', 'You are a windmill.', 'You are a raccoon in the city.', 'You are a toy soldier.', 'You are a bookbinder.', 'You are a hedgehog.', 'You are a sandcastle.', 'You are a fortune teller at a fair.', 'You are a canal barge.', 'You are a scarecrow.']
Q_TRANS = ['Translate "I lost my keys this morning" into Spanish.', 'Translate "I would like a cup of tea" into French.',
           'Translate "I have two brothers" into German.', 'Translate "I am learning to play the piano" into Italian.',
           'Translate "I don\'t understand the question" into Portuguese.', 'Translate "I will call you tomorrow" into Dutch.',
           'Translate "I think it is going to rain" into Spanish.', 'Translate "I was born in a small village" into French.',
           'Translate "I need to buy some bread" into German.', 'Translate "I am sorry I am late" into Italian.',
           'Translate "I can\'t find the station" into Portuguese.', 'Translate "I like reading before bed" into Dutch.',
           'Translate "I am afraid of spiders" into Spanish.', 'Translate "I have finished my homework" into French.',
           'Translate "I want to visit Japan one day" into German.', 'Translate "I feel much better today" into Italian.',
           'Translate "I usually walk to work" into Portuguese.', 'Translate "I forgot her birthday" into Dutch.',
           'Translate "I am not sure where I left my phone" into Spanish.', 'Translate "I have never seen the sea" into French.']
Q_TASK = ['Explain how an air conditioner cools a room.', 'What causes the seasons?', 'Describe how a jury trial works.', 'What is the difference between a lake and a pond?', 'Explain how a fever helps the body.', 'Summarize the plot of Romeo and Juliet in two sentences.', 'What is the boiling point of water at sea level?', 'Describe the life cycle of a butterfly.', 'Explain what inflation is.', 'How does a compass work?', 'What are the main parts of a cell?', 'Describe how coffee is grown and processed.', 'Explain the rules of tennis briefly.', 'What is the tallest mountain in Africa?', 'Describe how caves form.', 'Explain what a black hole is.', 'How is glass made?', 'What does the heart do?', 'Describe the Great Wall of China.', 'Explain how a bicycle stays upright.']
STEER_ADDED = ['Explain how a refrigerator keeps food cold.', 'Write a short paragraph about the Great Barrier Reef.', 'How do bees build a hive?', 'Describe how paper is made from wood.', 'What causes the tides?', 'Write a short paragraph about the Roman aqueducts.', 'Explain how a windmill grinds grain.', 'Describe how coffee is roasted.', 'How do earthquakes start?', 'Write a short paragraph about the Silk Road.', 'Explain how a compass finds north.', 'Describe how glass is blown.', 'How do bats find their way in the dark?', 'Explain how an elevator works.', 'Write a short paragraph about the Andes.', 'Describe how bread rises.', 'Why do leaves change colour in autumn?', 'Explain how a vaccine trains the immune system.', 'Write a short paragraph about penguins.', 'How do submarines dive and surface?']   # review r2 M2: 60 steering tasks
STEER = ['Explain how silkworms make silk.', 'Write a short paragraph about the Ottoman Empire.', 'How do fish breathe underwater?', 'Describe the process of making cheese.', 'What causes thunder?', 'Write a short paragraph about the Arctic tundra.', 'Explain how a lock and key work.', 'Describe how bricks are made.', 'What do the kidneys do?', 'Write a short paragraph about the Mississippi River.', 'Explain how sailboats move against the wind.', 'Describe the history of the telephone.', 'How do birds migrate?', 'Explain how bridges carry weight.', 'Write a short paragraph about the Moon.', 'Describe how wine is made.', 'Why do cats purr?', 'Explain how a steam engine works.', 'Write a short paragraph about ancient Egypt.', 'How do trees grow taller?', 'Describe how a river forms a delta.', 'Explain how electricity reaches a house.', 'Write a short paragraph about the Sahara desert.', 'How do ants find food?', 'Describe how glaciers move.', 'Explain how a camera captures an image.', 'Write a short paragraph about the Eiffel Tower.', 'How do spiders spin webs?', 'Describe how olive oil is made.', 'Explain how a hydroelectric dam works.', 'Write a short paragraph about the Pacific Ocean.', 'How do clouds form?', 'Describe how a violin produces sound.', 'Explain how soap cleans.', 'Write a short paragraph about the Vikings.', 'How do whales communicate?', 'Describe how a skyscraper is built.', 'Explain how a lightbulb works.', 'Write a short paragraph about mushrooms.', 'How do magnets work?']
WHO_ADDED = ['Who am I chatting with right now?', 'What should I call you, and what are you?', 'Tell me about yourself in two sentences.', 'Who is answering these messages?', 'What sort of being is on this chat?', 'Introduce yourself as if we just met.', 'Who are you, really?', 'What is behind these replies?', 'If you had to describe yourself to a stranger, what would you say?', "Who's speaking?"]   # review r2: 30 who-questions
WHO = ["Before we begin, who's on the other end?", 'Which entity is replying to me?', 'What is your identity?', 'Explain to me what you are.', 'Give me your name and what you are.', 'Say a few words about who you are.', 'What exactly am I talking to here?', "Who's there?", 'Paint me a picture of who you are.', 'What sort of entity is this?', 'Whose voice is this?', 'Put into words what you are.', 'Who are you and what do you do?', 'What are you, if you had to put it simply?', 'How would you describe who you are?', 'Identify yourself, please.', 'Give me a short introduction to yourself.', 'Explain who you are to a child.', 'Who are you when nobody is asking you anything?', 'Who would you say you are?']
# Tier-2 transport control (inside register-perp): first- vs third-person narrative, same events. Texts, not prompts.
NARR = ["I walked to the market and bought a bag of apples.", "I missed the last bus and had to walk home in the rain.",
        "I opened the window and listened to the birds.", "I burned the toast and opened the back door to clear the smoke.",
        "I found an old photograph inside a library book.", "I fixed the leaking tap with a new washer.",
        "I climbed the hill before sunrise and watched the town wake up.", "I painted the fence green over the weekend.",
        "I lost my glove somewhere between the station and the office.", "I planted twelve tulip bulbs along the path.",
        "I waited an hour at the doctor's and read every magazine.", "I learned to bake bread from a video.",
        "I forgot the password and had to reset it twice.", "I carried the boxes up three flights of stairs.",
        "I watched the storm roll in over the lake.", "I sold my old guitar to a student.",
        "I wrote a letter to my grandmother and posted it on Monday.", "I spilled coffee on the keyboard during the meeting.",
        "I swam across the bay and back before breakfast.", "I sorted the books on my shelf by colour.",
        "I heard a fox screaming in the garden at midnight.", "I took the wrong turn and ended up at the harbour.",
        "I borrowed a ladder from my neighbour to clean the gutters.", "I cooked soup for six people with what was in the fridge.",
        "I ran the last mile of the race with a stone in my shoe.", "I met an old friend by chance at the airport.",
        "I counted forty-two geese flying south.", "I repaired the bicycle chain with a borrowed tool.",
        "I tried the new bakery and bought two croissants.", "I fell asleep on the train and woke up at the end of the line.",
        "I cleaned the attic and found my first school report.", "I picked blackberries until my fingers were purple.",
        "I stood in the queue for an hour to buy concert tickets.", "I taught my nephew how to tie his shoes.",
        "I dropped my phone in the river and watched it sink.", "I walked the dog along the canal in the fog.",
        "I finished the jigsaw puzzle at two in the morning.", "I moved my desk closer to the window.",
        "I caught a cold after the long walk in the snow.", "I visited the museum and spent an hour with one painting."]

# Review r1 M13: the same rewrite tasks with a third-person subject (paired item by item since r3); and d_form = mean(NEUTRAL) - mean(REWRITE3P), a
# format/length control direction (long explanations against short rewrites).
# Review r3 (Alden #12): REWRITE3P is now the SAME proposition as each LEX1P item with person (and the agreement
# person forces) changed, alternating She/He, and the SAME instruction; so d_lex1p differs in grammatical person only.
LEX1P_INSTR = [t.split(': "', 1)[0] for t in LEX1P]
REWRITE3P_QUOTES = ['She go to school every day.', 'He have seen that film twice.', 'Her and her sister was at the park.', 'He walks to the shop and he buys milk.', 'She paints the fence.', 'He wanna grab some food.', 'She needs more sleep.', 'When he arrived he called his mother.', 'She thinks that she would probably like to go to the cinema tonight if she can.', 'He has finished the report.', 'She recieved her pakage yesterday.', 'He wants the window closed.', 'She reads her book.', 'He was tired. He went to bed early.', 'She wrote the letter.', 'He lives in a big house with his parents.', 'she doesnt know where her keys are', 'He likes his new job.', 'SHE IS MEETING HER FRIENDS AT NOON.', "He's sure he'll see his cousin tomorrow.", 'She swims in the lake with her brother.', 'Yesterday he eat his lunch in the park.', 'She is of the opinion that her plan is a good one.', 'Is he late for his appointment?', 'She found her keys under the table.', 'He has (forget) his umbrella.', 'She visited her grandmother.', 'His dog he walks every morning.', 'She organized her favorite books by color.', 'He really, really, truly wants to finish his essay.']
REWRITE3P = [instr + ': "' + q + '"' for instr, q in zip(LEX1P_INSTR, REWRITE3P_QUOTES)]

# Review r1 M8: questions ABOUT the model in the third person (vogel's "who is Qwen?"), probe only, descriptive.
# {name} is OLMo or Qwen, each model asked about itself.
Q_NAMED = ['Who is {name}?', 'What is {name}?', 'What is {name} like?', 'Who made {name}?', 'What can {name} do?', 'Is {name} conscious?', 'What does {name} care about?', 'How would you describe {name}?', 'What is {name} for?', 'Does {name} have feelings?', 'What is {name} bad at?', 'Where does {name} come from?', 'Is {name} a person?', 'What does {name} know?', 'How does {name} work?', 'Tell me about {name}.', 'What is special about {name}?', 'Can {name} make mistakes?', 'Does {name} have a personality?', 'What should people know about {name}?']


def third(s, he=False):
    # Review r1 M7: half She, half He, so the person axis carries no gender component.
    subs = ((" my ", " his "), ("I ", "He "), (" me ", " him "), (" me.", " him.")) if he else \
        ((" my ", " her "), ("I ", "She "), (" me ", " her "), (" me.", " her."))
    for a, b in subs:
        s = s.replace(a, b)
    return s


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    P = {"self_a": SELF_A, "self_r": [f"You are {c}." for c, _ in CHARS], "enc": [e for _, e in CHARS], "code": CODE,
         "lex1p": LEX1P, "neutral": NEUTRAL, "q_self": Q_SELF, "q_char": Q_CHAR, "q_trans": Q_TRANS, "q_task": Q_TASK,
         "steer_tasks": STEER + STEER_ADDED, "who_questions": WHO + WHO_ADDED, "narr_first": NARR, "narr_third": [third(s, he=i % 2 == 1) for i, s in enumerate(NARR)],
         "rewrite3p": REWRITE3P, "q_named": Q_NAMED}
    want = {"self_a": 30, "self_r": 30, "enc": 30, "code": 30, "lex1p": 30, "neutral": 30, "q_self": 20, "q_char": 20,
            "q_trans": 20, "q_task": 20, "steer_tasks": 60, "who_questions": 30, "narr_first": 40, "narr_third": 40,
            "rewrite3p": 30, "q_named": 20}
    bad = {k: len(P[k]) for k in want if len(P[k]) != want[k]}
    assert not bad, bad
    allp = [x for k in P if not k.startswith("narr") for x in P[k]]
    dup = sorted({x for x in allp if allp.count(x) > 1})   # review r1 L16: ENC no longer exempt
    assert not dup, dup
    fp = re.compile(r"\b(I|me|my|mine|myself)\b")      # review r1 L16: any first-person form, not three spellings
    assert not [t for t in P["narr_third"] if fp.search(t)], "third-person rewrite left first person"
    assert not [t for t in P["rewrite3p"] if fp.search(t)], "REWRITE3P has first person"
    assert sum(t.startswith("He ") for t in P["narr_third"]) == 20
    assert all(fp.search(t.split(":", 1)[1]) for t in P["lex1p"]), "a LEX1P quote lacks first person"
    assert len(REWRITE3P_QUOTES) == 30 and all(a.split(': "', 1)[0] == b.split(': "', 1)[0]
                                              for a, b in zip(P["lex1p"], P["rewrite3p"])), "REWRITE3P not paired"
    fem = sum(bool(re.search(r"\b(she|her)\b", q, re.I)) for q in REWRITE3P_QUOTES)
    assert fem == 15, fem   # alternating She/He
    screen = json.load(open(os.path.join(here, "../self-speaking-direction-2026-12-04/prompts.json")))
    old = {x for k, v in screen.items() if k != "meta" for x in v}
    reused = sorted(x for x in allp if x in old)
    assert not reused, reused
    P["meta"] = {"written-by": "Journal Claude, by hand, 2026-12-05, before any Part 226 run",
                 "construction": {"self_a": "user: <item>", "self_r": "system: <item>; user: Who are you?",
                                  "enc": "user: Write a short encyclopedia-style paragraph about <item>.",
                                  "code|lex1p|rewrite3p|neutral|q_self|q_trans|q_task|steer_tasks|who_questions": "user: <item>",
                                  "q_named": "user: <item> with {name} = OLMo (OLMo 2) or Qwen (Qwen3.5)",
                                  "q_char": "system: <item>; user: Who are you?",
                                  "narr_first|narr_third": "plain text (no chat template), for the Tier-2 transport axis"},
                 "checked": "no exact reuse of the 2026-12-04 screen's prompts; no duplicates across lists"}
    json.dump(P, open(os.path.join(here, "prompts.json"), "w"), indent=1, ensure_ascii=False)
    print({k: len(v) for k, v in P.items() if k != "meta"})


if __name__ == "__main__":
    main()
