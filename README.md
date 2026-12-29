# Crash countermeasure agent

An AI agent that looks at an intersection in Chicago, finds the main crash problem, and suggests a safety fix from published studies. It asks an engineer when an important fact is missing.

**The question behind the project:** does an AI agent give better advice than a simple rule without AI?

**Short answer so far:** it avoids the mistakes of simple rules, but automatic tests cannot show that its advice is better. A blind rating by a transportation engineer is in progress.

![How often does the advice have a known problem?](figures/04_problems.png)

## How it works

![The agent loop](figures/03_agent_loop.png)

- **The language model** chooses the next question.
- **Python code** counts crashes, compares each study with the place, and calculates the benefit. The model cannot change the data.
- **An engineer** answers questions about facts that are not in the data, for example how the left-turn signal works today.
- **A checker** refuses a report if a benefit number does not come from a tool, a study was not read, or a study does not fit the place.

## Results

The agent worked at 25 intersections that were not used to build it. At each place, it received four different (simulated) answers about the left-turn signal. With repeated runs, this gives 120 runs with a small model (`gpt-6-luna`).

| What was measured | Agent | Rule without AI |
|---|---|---|
| Suggests to rebuild the whole intersection, or red-light enforcement where red-light running is rare | 1% | 88% |
| Suggests a fix that does not match the left-turn signal of today | 0 of 72 cases | never uses this fact |
| Advice changes when the engineer gives another answer | 24 of 25 places | never |
| Misses the crash type that injures the most people | 35% | 0% (by design) |
| Same first fix when the run is repeated | 7 of 10 places | always |
| Cost of all 120 runs | less than 0.50 US dollars | 0 |

## What these results do not prove

- **The checks are too easy.** After the test, I wrote a second rule of about 15 lines. It had no problem in any check, and at 3 of 25 places its "fix" was a driveway near the corner. A perfect score in these checks does not mean good advice.
- **The agent did not mention side effects.** It suggested red-light cameras 44 times from one study, because they reduce angle crashes by 25%. The same study found 15% more rear-end crashes, and only 2 of the 44 suggestions mention rear-end crashes.
- **The answers of the engineer are simulated,** and all places are busy signals in Chicago. The advice is not for the real places.

## Mistakes that shaped the project

| Mistake | What changed |
|---|---|
| One report promised 15.7 fewer crashes per year. In the study, crashes fell by 38% with the fix, but also by 37% at places without it. After the correction, 0.7 remain. The model had read this and did not mention it. | Code now corrects such studies before the model sees them. |
| A report did not mention strong studies that spoke against its advice. | The tool shows contrary studies, and the checker refuses a report without them. |
| The first tests passed although both problems were there. | The worst mistakes were found by reading reports, so the evaluation now includes a person. |

The lesson: if something is important and code can do it, code should do it. The model should only do the part that needs judgment.

## Notebooks

| Notebook | Question |
|---|---|
| [01_check_data](notebooks/01_check_data.ipynb) | Can we trust the data? It has five traps, for example an airport address that looks like the most dangerous intersection. |
| [02_simple_rule](notebooks/02_simple_rule.ipynb) | How good is a rule without AI? |
| [03_agent](notebooks/03_agent.ipynb) | How do Python functions become tools for an agent? |
| [04_test](notebooks/04_test.ipynb) | Is the agent better at places that it has never seen? |
| 05 (in progress) | Whose advice does an engineer prefer, without knowing who wrote it? This version also shows side effects. |

The folder `runs` contains every step of the agent runs from notebooks 03 and 04, so you can read them without an API key.

## Run it yourself

1. Install the libraries: `pip install -r requirements.txt` (used with Python 3.12)
2. Create a folder `Data` and save these files in it:

| Save as | Content | Source |
|---|---|---|
| `85ca-t3if.csv` | Crashes in Chicago since January 2022 | [Download](https://data.cityofchicago.org/resource/85ca-t3if.csv?$where=crash_date%3E%272022-01-01%27&$limit=2000000) from the Chicago Data Portal |
| `68nd-jvt3.csv` | Vehicles in these crashes | [Download](https://data.cityofchicago.org/resource/68nd-jvt3.csv?$select=crash_record_id,unit_no,unit_type,travel_direction,maneuver&$where=crash_date%3E%272022%27&$limit=2000000) from the Chicago Data Portal |
| `cmfclearinghouse.csv` | Published effects of safety fixes | [Download](https://cmfclearinghouse.fhwa.dot.gov/cmf_datacsv.php?file=cmfclearinghouse.csv) from the CMF Clearinghouse (FHWA) |

3. Run the notebooks in order. Notebooks 01 and 02 need no API key.
4. For notebooks 03 and 04, create a file `.env` with the line `OPENAI_API_KEY=your key`. They load the saved runs if these are present, so running them again costs almost nothing.

The city updates the crash data every day, so new downloads give slightly different numbers. The results here use data up to December 2026.

## Who did what

I chose the project, ran every notebook, and I rate the advice as a transportation engineer. An AI assistant (Claude) wrote most of the code and the explanations.

Hamid R. Amin
