# Crash countermeasure agent

An AI agent that looks at an intersection in Chicago, finds the main crash problem, and suggests a safety fix from published studies. It asks an engineer when an important fact is missing.

**The question behind the project:** does an AI agent give better advice than a simple rule without AI?

**Short answer:** for the rules in this project, yes. In a blind comparison, I preferred the first suggestion of the agent in 17 of 19 cases. The result has clear limits, and they are described below.

![Blind rating](figures/05_blind_rating.png)

## How it works

![The agent loop](figures/03_agent_loop.png)

- **The language model** chooses the next question.
- **Python code** counts crashes, compares each study with the place, and calculates the benefit. The model cannot change the data.
- **An engineer** answers questions about facts that are not in the data, for example how the left-turn signal works today.
- **A checker** refuses a report if a benefit number does not come from a tool, a study was not read, or a study does not fit the place.

## Results

### 1. Blind rating at 19 intersections (notebook 05)

At 25 new intersections, the agent and a strong rule without AI suggested a fix. At 6 places, both chose the same fix. I rated the other 19 pairs myself. I have a degree in civil engineering and study transportation engineering. Both suggestions had the same form and a random order, so I did not know which one came from the agent.

| | Agent | Rule without AI |
|---|---|---|
| I would follow it first | **17** | 2 |
| I could defend it | **17 of 19** | 4 of 19 |

If both were equally good, a result this clear would happen by chance in less than 0.1% of cases.

### 2. Automatic checks at 25 other intersections (notebook 04)

At each place, the agent received four different (simulated) answers about the left-turn signal. With repeated runs, this gives 120 runs with a small model (`gpt-6-luna`).

![How often does the advice have a known problem?](figures/04_problems.png)

| What was measured | Agent | Careful rule without AI |
|---|---|---|
| Suggests to rebuild the whole intersection, or red-light enforcement where red-light running is rare | 1% | 88% |
| Suggests a fix that does not match the left-turn signal of today | 0 of 72 cases | never uses this fact |
| Advice changes when the engineer gives another answer | 24 of 25 places | never |
| Misses the crash type that injures the most people | 35% | 0% (by design) |
| Same first fix when the run is repeated | 7 of 10 places | always |
| Cost of all 120 runs | less than 0.50 US dollars | 0 |

### 3. Side effects

A fix can help one crash type and harm another. For example, red-light cameras reduced angle crashes by 25% in one study, and the same study found 15% more rear-end crashes.

![Side effects](figures/05_side_effects.png)

In notebook 04, the agent named only 2 of 65 known side effects. After I added them to the tools and to the checker, it named 23 of 23. The checker enforces this, so it shows that the system works, and not that the model became more careful.

## What these results do not prove

- **I am the only rater, and I also built the project.** Another engineer can have another opinion.
- **The rule repeats itself.** It suggested double left-turn lanes in 13 of the 19 pairs and lost 12 of them. In the other 6 pairs, the agent won 5, which is too few for a clear result.
- **Automatic checks are not enough.** After notebook 04, a rule of about 15 lines had no problem in any check, and at 3 of 25 places its "fix" was a driveway near the corner. This is why the project needed a person.
- **The answers about the left-turn signal are simulated,** and all places are busy signals in Chicago. The advice is not for the real places.

## Mistakes that shaped the project

| Mistake | What changed |
|---|---|
| One report promised 15.7 fewer crashes per year. In the study, crashes fell by 38% with the fix, but also by 37% at places without it. After the correction, 0.7 remain. The model had read this and did not mention it. | Code now corrects such studies before the model sees them. |
| A report did not mention strong studies that spoke against its advice. | The tool shows contrary studies, and the checker refuses a report without them. |
| The agent suggested cameras many times and almost never mentioned more rear-end crashes. | The tool calculates the added crashes per year, and the checker asks for them. |
| The first tests passed although these problems were there. | The worst mistakes were found by reading reports, so the evaluation now includes a person. |

The lesson: if something is important and code can do it, code should do it. The model should only do the part that needs judgment.

## Notebooks

| Notebook | Question |
|---|---|
| [01_check_data](notebooks/01_check_data.ipynb) | Can we trust the data? It has five traps, for example an airport address that looks like the most dangerous intersection. |
| [02_simple_rule](notebooks/02_simple_rule.ipynb) | How good is a rule without AI? |
| [03_agent](notebooks/03_agent.ipynb) | How do Python functions become tools for an agent? |
| [04_test](notebooks/04_test.ipynb) | Is the agent better at places that it has never seen? |
| [05_blind_test](notebooks/05_blind_test.ipynb) | Whose advice does an engineer prefer, without knowing who wrote it? |

The folder `runs` contains every step of the agent runs from notebooks 03 to 05 and my ratings, so you can read them without an API key. The page `rate_pairs.html` shows the pairs that I rated.

## Run it yourself

1. Install the libraries: `pip install -r requirements.txt` (used with Python 3.12)
2. Create a folder `Data` and save these files in it:

| Save as | Content | Source |
|---|---|---|
| `85ca-t3if.csv` | Crashes in Chicago since January 2022 | [Download](https://data.cityofchicago.org/resource/85ca-t3if.csv?$where=crash_date%3E%272022-01-01%27&$limit=2000000) from the Chicago Data Portal |
| `68nd-jvt3.csv` | Vehicles in these crashes | [Download](https://data.cityofchicago.org/resource/68nd-jvt3.csv?$select=crash_record_id,unit_no,unit_type,travel_direction,maneuver&$where=crash_date%3E%272022%27&$limit=2000000) from the Chicago Data Portal |
| `cmfclearinghouse.csv` | Published effects of safety fixes | [Download](https://cmfclearinghouse.fhwa.dot.gov/cmf_datacsv.php?file=cmfclearinghouse.csv) from the CMF Clearinghouse (FHWA) |

3. Run the notebooks in order. Notebooks 01 and 02 need no API key.
4. For notebooks 03 to 05, create a file `.env` with the line `OPENAI_API_KEY=your key`. They load the saved runs if these are present, so running them again costs almost nothing.

Notebooks 03 and 04 were run with an earlier version of the tools. To repeat their exact numbers, use the [first version of this repository](https://github.com/HamidrezaAmin/crash-countermeasure-agent/tree/711023f6da4c2131027978c8d3f69cac2334b40d).

The city updates the crash data every day, so new downloads give slightly different numbers. The results here use data up to December 2026.

## Who did what

I chose the project, ran every notebook, and rated the advice in the blind comparison. An AI assistant (Claude) wrote most of the code and the explanations.

Hamid R. Amin
