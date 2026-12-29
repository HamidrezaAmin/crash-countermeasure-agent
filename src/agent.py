"""The agent loop: the model chooses a tool, the code runs it, and a checker accepts or refuses the report."""

import json
import time

import crash_tools as ct

INSTRUCTIONS = """\
You help a traffic engineer to choose a safety fix for one intersection in Chicago.

Work in this order:
1. Find the place and describe its crashes. Choose the main problem from the injuries and from the comparison with other busy signals, not only from the largest number.
2. Look for the reason behind these crashes.
3. Search for fixes against this reason. Some published fixes increase crashes.
4. Read a study before you recommend it, including its comments, and check that it fits the place.
5. Read the strongest studies that speak against your choice, and name them in the report.
6. Ask the engineer if a missing fact can change the recommendation.
7. Submit the report.

Rules:
- Every number comes from a tool. Do not use numbers from your memory.
- If the data does not contain a fact, do not guess it. Write it as an open question.
- A fix makes sense only if the situation before the change in the study is also the situation here.
- If the engineer does not know the situation today, give one option for each likely situation, and say which option belongs to which situation.
- For an unusual place, the only studies that fit can have few stars. Use them if necessary, and call the evidence weak.
- If no study fits, an empty list of recommendations is a good answer.
- Write short sentences in simple English."""


def use_tool(name, arguments, engineer, trace):
    """Run one tool. An error becomes a normal result, so the model can read it and try again."""
    try:
        if name == "ask_engineer":
            return {"answer": engineer(**arguments)}
        if name == "submit_report":
            problems = ct.check_report(arguments, trace)
            return {"accepted": not problems, "problems": problems}
        if name not in ct.FUNCTIONS:
            return {"error": f"There is no tool with the name '{name}'."}
        return ct.FUNCTIONS[name](**arguments)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def describe(arguments):
    """Short text about the inputs of a tool, only for the screen."""
    skip = ("latitude", "longitude", "radius_m", "reason")
    return ", ".join(f"{k}={str(v)[:90]}" for k, v in arguments.items() if k not in skip and v is not None)


def run_agent(client, model, task, engineer, effort="medium", max_steps=30, max_corrections=3, show=True):
    """Let the model work on the task until the checker accepts the report."""
    conversation = [{"role": "user", "content": task}]
    trace, refused = [], 0
    run = {"model": model, "task": task, "status": "stopped: too many steps", "report": None, "trace": trace}
    options = {"reasoning": {"effort": effort}} if effort else {}

    for step in range(1, max_steps + 1):
        # 1. Ask the model for the next step. It reads the whole conversation each time.
        start = time.time()
        response = client.responses.create(model=model, instructions=INSTRUCTIONS, input=conversation, tools=ct.TOOLS,
                                           tool_choice="required", parallel_tool_calls=False, **options)
        seconds = round(time.time() - start, 1)
        conversation += response.output
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            conversation.append({"role": "user", "content": "Please use a tool. Finish the work with submit_report."})

        for call in calls:
            # 2. Run the tool that the model has chosen.
            try:
                arguments = json.loads(call.arguments)
                result = use_tool(call.name, arguments, engineer, trace)
            except json.JSONDecodeError:
                arguments, result = {}, {"error": "The inputs were not valid JSON."}

            # 3. Save the step and send the result back to the model.
            trace.append({"step": step, "tool": call.name, "arguments": arguments, "result": result, "seconds": seconds,
                          "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens,
                          "cached_tokens": getattr(getattr(response.usage, "input_tokens_details", None), "cached_tokens", 0) or 0})
            conversation.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
            if show:
                print(f"{step:>2}. {call.name}({describe(arguments) if call.name != 'submit_report' else ''})")
                for problem in result.get("problems") or ([result["error"]] if "error" in result else []):
                    print("      problem:", problem)

            # 4. Is the report finished?
            if call.name == "submit_report" and "accepted" in result:
                refused += not result["accepted"]
                if result["accepted"] or refused > max_corrections:
                    run["status"] = "accepted" if result["accepted"] else "not accepted"
                    run["report"] = ct.add_facts(arguments, trace)
                    return run
    return run
