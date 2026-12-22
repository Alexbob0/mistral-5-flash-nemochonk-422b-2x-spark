"""Example of opt-in greedy file editing via the local 1.1 API. No files are modified."""
import ast
import json
from urllib.request import Request, urlopen

def with_prediction(body, original):
    """Return a shallow copy. Preserve the sampling and reasoning options chosen by the caller."""
    if body.get("temperature") != 0 or body.get("enable_thinking") is not False:
        return dict(body)
    if body.get("tools") or "prediction" in body or not isinstance(original, str):
        return dict(body)
    # This conservative byte cap also keeps the text within 1.1's token budget.
    if not original or len(original.encode("utf-8")) > 16_384:
        return dict(body)
    return dict(body, prediction={"type": "content", "content": original})


def demo():
    source = "\n\n".join(
        f"def normalize_{j}(value):\n    return value * {17+j} + {21+j}" for j in range(8)
    )
    goal = source.replace("value * 20 +", "value * 97 +")
    prompt = (
        "In normalize_3 only, change the multiplier to 97. Return the entire updated "
        "Python file and nothing else, without Markdown.\n" + source
    )
    request = dict(
        model="dgx-spark", messages=[{"role": "user", "content": prompt}],
        temperature=0, top_p=1, seed=2200, enable_thinking=False, max_tokens=256,
        stream=False,
    )
    answers = []
    for body in (request, with_prediction(request, source)):
        raw = json.dumps(body).encode()
        query = Request("http://127.0.0.1:18889/v1/chat/completions", raw,
                        headers={"Content-Type": "application/json"})
        with urlopen(query, timeout=90) as result:
            output = json.load(result)["choices"][0]
        if output["finish_reason"] != "stop":
            raise ValueError("Incomplete response")
        text = output["message"]["content"]
        answers.append(text)
        clean = text.strip().splitlines()
        if clean[0].startswith("```") and clean[-1] == "```":
            clean = clean[1:-1]
        if ast.dump(ast.parse("\n".join(clean))) != ast.dump(ast.parse(goal)):
            raise ValueError("Unexpected edit")
    if answers[0] != answers[1]:
        raise ValueError("Formatting changed")
    print("Both responses are identical. The requested multiplier changed and all other functions are intact.")


if __name__ == "__main__":
    demo()
