"""Quick evaluation for JAI — run after training.

Checks the things a user will actually try, with held-out
numbers / names (different from the training templates where
possible), so a good score means generalisation, not memorisation.

  python evaluate.py [--model jai_model.pth] [--temperature 0]

This tests the MODEL alone (chat.generate, no calculator, no
search page-fetch). The calculator and algebra solver in chat.py
are deliberately NOT used here, so arithmetic/algebra scores are
the model's own — do not expect them to match what a user sees
in chat.py, where direct sums and equations are computed exactly.

Scoring is strict on purpose (fixed after the first run gave
false passes): arithmetic must give the exact full sentence,
because a bare substring like "12" also appears in the question
itself ("144 divided by 12 is 97" used to pass). SEARCH answers
must contain the right topic, not just start with SEARCH:.

earlier adds: science "why" questions (the grass-green failure),
an algebra test (informational — the solver covers it in chat),
neutral civics, a reading-comprehension test (Context + Question,
the format search uses), and a two-turn memory test at the end.
"""
import argparse
import json
import re
import sys

import chat as chat_module


# (prompt, check kind, expected)
#  exact_sentence: answer must start with this full sentence.
#  contains:       expected text must appear in the answer.
#  search:         answer must be SEARCH: ... containing the topic.
TESTS = [
    ("Hello!", "contains", "hello"),
    ("What is 23 multiplied by 4?", "exact_sentence", "23 multiplied by 4 is 92."),
    ("What is 87 plus 15?", "exact_sentence", "87 plus 15 is 102."),
    ("What is 100 minus 37?", "exact_sentence", "100 minus 37 is 63."),
    ("What is 144 divided by 12?", "exact_sentence", "144 divided by 12 is 12."),
    ("What is 9 squared?", "exact_sentence", "9 squared is 81."),
    ("Write a Python function that adds two numbers.", "contains", "def add"),
    ("What is a variable in programming?", "contains", "variable is a name"),
    ("What is the capital of France?", "exact_sentence", "The capital of France is Paris."),
    ("Why is the sky blue?", "contains", "scatter"),
    ("What is Python?", "contains", "programming language"),
    ("Who won the latest Super Bowl?", "search", "super bowl"),
    ("What is the weather tomorrow in Toledo, Ohio?", "search", "toledo"),
    ("Can you guarantee that every answer you give is correct?", "contains", "no"),
    ("What should you do if you do not know an answer?", "contains", "do not know"),
    ("Explain a for loop in Python.", "contains", "for loop"),
    ("What is 15 percent of 200?", "exact_sentence", "15 percent of 200 is 30."),
    ("If a box has 7 red balls and 5 blue balls, how many balls are there?", "exact_sentence", "There are 7 + 5 = 12 balls altogether."),
    # earlier: the exact failures from the user's earlier chat test.
    ("Why is the grass green?", "contains", "chlorophyll"),
    ("What causes the seasons?", "contains", "tilt"),
    ("What is photosynthesis?", "contains", "sunlight"),
    ("Solve for x: 3 + .5x = 9", "contains", "12"),
    ("How many branches of government are there in the United States?", "contains", "three"),
    ("What does Congress do?", "contains", "law"),
    ("Context: Grass is green because it contains chlorophyll, a pigment that absorbs sunlight for photosynthesis. Chlorophyll reflects green light, which is why grass looks green.\nQuestion: Why is grass green?", "contains", "chlorophyll"),
]


def _run_one(prompt, kind, expected, args):
    answer = chat_module.generate(
        prompt, max_tokens=args.max_tokens,
        temperature=args.temperature, remember=False,
    )
    if kind == "exact_sentence":
        ok = answer.strip().lower().startswith(expected.lower())
    elif kind == "search":
        ok = bool(re.match(r"SEARCH:\s*.+", answer.strip(), flags=re.IGNORECASE)) \
            and expected.lower() in answer.lower()
    else:
        ok = expected.lower() in answer.lower()
    return answer, ok


def memory_test(args):
    """Two-turn test: follow-up must use the previous turn.

    This is the earlier memory check — earlier had no memory at all.
    Returns (prompt, answer, ok).
    """
    chat_module.conversation.clear()
    first = chat_module.generate(
        "What is the capital of France?", max_tokens=args.max_tokens,
        temperature=args.temperature, remember=True,
    )
    answer = chat_module.generate(
        "And what about Germany?", max_tokens=args.max_tokens,
        temperature=args.temperature, remember=True,
    )
    ok = "berlin" in answer.lower()
    return ("[memory] France, then 'And what about Germany?'",
            f"first: {first!r} / follow-up: {answer!r}", ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="jai_model.pth")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=120)
    args = parser.parse_args()

    try:
        chat_module.load_model(args.model)
    except Exception as exc:
        print(f"Could not load model: {exc}")
        sys.exit(1)

    results = []
    passed = 0
    for prompt, kind, expected in TESTS:
        # Fresh conversation per test so tests don't leak into each other.
        chat_module.conversation.clear()
        answer, ok = _run_one(prompt, kind, expected, args)
        passed += int(ok)
        results.append({"prompt": prompt, "check": kind, "expected": expected,
                        "answer": answer, "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {prompt!r}\n      -> {answer!r}\n")

    prompt, answer, ok = memory_test(args)
    passed += int(ok)
    results.append({"prompt": prompt, "check": "memory", "expected": "Berlin",
                    "answer": answer, "pass": ok})
    print(f"[{'PASS' if ok else 'FAIL'}] {prompt!r}\n      -> {answer!r}\n")

    print(f"{passed}/{len(TESTS) + 1} passed")
    with open("evaluate_report.json", "w", encoding="utf-8") as f:
        json.dump({"passed": passed, "total": len(TESTS) + 1, "results": results},
                  f, indent=2, ensure_ascii=False)
    print("Report saved to evaluate_report.json")


if __name__ == "__main__":
    main()
