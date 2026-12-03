import csv
import time

import rag


def main():
    rag.DEBUG = False
    col = rag.build_index(rag.load_docs())

    with open("eval_set.csv", newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    passed = 0
    start = time.time()
    for case in cases:
        text, _ = rag.answer(col, case["question"])
        ok = any(e.lower() in text.lower() for e in case["expected"].split("|"))
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['question']}")
        if not ok:
            print(f"      got: {text[:150]}")

    secs = time.time() - start
    print(f"\n{passed}/{len(cases)} passed ({passed / len(cases):.0%}) using {rag.MODEL}, {secs:.0f}s")


if __name__ == "__main__":
    main()
