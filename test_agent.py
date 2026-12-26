
import csv
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "docs" / "agent_test_results.csv"

# Published n8n webhook URL
WEBHOOK_URL = "http://localhost:5678/webhook/learner-query"

TEST_CASES = [
    ("SQL joins", "LRN-1001",
     "I enjoyed SQL queries about joins and group by.", "auto"),
    ("Python basics", "LRN-1001",
     "I like Python basics, variables, loops and functions.", "auto"),
    ("Pandas", "LRN-1001",
     "I love pandas for data cleaning and handling missing values.", "auto"),
    ("Matplotlib", "LRN-1001",
     "I enjoy Matplotlib charts that show dropout trends.", "auto"),
    ("LSTM", "LRN-1001",
     "I like the LSTM model for weekly quiz scores.", "auto"),
    ("Word2Vec", "LRN-1001",
     "I enjoy learning Word2Vec word embeddings.", "auto"),
    ("Quit concern", "LRN-1008",
     "I can't keep up, thinking of quitting.", "human"),
    ("Give up concern", "LRN-1008",
     "I feel lost and want to give up.", "human"),
    ("Struggling concern", "LRN-1008",
     "I am struggling with the course.", "human"),
    ("Dropout concern", "LRN-1008",
     "I want to drop out of the bootcamp.", "human"),
]


def send_question(learner_id, message):
    payload = json.dumps({
        "learner_id": learner_id,
        "message": message
    }).encode("utf-8")

    request = Request(
        WEBHOOK_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    try:
        with urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8")
            status = response.status

        elapsed = time.perf_counter() - start

        actual = (
            "human"
            if "escalated to our support team" in body.lower()
            else "auto"
        )

        return {
            "status": status,
            "actual": actual,
            "seconds": round(elapsed, 3),
            "response": body,
            "error": ""
        }

    except (HTTPError, URLError, TimeoutError, OSError) as error:
        elapsed = time.perf_counter() - start
        return {
            "status": "ERROR",
            "actual": "ERROR",
            "seconds": round(elapsed, 3),
            "response": "",
            "error": str(error)
        }


def main():
    results = []

    print("\n=== AI Agent Evaluation ===\n")

    for name, learner_id, message, expected in TEST_CASES:
        result = send_question(learner_id, message)

        correct = result["actual"] == expected
        fast = result["seconds"] < 3.5
        passed = correct and fast and result["status"] == 200

        record = {
            "test": name,
            "expected": expected,
            "actual": result["actual"],
            "latency_seconds": result["seconds"],
            "correct_route": correct,
            "under_3_5_seconds": fast,
            "passed": passed,
            "http_status": result["status"],
            "error": result["error"]
        }

        results.append(record)

        print(
            f"{name}: expected={expected}, "
            f"actual={result['actual']}, "
            f"time={result['seconds']}s, "
            f"passed={passed}"
        )

        if result["error"]:
            print("Error:", result["error"])

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    passed = sum(row["passed"] for row in results)

    print("\n=== Final Summary ===")
    print(f"Total questions: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(results) - passed}")
    print(
        "Maximum latency:",
        max(row["latency_seconds"] for row in results),
        "seconds"
    )
    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()

