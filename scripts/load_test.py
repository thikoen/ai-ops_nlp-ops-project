import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx

COMMENTS = [
    "The proposal would be better if it included a clear budget and a deadline.",
    "Please include the original study so readers can check the evidence.",
    "The headline leaves out an important detail: this applies only on weekends.",
    "Improving bus frequency would help more than another advertising campaign.",
    "A useful idea, but the council should explain how maintenance will be funded.",
    "The article should compare prices per square metre instead of total rent.",
    "I agree completely. This is a sensible decision and deserves support.",
    "Well said! I support the new plan for safer pedestrian crossings.",
    "Exactly right. Libraries should remain free for everyone.",
    "This is good news. I fully support the investment in public transport.",
    "I agree with the author that teachers need more support.",
    "Excellent decision. Making the station accessible is long overdue.",
    "Wonderful, another subscription. My wallet was getting far too heavy.",
    "Brilliant! Closing the only bridge will surely make my commute faster.",
    "Great, a smart fridge. Finally my milk can receive software updates.",
    "Of course the solution to traffic is more cars. Genius.",
    "Fantastic, another meeting to discuss why there are too many meetings.",
    "How thoughtful of the airline to charge extra for absolutely everything.",
    "This is outrageous! I am sick of paying more for a worse service!",
    "What a disgrace. These endless excuses make me furious!",
    "Enough is enough! The management has failed us again!",
    "I am absolutely furious about these ridiculous price increases!",
    "This whole mess is unacceptable. Stop wasting our time!",
    "Another broken promise! I am fed up with this nonsense!",
    "I took this train yesterday and arrived twenty minutes late.",
    "When I moved here last year, finding a flat took three months.",
    "My daughter attends that school and enjoys the new science lessons.",
    "I tried the cycle route on Sunday. The last section was still closed.",
    "I have used the library every week since I retired.",
    "Last winter our heating failed, and we waited two days for a repair.",
]


async def run(args):
    statuses, labels, latencies, examples = Counter(), Counter(), [], []
    deadline = time.perf_counter() + args.duration
    started = time.perf_counter()

    async with httpx.AsyncClient(timeout=300) as client:
        async def worker(number):
            index = number
            while time.perf_counter() < deadline:
                comment = COMMENTS[index % len(COMMENTS)]
                index += args.concurrency
                sent = time.perf_counter()
                try:
                    response = await client.post(args.url + "/classify", json={"comment": comment})
                    statuses[str(response.status_code)] += 1
                    if response.status_code == 200:
                        result = response.json()
                        assert result["comment"] == comment
                        assert 0 <= result["score"] <= 1
                        labels[result["label"]] += 1
                        if len(examples) < 10:
                            examples.append(result)
                except (httpx.HTTPError, ValueError, AssertionError) as exc:
                    statuses[type(exc).__name__] += 1
                latencies.append(time.perf_counter() - sent)
                await asyncio.sleep(args.pause)

        await asyncio.gather(*(worker(i) for i in range(args.concurrency)))

    elapsed = time.perf_counter() - started
    ordered = sorted(latencies)
    report = {
        "concurrency": args.concurrency, "requested_duration_seconds": args.duration,
        "elapsed_seconds": round(elapsed, 3), "requests": len(latencies),
        "statuses": dict(statuses), "labels": dict(labels),
        "requests_per_second": round(len(latencies) / elapsed, 3),
        "mean_response_seconds": round(statistics.mean(latencies), 3),
        "p95_response_seconds": round(ordered[min(len(ordered)-1, int(len(ordered)*0.95))], 3),
        "examples": examples,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    if statuses.get("200", 0) != len(latencies):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send concurrent news comments to the classifier")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--pause", type=float, default=0.1)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.duration <= 0 or args.concurrency <= 0 or args.pause < 0:
        parser.error("Duration/concurrency must be positive and pause nonnegative")
    asyncio.run(run(args))
