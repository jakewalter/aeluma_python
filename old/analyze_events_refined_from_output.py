import json
import os
import re

RESULTS_FILE = "parameter_sweep_results.json"

# Regex to find 'Analysis complete - <number> events found'
EVENTS_RE = re.compile(r"Analysis complete - (\d+) events found")

def load_results(filename):
    with open(filename, "r") as f:
        data = json.load(f)
    return data

def extract_events_refined(entry):
    output = entry.get("output", "")
    match = EVENTS_RE.search(output)
    if match:
        return int(match.group(1))
    return None

def summarize_events_refined_from_output(results, top_n=10):
    enriched = []
    for entry in results:
        n_events = extract_events_refined(entry)
        if n_events is not None:
            enriched.append({
                "events_refined": n_events,
                "params": entry.get("params", {})
            })
    if not enriched:
        print("No entries with 'Analysis complete - <n> events found' found in output.")
        return
    sorted_results = sorted(enriched, key=lambda x: x["events_refined"], reverse=True)
    best = sorted_results[0]
    print(f"Most events found: {best['events_refined']}")
    print("Parameters for best result:")
    print(json.dumps(best['params'], indent=2))

def main():
    if not os.path.exists(RESULTS_FILE):
        print(f"File not found: {RESULTS_FILE}")
        return
    results = load_results(RESULTS_FILE)
    if not results:
        print("No results in file.")
        return
    summarize_events_refined_from_output(results)

if __name__ == "__main__":
    main()
