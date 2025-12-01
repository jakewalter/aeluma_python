import json
import os

RESULTS_FILE = "parameter_sweep_results.json"

def load_results(filename):
    with open(filename, "r") as f:
        data = json.load(f)
    return data

def summarize_events_refined(results, top_n=10):
    # Only consider entries with 'events_refined' key
    filtered = [r for r in results if 'events_refined' in r]
    if not filtered:
        print("No entries with 'events_refined' found.")
        return
    # Sort by events_refined descending
    sorted_results = sorted(filtered, key=lambda x: x.get("events_refined", 0), reverse=True)
    print(f"Total parameter sets with 'events_refined': {len(filtered)}")
    print(f"Top {top_n} parameter sets by events_refined:")
    for i, entry in enumerate(sorted_results[:top_n]):
        print(f"#{i+1}: Events refined={entry['events_refined']}, Params={entry['params']}")
    # Print the best set
    if sorted_results:
        print("\nBest parameter set (by events refined):")
        print(json.dumps(sorted_results[0], indent=2))
    else:
        print("No results found.")

def main():
    if not os.path.exists(RESULTS_FILE):
        print(f"File not found: {RESULTS_FILE}")
        return
    results = load_results(RESULTS_FILE)
    if not results:
        print("No results in file.")
        return
    summarize_events_refined(results)

if __name__ == "__main__":
    main()
