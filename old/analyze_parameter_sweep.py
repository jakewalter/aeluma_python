import json
import os

RESULTS_FILE = "parameter_sweep_results.json"

def load_results(filename):
    with open(filename, "r") as f:
        data = json.load(f)
    return data

def summarize_results(results, top_n=10):
    # Sort by detections descending
    sorted_results = sorted(results, key=lambda x: x.get("detections", 0), reverse=True)
    print(f"Total parameter sets: {len(results)}")
    print(f"Top {top_n} parameter sets by detection count:")
    for i, entry in enumerate(sorted_results[:top_n]):
        print(f"#{i+1}: Detections={entry['detections']}, Params={entry['params']}")
    # Optionally, print the best set
    if sorted_results:
        print("\nBest parameter set:")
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
    summarize_results(results)

if __name__ == "__main__":
    main()
