import json
import argparse
import warnings

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--generations_file', type=str, required=True)
parser.add_argument('--utterances_file', type=str, required=True)
parser.add_argument('--sentences_file', type=str)
parser.add_argument('--output_file', default="./_survey_data.json", type=str)
parser.add_argument('--num_annotations', default=10, type=int)
parser.add_argument('--cluster_size', default=5, type=int)
args = parser.parse_args()

fpaths = [
    ("generations", args.generations_file),
    ("utterances", args.utterances_file),
    ("sentences", args.sentences_file)
]

survey_data = []
counts = []
c_size = args.cluster_size
# Load and reformat data
for name, fpath in fpaths:
    if fpath is None:
        continue
    with open(fpath, 'r') as f:
        data = json.load(f)
    
    # Flatten data
    counts.append(len(data))
    for cluster_id, data in data.items():
        docs = {f"doc_{i}": doc for i, doc in enumerate(data['comments'][:c_size])}
        # don't always have enough filtered data
        if "farthest_samples_filtered" not in data:
            warnings.warn(f"Missing filtered data for {name}_{cluster_id}")
            data["farthest_samples_filtered"] = []
        intruder_data = data['farthest_samples_filtered'] + data['farthest_samples']
        intruders = {f"int_{i}": doc for i, doc in enumerate(intruder_data[:c_size])}
        survey_data.append({"cluster_id": f"{name}_{cluster_id}", "type": name, **docs, **intruders})

assert len(set(counts)) == 1, "All data files must have the same number of clusters"

# Write to file
with open(args.output_file, 'w') as f:
    json.dump(survey_data, f, indent=2)

# Write out the "Merge and Loop" csv of pointers
if args.num_annotations == -1:
    pd.DataFrame([
        [row["cluster_id"]] + [f"${{e://Field/{i}.{key}}}" for key in row.keys() if key != "cluster_id"]
        for i, row in enumerate(survey_data)
    ]).to_csv("_loop_and_merge.csv", index=False, header=False)

    print("Field map in qualtrics questions:")
    print(", ".join(f"{k}: ${{lm://Field/{i+1}}}" for i, k in enumerate(survey_data[0].keys())))
else:
    # Write out the "Merge and Loop" csv of pointers
    keys=["cluster_html", "true_doc", "intruder_doc"]
    pd.DataFrame([
        [f"${{e://Field/{i}.{key}}}" for key in keys]
        for i in range(args.num_annotations)
    ]).to_csv("_loop_and_merge.csv", index=False, header=False)

    print(", ".join(f"{k}: ${{lm://Field/{i+1}}}" for i, k in enumerate(keys)))