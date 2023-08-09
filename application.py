import json
import random
from flask import Flask, jsonify, request

application = app = Flask(__name__)

def docs_to_html_list(docs):
    """Make an HTML list of documents"""
    outer_html = "<ul>{}</ul>"
    inner_html = "".join([f"<li>{d}</li>" for d in docs])
    return outer_html.format(inner_html)


@app.route('/api/data', methods=['GET'])
def get_data():
    num_annotations = int(request.args.get('num_annotations', 10))
    cluster_size = int(request.args.get('cluster_size', 5))

    data = load_data_from_file('_survey_data.json')
    data = random.sample(data, k=num_annotations)
    # data is a list of dicts, we want to reformat them for this user
    prepared_data = []
    for row in data:
        intruder_idx = random.randint(0, cluster_size-1)
        true_doc = row.pop(f"doc_{intruder_idx}")
        intruder_doc = row.pop(f"int_{intruder_idx}")
        cluster_html = docs_to_html_list(
            [row[f"doc_{i}"] for i in range(cluster_size) if i != intruder_idx]
        )
        prepared_data.append({
            "cluster_id": row["cluster_id"],
            "cluster_html": cluster_html,
            "true_doc": true_doc,
            "intruder_doc": intruder_doc
        })
    return jsonify(prepared_data)


@app.route('/api/clusters', methods=['GET'])
def get_clusters():
    """
    This does not sample: it returns all cluster/topic data, and the sampling is
    handled on the qualtrics side (distractors, however, are still sampled)
    """
    # url format: /api/clusters?num_words=10&num_exemplars=5&num_questions=5&ex_prob_cutoff=0.5
    num_words = int(request.args.get('num_words', 10)) # words in topic
    num_exs = int(request.args.get('num_exemplars', 5)) # exemplars per cluster
    ex_prob_cutoff = float(request.args.get('ex_prob_cutoff', 0.5))
    num_qs = int(request.args.get('num_questions', 5)) # distractor questions per cluster
    
    use_close = bool(request.args.get('close_distractor', True))

    data = load_data_from_file(f'_cluster_data.json')
    
    prepared_data = []
    for cluster_id, cluster_data in data.items(): # each row is a topic/cluster

        top_words = " ".join(cluster_data["topic_words"][:num_words])
        cluster_html = docs_to_html_list(cluster_data[f"eval_docs_{ex_prob_cutoff}_{num_exs}"])
                
        distractor_html_data = {}
        distractor_order_data = {} # access in qualtrics is sequential, so separate html/order
        for i in range(0, num_qs):
            question_docs = [
                ("target", cluster_data[f"eval_docs_{num_qs}"][i]),
                ("far", random.choice(cluster_data["farthest_distractor_docs"])),
            ]
            if use_close:
                question_docs.append(
                    ("close", random.choice(cluster_data["closest_distractor_docs"]))
                )
            random.shuffle(question_docs)
            distractor_html_data["distractor_html_{i}"] = docs_to_html_list(
                [f"<b> Document {i}</b>: {q}" for i, (_, q) in enumerate(question_docs, start=1)]
            )
            distractor_order_data["distractor_order_{i}"] = [o for o, _ in question_docs]

        prepared_data.append({
            "top_words": top_words,
            "cluster_html": cluster_html,
            **distractor_html_data,
            **distractor_order_data,
            "cluster_id": cluster_id,
        })
    return jsonify(prepared_data)    


@app.route('/api/inferences', methods=['GET'])
def get_pairs():
    num_annotations = int(request.args.get('num_annotations', 10))

    data = load_data_from_file('_inference_survey_data.json')
    data = random.sample(data, k=num_annotations)

    prepared_data = []
    for row in data:
        input, gen = row["input"], row["generation"]
        pair_html = docs_to_html_list([f"<u>Text 1:</u>{input}", f"<u>Text 2:</u>{gen}"])
        prepared_data.append({
            "pair_id": row["pair_id"],
            "pair_html": pair_html,
        })
    return jsonify(prepared_data)



def load_data_from_file(fpath):
    with open(fpath, 'r') as file:
        data = json.load(file)
    return data



if __name__ == '__main__':
    app.run(debug=False)