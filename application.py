import json
import random
import boto3
from collections import Counter
from flask import Flask, jsonify, request

application = app = Flask(__name__)

# initialize the S3 client
s3 = boto3.client('s3')
BUCKET_NAME = "elasticbeanstalk-us-east-1-218873361869"


def save_obj_to_s3(obj, s3_key):
    """Save an object to S3 as a JSON file"""
    obj_json = json.dumps(obj)
    s3.put_object(Bucket=BUCKET_NAME, Key=s3_key, Body=obj_json)


def load_obj_from_s3(s3_key):
    """Load a json file from S3"""
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=s3_key)
    return json.loads(obj['Body'].read().decode('utf-8'))


def docs_to_html_list(docs, li_style=""):
    """Make an HTML list of documents"""
    outer_html = "<ul>{}</ul>"
    inner_html = "".join([f"<li {li_style}>{d}</li>" for d in docs])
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
    # url format: /api/clusters?num_words=10&num_exemplars=5&num_questions=5&ex_prob_cutoff=0.5&close_distractor=True
    num_words = int(request.args.get('num_words', 10)) # words in topic
    num_exs = int(request.args.get('num_exemplars', 5)) # exemplars per cluster
    ex_prob_cutoff = float(request.args.get('ex_prob_cutoff', 0.5))
    num_qs = int(request.args.get('num_questions', 5)) # distractor questions per cluster
    
    use_close = bool(request.args.get('close_distractor', True))

    data = load_data_from_file(f'_wiki_topic_eval_data.json')
    
    prepared_data = []
    for cluster_id, cluster_data in data.items(): # each row is a topic/cluster

        top_words = " ".join(cluster_data["topic_words"][:num_words])

        cluster_html = docs_to_html_list(
            cluster_data[f"exemplar_docs_{ex_prob_cutoff}_{num_exs}"],
            li_style='style="margin: 15px;"'
        )

        distractor_data = {}
        # want to show in a random order
        rand_idxs = random.sample(range(num_qs), k=num_qs)
        for i, idx in enumerate(rand_idxs):
            question_docs = [
                ("target", cluster_data[f"eval_docs_{num_qs}"][idx]),
                ("far", random.choice(cluster_data["farthest_distractor_docs"])),
            ]
            if use_close:
                question_docs.append(
                    ("close", random.choice(cluster_data["closest_distractor_docs"]))
                )
            random.shuffle(question_docs)
            distractor_data[f"distractor_idx_{i}"] = idx
            doc_html = [f"<b>Document {i}</b>: {q}" for i, (_, q) in enumerate(question_docs, start=1)]
            distractor_data[f"distractor_html_{i}"] = docs_to_html_list(doc_html, li_style='style="margin: 15px;"')
            distractor_data[f"distractor_prob_{i}"] = cluster_data[f"eval_probs_{num_qs}"][idx]
            distractor_data[f"distractor_order_{i}"] = ",".join([o for o, _ in question_docs])

        prepared_data.append({
            "cluster_id": cluster_id,
            "top_words": top_words,
            "cluster_html": cluster_html,
            **distractor_data,
        })
    return jsonify(prepared_data)


@app.route("/api/cluster_pairs", methods=["GET"])
def get_cluster_pairs():
    """Sample a cluster pair for ranking"""
    # url format: /api/cluster_pairs?num_words=10&num_exemplars=5&num_questions=6&ex_prob_cutoff=0.5
    num_words = int(request.args.get('num_words', 15)) # words in topic
    num_exs = int(request.args.get('num_exemplars', 5)) # exemplars per cluster
    ex_prob_cutoff = float(request.args.get('ex_prob_cutoff', 0.5))
    num_qs = int(request.args.get('num_questions', 6)) # distractor questions per cluster
    pair_id = request.args.get('pair_id', None) # distractor questions per cluster
    
    try:
        counts = load_obj_from_s3("_counts.json")
    except s3.exceptions.NoSuchKey:
        counts = {}
    
    # TODO: option to override id
    data = load_data_from_file("_cluster_pair_data.json")
    # want to have even sampling, so get cluster with the fewest counts, breaking ties randomly
    if pair_id is None:
        pair_id = min(data, key=lambda x: counts.get(x, 0) + random.random())
    save_obj_to_s3(pair_id, "_counts.json") # better to have this done at resolution, but whatever

    # get the data for this pair
    pair_data = data[pair_id]

    # randomly select which cluster is a and which is b 
    id_a, id_b = random.sample(pair_data["pair_ids"], k=2)
    pairs = {"a": str(id_a), "b": str(id_b)}

    # populate the qualtrics data for the selected pair
    prepared_data = {"pair_ids": pair_id}
    for p, id in pairs.items():
        cluster_data = pair_data[id]
        prepared_data[f"id_{p}"] = id
        prepared_data[f"top_words_{p}"] = " ".join(cluster_data[f"topic_words"][:num_words])
        prepared_data[f"exemplar_html_{p}"] = docs_to_html_list(
            cluster_data[f"exemplar_docs_{ex_prob_cutoff}_{num_exs}"],
            li_style='style="margin: 15px;"'
        )
        for q_idx in range(num_qs):
            prepared_data[f"eval_doc_{q_idx}_{p}"] = cluster_data[f"eval_docs_{num_qs}"][q_idx]
            prepared_data[f"eval_prob_{q_idx}_{p}"] = cluster_data[f"eval_docs_{num_qs}_probs"][q_idx]

    return jsonify(prepared_data)



@app.route("/api/cluster_rank", methods=["GET"])
def get_cluster():
    """Sample a cluster for ranking"""
    # url format: /api/cluster_rank?num_words=10&num_exemplars=5&num_questions=10&ex_prob_cutoff=0.5
    num_words = int(request.args.get('num_words', 15)) # words in topic
    num_qs = int(request.args.get('num_questions', 10)) # documents to review per cluster
    id = request.args.get('id', None)
    
    counts = load_counts("_cluster_pair_counts.json")
    
    data = load_data_from_file("_cluster_pair_data.json")
    # want to have even sampling, so get cluster with the fewest counts, breaking ties randomly
    if id is None:
        id = min(data.keys(), key=lambda x: counts[x] + random.random())
    
    increase_count(id, counts, "_cluster_pair_counts.json")

    # get the data for this cluster
    # data format
    # {
    #     <topic_id>: {
    #         "topic_words": List[str], # sorted list, maybe limit to 100
    #         "exemplar_docs": List[str], # probable documents for cluster (e.g,., 5? or more, and can limit in the code)
    #         "eval_docs": [
    #             # stratified sample of documents to evaluate for topic membership, from most probable to least probable
    #             {"doc_id": int, "text": str, "prob": float, "assigned_to_k": bool},
    #             ...
    #         ]
    #     },
    #     ...
    # }
    cluster_data = data[id]
    prepared_data = {}
    prepared_data["id"] = id
    prepared_data[f"top_words"] = " ".join(cluster_data[f"topic_words"][:num_words])
    prepared_data[f"exemplar_html"] = docs_to_html_list(
        cluster_data[f"exemplar_docs"],
        li_style='style="margin: 15px;"'
    )
    for q_idx in range(num_qs):
        eval_doc_data = cluster_data["eval_docs"][q_idx]
        prepared_data[f"eval_id_{q_idx}"] = eval_doc_data["doc_id"]
        prepared_data[f"eval_prob_{q_idx}"] = eval_doc_data["prob"]
        prepared_data[f"eval_doc_{q_idx}"] = eval_doc_data["text"]
        prepared_data[f"eval_assigned_{q_idx}"] = eval_doc_data["assigned_to_k"]

    return jsonify(prepared_data)


def load_counts(s3_key="_counts.json"):
    """Load the counts from an S3 file"""
    try:
        counts = Counter(load_obj_from_s3(s3_key))
    except s3.exceptions.NoSuchKey:
        counts = Counter()
    return counts


def increase_count(id, counts=None, s3_key="_counts.json"):
    """Increase the count for a given id by 1"""
    if counts is None:
        counts = load_counts(s3_key)
    counts[id] += 1
    save_obj_to_s3(counts, s3_key)
    return counts


@app.route("/api/reset_counts", methods=["POST"])
def reset_counts(s3_key):
    """Reset the counts to zero"""
    save_obj_to_s3({}, s3_key)
    


@app.route("/api/get_counts", methods=["GET"])
def get_counts():
    """Get the counts"""
    s3_key = request.args.get("s3_key", "_counts.json")
    counts = load_counts(s3_key)
    return jsonify(counts)


@app.route("/api/reset_counts", methods=["POST"])
def reset_counts():
    with open("_counts.json", "w") as f:
        json.dump({}, f)
    return jsonify({"success": True})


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