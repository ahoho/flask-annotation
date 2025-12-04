import json
import re
import html
import random
import boto3
import textwrap
from collections import Counter
from flask import Flask, jsonify, request

application = app = Flask(__name__)

# initialize the S3 client
s3 = boto3.client('s3')
BUCKET_NAME = "elasticbeanstalk-us-east-1-218873361869"


def load_data_from_file(fpath):
    with open(fpath, 'r') as file:
        data = json.load(file)
    return data


def save_obj_to_s3(obj, s3_key):
    """Save an object to S3 as a JSON file"""
    obj_json = json.dumps(obj)
    s3.put_object(Bucket=BUCKET_NAME, Key=s3_key, Body=obj_json)


def load_obj_from_s3(s3_key):
    """Load a json file from S3"""
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=s3_key)
    return json.loads(obj['Body'].read().decode('utf-8'))


def docs_to_html_list(docs, li_style="", max_chars=None):
    """Make an HTML list of documents"""
    outer_html = "<ul>{}</ul>"
    inner_html = "".join([f"<li {li_style}>{d}</li>" for d in docs])
    return outer_html.format(inner_html)


def docs_to_html_list_truncate(docs, li_style="", max_chars=None):
    """Make an HTML list of documents with collapsible sections"""
    max_chars = max_chars or 1_000_000
    outer_html = "<ul>{}</ul>"
    inner_html_template = f"""<li {li_style}>{{}}</li>"""
    inner_html = "".join([inner_html_template.format(textwrap.shorten(d, max_chars)) for d in docs])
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

@app.route("/api/cluster_rank", methods=["GET"])
def get_cluster_to_rank():
    """
    Sample a cluster for ranking

    Expected data format for `_cluster_rank_data.json`quit
    {
        <model_run_identifier>: {
            <cluster_id>: {
                "topic_words": List[str], # sorted list, maybe limit to 100
                "exemplar_docs": List[str], # probable documents for cluster (e.g,., 5? or more, and can limit in the code)
                "eval_docs": [
                    # stratified sample of documents to evaluate for topic membership, from most probable to least probable
                    {"doc_id": int, "text": str, "prob": float, "assigned_to_k": bool},
                    ...
                ]
            },
            ...
        }
    }
    """
    # url format: /api/cluster_rank?num_words=10&num_questions=10
    num_words = int(request.args.get('num_words', 15)) # words in topic
    id = request.args.get('id', None)
    max_chars = int(request.args.get('max_chars', 1_000_000))
    counts = load_counts("_cluster_rank_counts.json")
    
    # get the data for this cluster
    data = load_data_from_file("_cluster_rank_data_clean.json")
    # want to have even sampling, so get cluster with the fewestdcounts, breaking ties randomly
    if id is None:
        id = min(data.keys(), key=lambda x: counts[x] + random.random())

    increase_counts(id, counts, "_cluster_rank_counts.json")

    cluster_data = data[id]
    prepared_data = {}
    prepared_data["id"] = id
    prepared_data[f"top_words"] = " ".join(cluster_data[f"topic_words"][:num_words])
    prepared_data[f"exemplar_html"] = docs_to_html_list_truncate(
        [doc["text"] for doc in cluster_data[f"exemplar_docs"]],
        li_style='style="margin: 15px;"',
        max_chars=max_chars,
    )
    prepared_data["distractor_doc"] = textwrap.shorten(cluster_data["distractor_doc"]["text"], max_chars)
    for q_idx, eval_doc_data in enumerate(cluster_data["eval_docs"]):
        prepared_data[f"eval_id_{q_idx}"] = eval_doc_data["doc_id"]
        prepared_data[f"eval_prob_{q_idx}"] = eval_doc_data["prob"]
        prepared_data[f"eval_doc_{q_idx}"] = textwrap.shorten(eval_doc_data["text"], max_chars)
        prepared_data[f"eval_assigned_{q_idx}"] = eval_doc_data["assigned_to_k"]

    return jsonify(prepared_data)


def load_counts(s3_key="_counts.json"):
    """Load the counts from an S3 file"""
    try:
        counts = Counter(load_obj_from_s3(s3_key))
    except s3.exceptions.NoSuchKey:
        counts = Counter()
    return counts


def increase_counts(ids, counts=None, s3_key="_counts.json"):
    """Increase the count for ids by 1"""
    if counts is None:
        counts = load_counts(s3_key)
    if not isinstance(ids, list):
        ids = [ids]
    for id in ids:
        counts[id] += 1
    save_obj_to_s3(counts, s3_key)
    return counts


@app.route("/api/reset_counts", methods=["POST"])
def reset_counts():
    """Reset the counts to zero"""
    s3_key = request.args.get("s3_key", None)
    if s3_key is None:
        return jsonify({"message": "No key provided"})
    if not load_counts(s3_key):
        return jsonify({"message": "No counts for this key"})
    save_obj_to_s3({}, s3_key)
    return jsonify({"message": "Counts reset"})


@app.route("/api/get_counts", methods=["GET"])
def get_counts():
    """Get the counts"""
    s3_key = request.args.get("s3_key", "_counts.json")
    counts = load_counts(s3_key)
    return jsonify(counts)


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

###
### For reddit comments
###
@app.route('/api/comment_inferences', methods=['GET'])
def get_comment_inferences():
    num_annotations = int(request.args.get('num_annotations', 15))

    data = load_data_from_file('_comment_inference_survey_data_oct15arr.json')
    counts = load_counts("_comment_inference_counts_oct15arr.json")
    if not counts:
        ids = sorted(set([row["id"] for row in data]))
        counts = Counter({id: 0 for id in ids})

    # want to have even sampling, so get cluster with the fewest counts, breaking ties randomly
    random_ids = sorted(counts.keys(), key=lambda x: counts[x] + random.random())[:num_annotations]
    sampled_data = [row for row in data if row["id"] in random_ids]
    increase_counts(random_ids, counts, "_comment_inference_counts_oct15arr.json")

    prepared_data = []
    for row in sampled_data:
        row_html = comment_to_html(
            original_post=row["submission_text"],
            parent_comment=row["comment_text"],
            user_comment=row["child_text"],
            generation=row["decomposition"],
        )

        prepared_data.append({
            "pair_id": row["id"],
            "topic": row["topic"],
            "pair_html": row_html,
        })
    return jsonify(prepared_data)


@app.route('/api/comment_pairs', methods=['GET'])
def get_comment_pairs():
    topic = request.args["topic"]
    assert topic in ["abortion", "gun_control", "immigration"]
    num_annotations = int(request.args.get('num_annotations', 15))

    data = load_data_from_file('_comment_pair_survey_data_oct15arr.json')[topic]
    instructions = load_data_from_file('_comment_pair_topic_instructions.json')[topic]

    counts = load_counts(f"_comment_pair_counts_oct15arr.json")
    if not counts:
        ids = sorted(set([row["id"] for row in data]))
        counts = Counter({id: 0 for id in ids})

    # want to have even sampling, so get cluster with the fewest counts, breaking ties randomly
    random_ids = sorted(counts.keys(), key=lambda x: counts[x] + random.random())[:num_annotations]
    sampled_data = [row for row in data if row["id"] in random_ids]
    increase_counts(random_ids, counts, "_comment_pair_counts_oct15arr.json")

    prepared_data = {}
    for i, row in enumerate(sampled_data):
        row_html = comment_pair_to_html(
            original_post1=row["submission_text1"],
            parent_comment1=row["comment_text1"],
            user_comment1=row["child_text1"],
            original_post2=row["submission_text2"],
            parent_comment2=row["comment_text2"],
            user_comment2=row["child_text2"],
        )

        prepared_data[f"pair_id.{i}"] = row["id"]
        prepared_data[f"pair_html.{i}"] = row_html

    for i, row in enumerate(instructions["attention"]):
        row_html = comment_pair_to_html(
            original_post1=row["submission_text1"],
            parent_comment1=row["comment_text1"],
            user_comment1=row["child_text1"],
            original_post2=row["submission_text2"],
            parent_comment2=row["comment_text2"],
            user_comment2=row["child_text2"],
        )

        prepared_data[f"attention_pair_id.{i}"] = row["id"]
        prepared_data[f"attention_html.{i}"] = row_html

    
    prepared_data["instructions"] = instructions["instructions"]
    prepared_data["topic"] = instructions["topic"]
    
    return jsonify(prepared_data)


def process_text(text):
    """Detect '>' character and format subsequent text as quotes."""

    # replace any markdown links with just the text and a [link] tag
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1 [link removed]', text)
    # any free-floating URLs should be replaced with [link removed]
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '[link removed]', text)
    text = re.sub(r"\[link removed\]\s+\[link removed\]", "[link removed]", text)

    lines = text.split('\n')
    formatted_lines = []
    for line in lines:
        line = line.strip()
        if line.startswith('>'):
            formatted_lines.append(f'<div style="color: #888; margin: 10px 0; padding-left: 10px; border-left: 3px solid #ccc; font-style: italic;">{html.escape(line[1:].strip())}</div>')
        else:
            formatted_lines.append(f'<p style="font-size: 1em; color: #555; line-height: 1.6em; margin-bottom: 16px;">{html.escape(line)}</p>')
    return ''.join(formatted_lines)


def comment_to_html(original_post, parent_comment=None, user_comment=None, generation=None):
    
    html_content = '''
        <div style="background-color: #f9f9f9; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
            <div style="background-color: #eef0f3; border: 1px solid #ccc; border-radius: 8px; padding: 24px; margin-bottom: 24px;">
                <h4 style="font-size: 1.4em; color: #222; margin-bottom: 12px;">Context:</h4>
                <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">First Post:</h5>
                {}
    '''.format(process_text(original_post))
    
    if not user_comment:
        user_comment = parent_comment
        parent_comment = None

    if parent_comment:
        html_content += '''
                <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">Second Post:</h5>
                {}
        '''.format(process_text(parent_comment))

    # user_comment is the text we're decomposing 
    html_content += '''
            </div> 
        <h4 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">User Comment:</h4>
        {}
    '''.format(process_text(user_comment))
    
    if generation:
        html_content += '''
                <hr style="border: none; border-top: 2px solid #ddd; margin: 20px 0;">
                <h4 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">Statement:</h4>
                <p style="display: inline; font-size: 1em; color: #555;">{}</p>
            </div>
        '''.format(html.escape(generation))
    
    return html_content.replace('\n', '').strip()


def comment_pair_to_html(original_post1, parent_comment1, user_comment1, original_post2, parent_comment2, user_comment2):
    html_content = '''
        <div style="display: flex; align-items: flex-end;">
            <div style="flex: 1; margin-right: 10px;">
                <div style="background-color: #eef0f3; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <h3 style="font-size: 1.4em; color: #222; margin-bottom: 12px;">Group A</h4>
                    <div style="background-color: #cedbee; border: 1px solid #ccc; border-radius: 8px; padding: 24px; margin-bottom: 24px;">
                        <h4 style="font-size: 1.4em; color: #222; margin-bottom: 12px;">Context:</h4>
                        <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">First Post:</h5>
                        {}
        '''.format(process_text(original_post1))
    
    if not user_comment1:
        user_comment1 = parent_comment1
        parent_comment1 = None

    if parent_comment1:
        html_content += '''
                        <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">Second Post:</h5>
                        {}
        '''.format(process_text(parent_comment1))

    html_content += '''
                    </div>
        '''

    if user_comment1:
        html_content += '''
                    <h4 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">User Comment:</h4>
                    {}
        '''.format(process_text(user_comment1))

    html_content += '''
                </div>
            </div>
            <div style="flex: 1; margin-left: 10px;">
                <div style="background-color: #eaf4e9; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                    <h3 style="font-size: 1.4em; color: #222; margin-bottom: 12px;">Group B</h4>
                    <div style="background-color: #d0eece; border: 1px solid #ccc; border-radius: 8px; padding: 24px; margin-bottom: 24px;">
                        <h4 style="font-size: 1.4em; color: #222; margin-bottom: 12px;">Context:</h4>
                        <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">First Post:</h5>
                        {}
        '''.format(process_text(original_post2))
    
    if not user_comment2:
        user_comment2 = parent_comment2
        parent_comment2 = None

    if parent_comment2:
        html_content += '''
                        <h5 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">Second Post:</h5>
                        {}
        '''.format(process_text(parent_comment2))

    html_content += '''
                    </div>
        '''

    if user_comment2:
        html_content += '''
                    <h4 style="font-size: 1.2em; color: #333; margin-bottom: 8px;">User Comment:</h4>
                    {}
        '''.format(process_text(user_comment2))

    html_content += '''
                </div>
            </div>
        </div>
    '''

    return html_content#html_content.replace('\n', '').strip()

if __name__ == '__main__':
    app.run(debug=False)