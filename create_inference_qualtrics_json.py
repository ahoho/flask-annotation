# %%
from pathlib import Path
import json
import random
import sys
from copy import deepcopy
sys.path.append("..")

import pandas as pd
from mteb import tasks
from create_configs_for_experiments import CONFIG_DATA
from eval_mteb import GenerationEmbedder, read_jsonl
from config import load_config
from datasets import load_dataset

def sample_from_set(data, num_samples, min_toks=5):
    # need to sort since calling `set` is non-deterministic
    return random.sample([d for d in sorted(set(data)) if d.count(" ") > min_toks], num_samples)

# %%
# Setup constants
SEED = 11235
SAMPLES_PER_DATASET = 15
ANNOTATIONS_PER_SURVEY = 10

random.seed(SEED)

# %%
# Load the MTEB tasks
mteb_tasks = {
    "arg": tasks.BWSArgSTS(),
    "twitter": tasks.FullTwitterSemEval2015PC(),
    "sts": tasks.STSBenchmarkSTS(),
}

datasets = {}
for name, task in mteb_tasks.items():
    if name != "sts":
        data_path = Path("..", task.description["hf_hub_name"])
        dataset = load_dataset(str(data_path))
    else:
        task.load_data()
        dataset = task.dataset
    #if name == "arg":
        # add topic to sentence 1
        #dataset = dataset.map(lambda x: {"sent1": f"[Topic: {x['topic']}] {x['sentence1']}"})
    if "validation" in dataset:
        split = "validation"
    elif "train" in dataset:
        split = "train"
    else:
        split = "test"
    s1 = "sentence1" if "sentence1" in dataset[split].features else "sent1"
    datasets[name] = sample_from_set(dataset[split][s1], SAMPLES_PER_DATASET)

# %%
# Congressional twitter
leg_twitter_fpath = "../data/congressional_tweets/data/sampled_tweets_by_topic_consensus_senate_115-117_t33-d5.jsonl"
leg_twitter = [d["tweet"] for d in read_jsonl(leg_twitter_fpath)]
datasets["leg_tweets"] = sample_from_set(leg_twitter, SAMPLES_PER_DATASET)

# %%
# FDA comments 
fda_comment_fpath = "../clustering/human_eval_data/fda_10k-comments_15_kmeans_stratified.json"
fda_comments = [
    doc
    for cluster in json.loads(Path(fda_comment_fpath).read_text()).values()
    for dist in ["close", "far"]
    for doc in cluster[dist]
]
datasets["fda_comments"] = sample_from_set(fda_comments, SAMPLES_PER_DATASET)

# %%
# Pointers to configs
base_para_config_fpath = "../configs/experiments/2023.06.17-all-mpnet-/_paraphrase-gpt3.yaml"
base_prop_config_fpath = "../configs/experiments/2023.06.17-all-mpnet-/_propositions-gpt3-arg-explicit.yaml"
common_config_fpath = "../configs/experiments/2023.06.17-all-mpnet-/common.yaml"

base_configs = {
    "paraphrase": load_config(common_config_fpath, base_para_config_fpath),
    "proposition": load_config(common_config_fpath, base_prop_config_fpath),
}

# augment the config in CONFIG_DATA
CONFIG_DATA["dataset_descriptions"]["leg_tweets"] = (
    "These utterances from from a dataset of tweets written by United States senators, "
    "from between 2017 and 2021."
)
CONFIG_DATA["dataset_descriptions"]["fda_comments"] = (
    "These utterances come from a dataset of public commentary concerning the FDA "
    "authorization of the COVID vaccine in young children."
)

# %%
# make config for each setting, then generate
domains = ["twitter", "arg", "sts", "leg_tweets", "fda_comments"]
proposition_types = ["paraphrase", "explicit", "implicit"]

cache_db_path = "./annotation-data.db"
device = "cpu"

output_data = []
for prop_type in proposition_types:
    for domain in domains:
        print(f"Generating for {prop_type} on {domain}...")
        if prop_type == "paraphrase":
            config = base_configs["paraphrase"]
            exemplar_pool = None
        else:
            config = deepcopy(base_configs["proposition"])
            instructions = CONFIG_DATA["instructions"][prop_type].format(
                dataset_description=CONFIG_DATA["dataset_descriptions"][domain]
            )
            config["data"]["instructions"] = instructions

            exemplar_fpath = f"../data/prompting/{domain}-propositions-{prop_type}.jsonl"
            assert Path(exemplar_fpath).exists(), f"Exemplar file {exemplar_fpath} does not exist."
            exemplar_pool = read_jsonl(exemplar_fpath)

        gen_model = GenerationEmbedder(
            instructions=config["data"]["instructions"],
            openai_api_key=config["llm"]["openai_api_key"],
            exemplar_pool=exemplar_pool,
            exemplar_format=config["exemplars"]["format"],
            exemplar_sep=config["exemplars"]["separator"],
            multi_output_sep=config["exemplars"]["multi_output_separator"],
            exemplars_per_prompt=config["exemplars"]["exemplars_per_prompt"],
            draws_per_pool=config["exemplars"]["draws_per_pool"],
            repeat_draws=config["exemplars"]["repeat_draws"],
            shuffles_per_draw=config["exemplars"]["shuffles_per_draw"],
            output_combination_strategy=config["embeddings"]["output_combination_strategy"],
            include_original_doc=config["embeddings"]["include_original_doc"],
            embedding_model_name="all-MiniLM-L6-v2", # not used, want a small one for speed
            gen_model_name=config["llm"]["gen_model_name"],
            generations_per_prompt=config["llm"]["generations_per_prompt"],
            temperature=config["llm"]["temperature"],
            top_p=config["llm"]["top_p"],
            generation_kwargs=config["llm"]["generation_kwargs"],
            max_tokens=config["llm"]["max_tokens"],
            cache_db_path=cache_db_path,
            dry_run=config["main"]["dry_run"],
            device=device,
            seed=config["main"]["seed"],
        )
        
        generations = gen_model.generate_from_inputs(datasets[domain])
        output_data.extend([
            # pick one of the generations at random
            {"pair_id": f"{prop_type}_{domain}_{i:02}", "input": input, "generation": random.choice(gens)}
            for i, (input, gens) in enumerate(zip(datasets[domain], generations))
        ])

# %%
# Write to file
with open("_inference_survey_data.json", "w") as f:
    json.dump(output_data, f)

# Write out the "Merge and Loop" csv of pointers
keys=["pair_id", "pair_html"]
pd.DataFrame([
    [f"${{e://Field/{i}.{key}}}" for key in keys]
    for i in range(ANNOTATIONS_PER_SURVEY)
]).to_csv("_inference_loop_and_merge.csv", index=False, header=False)

print(", ".join(f"{k}: ${{lm://Field/{i+1}}}" for i, k in enumerate(keys)))
# %%
