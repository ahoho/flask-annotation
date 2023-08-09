# %%
import pandas as pd
import numpy as np

raw_responses = pd.read_csv("responses/Generation+Verification_June+22,+2023_13.20.csv")
raw_responses["annotated_10_items"] = raw_responses["14.pair_id"].isna()


# %%
att_plausible_cols = [c for c in raw_responses.columns if c.endswith("attention_plausible")]
att_info_cols = [c for c in raw_responses.columns if c.endswith("attention_info")]

# parse the qualtrics responses
responses = []
total_time = []
failed_attention_check, too_quick = 0, 0

time_cutoff = np.quantile(raw_responses["Duration (in seconds)"][2:].astype(float), 0.05)

for _, row in raw_responses.iloc[2:].iterrows():
    # there were two different surveys, one with 10 annotations and one with 15
    if row["annotated_10_items"]:
        num_annotations = 10
    else:
        num_annotations = 15

    if float(row["Duration (in seconds)"]) < time_cutoff:
        too_quick += 1
        continue
    
    # first make sure attention check was passed
    if '3 - May or may not be reasonable' not in [row[c] for c in att_plausible_cols]:
        failed_attention_check += 1
        continue

    # Many people did not choose "Select this answer", but if they did read the above then it seems
    # as if they were paying attention and may have answered out of habit
    # if 'Select this answer' not in [row[c] for c in att_info_cols]:
    #     failed_attention_check += 1
    #     continue

    # now parse the data
    for i in range(num_annotations):
        pair_id = row[f"{i}.pair_id"] # the data are zero-indexed

        # parse the pair_id
        split_id = pair_id.split("_")
        prop_type = split_id[0]
        domain = "_".join(split_id[1:-1]) # screwed up and did _ instead of - when making the id
        idx = int(split_id[-1])

        # if answer "Don't know", then set to None
        # the questions are 1-indexed
        try:
            reasonable = int(row[f"{i+1}_annotation_plausible"][:1])
        except ValueError:
            reasonable = None
        
        new_info = row[f"{i+1}_annotation_info"]
        if new_info == "Yes":
            new_info = True
        elif new_info == "No":
            new_info = False
        else: # "Not sure"
            new_info = None

        # get the answer
        responses.append({
            "pair_id": pair_id,
            "prop_type": prop_type,
            "domain": domain,
            "respondent_id": row["ResponseId"],
            "idx": idx,
            "reasonable_str": row[f"{i+1}_annotation_plausible"],
            "reasonable": reasonable,
            "new_info": new_info,
            "duration": float(row[f"{i+1}_timing_Page Submit"]),
        })
print(f"Failed attention check: {failed_attention_check}, too quick: {too_quick}")

# %%
# create dataframe
responses_df = pd.DataFrame(responses)
text_df = pd.read_json("_inference_survey_data.json")

# identify pair_ids with insufficent responses
insufficient_responses = responses_df.groupby("pair_id").size() < 2
print(f"Insufficient responses: {insufficient_responses.sum()}")
insufficient_responses = insufficient_responses[insufficient_responses].index
#reup_text_df = text_df[text_df["pair_id"].isin(insufficient_responses)]
#reup_text_df.to_json("_inference_survey_data_reup.json", orient="records")

# %%

def majority_vote(x, tiebreak_method="na"):
    # get the most common value
    mode = x.mode(dropna=True).values
    # if there is a tie, handle with method
    if len(mode) > 1 and tiebreak_method == "na":
        return None
    elif len(mode) > 1 and tiebreak_method == "closest_to_mean":
        mean = x.mean()
        diff = np.abs(mode - x.mean())
        if (diff.min() == diff).sum() > 1:
            return None
        else:
            return mode[diff.argmin()]
    elif len(mode) > 1 and tiebreak_method == "rounded_mean":
        return np.round(x.mean())
    else:
        return mode[0]


# %%
# keep only the pairs with sufficient responses
responses_df = responses_df.loc[~responses_df["pair_id"].isin(insufficient_responses)]

responses_grouped = responses_df.groupby(["pair_id", "prop_type", "domain", "idx"], as_index=False)

# majority-code  
annotations = responses_grouped.agg(
    reasonable_maj_vote=("reasonable", lambda x: majority_vote(x, tiebreak_method="rounded_mean")),
    is_reasonable=("reasonable", lambda x: majority_vote(x<=2)),
    new_info=("new_info", majority_vote),
    num_responses=("respondent_id", "count"),
    reasonable_votes=("reasonable", lambda x: list(x)),
)

# %%
info_props = (
    annotations.groupby(["prop_type", "new_info"], dropna=False)
    .size()
    .reset_index(name="count")
    .assign(
        proportion=lambda x: x["count"] / x.groupby("prop_type")["count"].transform("sum")
    )
)
info_props

# remove colwidth limit from pandas
pd.set_option("display.max_colwidth", None)

# %%
# take summary statistics--for each prop type and reasonable_maj_vote, what is the
# proportion over every prop_type
reasonable_props = (
    annotations.groupby(["prop_type", "reasonable_maj_vote"], dropna=False)
    .size()
    .reset_index(name="count")
    .assign(
        proportion=lambda x: x["count"] / x.groupby("prop_type")["count"].transform("sum")
    )
)
missing_level = pd.DataFrame({ # hack but everything else is too complicated
    "prop_type": ["paraphrase"],
    "reasonable_maj_vote": [5.0],
    "count": [0],
    "proportion": [0],
})
reasonable_props = pd.concat([reasonable_props, missing_level])
# drop the na
reasonable_props = reasonable_props.dropna(subset="reasonable_maj_vote")

# %%
# create a barplot for the proportions: x axis is the reasonable_maj_vote, y axis is the proportion
from plotnine import (
    ggplot,
    aes,
    geom_bar,
    scale_x_discrete,
    scale_y_continuous,
    theme_classic,
    theme,
    scale_fill_brewer,
    element_text,
)

reasonable_props["prop_type"] = pd.Categorical(
    reasonable_props["prop_type"].str.capitalize(),
    ["Paraphrase", "Explicit", "Implicit"]
)
# recode
reasonable_props["reasonable_maj_vote"] = pd.Categorical(
    reasonable_props["reasonable_maj_vote"].replace(
        {1: "Definitely", 2: "Probably", 3: "May or\nmay not", 4: "Probably\nnot", 5: "Definitely\nnot"}
    ),
    ["Definitely", "Probably", "May or\nmay not", "Probably\nnot", "Definitely\nnot"]
)

p = (
    ggplot(reasonable_props, aes(x="reasonable_maj_vote", y="proportion", fill="prop_type"))
    # the bars should all be next to one another, not stacked
    + geom_bar(stat="identity", position="dodge")
    # use colorbrewer colors
    + scale_fill_brewer(name=" ", drop=False, type="qual", palette="Set2")
    + scale_x_discrete(name="Plausibility", drop=False)
    # proportion should be a percentage
    + scale_y_continuous(name="Examples", labels=lambda x: [f"{y*100:.0f}%" for y in x])
    + theme_classic()
    # move legend inside the plot on the upper right
    + theme(
        legend_position=(0.8, 0.8),
        legend_direction="vertical",
        # make the font smaller
        text=element_text(size=8),
        # make legend boxes smaller
        legend_key_size=8,
        # x-axis text one size smaller
        axis_text_x=element_text(size=7),
    )
)
p
# %%
# save as pdf, 3.02 inches wide and 2.5 inches tall,
# reducing font
p.save("./generation_validation_barplot.pdf", width=3.02, height=2.0, units="in", dpi=300)

# %%
