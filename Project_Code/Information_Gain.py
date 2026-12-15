"""
Contains functions ran in main that calculate the information gain for the
discrete features, creates visualizations of the information gain, and sorts
the original features based on the information gain of the discrete features
both by highest max information gain and highest total information gain.
Author : Miles Fagan
Date : 12/15/26
"""

###############################################################################
# IMPORTS
###############################################################################

import math
import matplotlib.pyplot as plt

from file_setup import Partition, Example

###############################################################################
# METHODS FOR CALCULATING/VISUALIZING INFORMATION GAIN
###############################################################################

def info_gain(training_data : Partition) -> tuple[list[str], list[str]]:
    """
    Calculate the information gain of discrete features, order them
    accordingly, and create appropriate visualizations.
    training_data : partition of data to pull features from
    return : list of features sorted by max and total info gain
    """
    # Calculate the entropy as well as the conditional entropies for each
    # feature, as well as the information gain based on those entropies
    training_entropy = entropy(training_data.data)
    training_conditional_entropies = \
        {feature: conditional_entropy(training_data.data, feature)
         for feature in training_data.F}
    info_gain = \
        {feature: training_entropy - training_conditional_entropies[feature]
         for feature in training_data.F}

    # List the features in order of information gain
    sorted_info_gain = sorted(info_gain, key=info_gain.__getitem__,
                              reverse=True)

    # Make visualizations of the information gain and sort the max and total
    # info gain in the process
    return discrete_visualization_sorting(info_gain, sorted_info_gain)

def entropy(examples : list[Example]) -> float:
    """
    Calculate the entropy of a dataset.
    examples : given dataset
    return : calculated entropy
    """
    # Calculate the probability of each label
    total = 0.0
    label_probs : dict[int, float] = {}
    for example in examples:
        total += 1.0
        if example.label in label_probs: label_probs[example.label] += 1.0
        else: label_probs[example.label] = 1.0
    for label in label_probs: label_probs[label] /= total

    # Calculate the number of bits needed for each label
    bits = {label: math.log2(label_probs[label]) for label in label_probs}

    # Calculate the entropy
    entropy = 0.0
    for label in label_probs: entropy += label_probs[label] * bits[label]
    return -entropy

def conditional_entropy(examples : list[Example], feature : str) -> float:
    """
    Calculate the conditional entropy of a dataset for some feature.
    examples : given dataset
    feature : given feature
    return : calculated conditional entropy
    """
    # Calculate the probability of each value
    total = 0.0
    value_probs : dict[str, float] = {}
    value_examples : dict[str, list[Example]] = {}
    for example in examples:
        total += 1.0
        if example.features[feature] in value_probs:
            value_probs[example.features[feature]] += 1.0
            value_examples[example.features[feature]].append(example)
        else:
            value_probs[example.features[feature]] = 1.0
            value_examples[example.features[feature]] = [example]
    for value in value_probs: value_probs[value] /= total

    # Calculate the entropy of each value
    value_entropies = {value: entropy(value_examples[value])
                       for value in value_probs}

    # Calculate the conditional entropy
    conditional_entropy = 0.0
    for value in value_probs:
        conditional_entropy += value_probs[value] * value_entropies[value]
    return conditional_entropy

def discrete_visualization_sorting(info_gain : dict[str, float],
                                   sorted_features : list[str]) \
                                    -> tuple[list[str], list[str]]:
    """
    Plot the information gain of the discrete features, both separated and
    stacked based on the original feature, and sort the orignal features by the
    maximum and total information gain of their respective discrete features.
    info_gain : each discrete feature and its information gain
    sorted_features : the discrete features ordered from most to least
        information gain
    return : the original features ordered from highest to lowest maximum
        information gain and total information gain
    """
    # Label and size the separated plot
    plt.figure(figsize=(1100, 12))
    plt.title("Information Gain of Converted Features")
    plt.xlabel("Discrete Feature")
    plt.ylabel("Information Gain")

    # Set up the data and associated labels/colors for the separated plot
    x_data : list[str] = []
    y_data : list[float] = []
    feature_colors = {"pH": "red", "Hardness": "orange", "Solids": "yellow",
                      "Chloramines": "green", "Sulfate": "blue",
                      "Conductivity": "indigo", "Organic Carbon": "violet",
                      "Trihalomethanes": "magenta", "Turbidity": "cyan"}
    bar_colors : list[str] = []
    color_labels : list[str] = []

    # Keep track of values per original feature for later plotting
    feature_values : dict[str, list[float]] = \
        {"pH": [], "Hardness": [], "Solids": [], "Chloramines": [],
         "Sulfate": [], "Conductivity": [], "Organic Carbon": [],
         "Trihalomethanes": [], "Turbidity": []}

    # Set up max and total info gain lists for original features
    feature_maxes : dict[str, float] = \
        {"pH": 0.0, "Hardness": 0.0, "Solids": 0.0, "Chloramines": 0.0,
         "Sulfate": 0.0, "Conductivity": 0.0, "Organic Carbon": 0.0,
         "Trihalomethanes": 0.0, "Turbidity": 0.0}
    feature_totals : dict[str, float] = \
        {"pH": 0.0, "Hardness": 0.0, "Solids": 0.0, "Chloramines": 0.0,
         "Sulfate": 0.0, "Conductivity": 0.0, "Organic Carbon": 0.0,
         "Trihalomethanes": 0.0, "Turbidity": 0.0}

    for feature in sorted_features:
        # Add data point
        x_data.append(feature)
        y_data.append(info_gain[feature])

        # Identify which original feature the discrete feature came from
        match feature[:2]:
            case "ph": original_feature = "pH"
            case "Ha": original_feature = "Hardness"
            case "So": original_feature = "Solids"
            case "Ch": original_feature = "Chloramines"
            case "Su": original_feature = "Sulfate"
            case "Co": original_feature = "Conductivity"
            case "Or": original_feature = "Organic Carbon"
            case "Tr": original_feature = "Trihalomethanes"
            case "Tu": original_feature = "Turbidity"
            case _: original_feature = "error"

        # Add label/color for encoding original feature in separated plot
        bar_colors.append(feature_colors[original_feature])
        if original_feature in color_labels:
            color_labels.append(f"_{original_feature}")
        else: color_labels.append(original_feature)

        # Add info gain to original feature
        feature_values[original_feature].append(info_gain[feature])

        # Track max and total info gain of original feature
        if info_gain[feature] > feature_maxes[original_feature]:
            feature_maxes[original_feature] = info_gain[feature]
        feature_totals[original_feature] += info_gain[feature]

    # Plot the data, further tweak plot attributes, and save the plot
    plt.bar(x_data, y_data, label=color_labels, color=bar_colors)
    plt.xticks(rotation="vertical")
    plt.margins(x=0)
    plt.legend(title="Original Feature")
    plt.savefig("figures/discrete_features_info_gain.pdf", format="pdf",
                bbox_inches="tight")
    plt.clf()

    # Label and size the stacked plot
    plt.figure(figsize=(7, 5))
    plt.title("Summed Information Gain of Original Features")
    plt.xlabel("Feature")
    plt.ylabel("Information Gain")

    # Set up distinct colors to show discrete feature within each stacked bar
    colors = ["blue", "orange"]
    for feature, values in feature_values.items():
        bottom = 0
        curr_color = 0
        for value in values:
            # Plot data point
            plt.bar(feature, value, color=colors[curr_color], bottom=bottom)

            # Maintian proper stacking and color alternation
            bottom += value
            curr_color = abs(curr_color) - 1

    # Further tweak plot attributes and save the plot
    plt.xticks(rotation=45)
    plt.yticks([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25])
    plt.savefig("figures/summed_discrete_features_info_gain.pdf", format="pdf",
                bbox_inches="tight")
    plt.clf()

    # Sort max and total info gain of original features
    sorted_maxes = sorted(feature_maxes, key=feature_maxes.__getitem__,
                          reverse=True)
    sorted_totals = sorted(feature_totals, key=feature_totals.__getitem__,
                           reverse=True)

    return sorted_maxes, sorted_totals