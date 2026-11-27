"""
Contains functions ran in main that calculate the informatin gain, orders features accordingly, and creates an appropriate visualization.
Author : Miles Fagan
Date :
"""

from cProfile import label
import math
import matplotlib.pyplot as plt

from file_setup import Partition, Example

###########################################################################################################
# METHODS FOR CALCULATING/VISUALIZING INFORMATION GAIN
###########################################################################################################

def info_gain(training_data : Partition) -> None:
    # Calculate the entropy as well as the conditional entropies for each
    # feature, as well as the information gain based on those entropies
    training_entropy = entropy(training_data.data)
    training_conditional_entropies = {feature: conditional_entropy(training_data.data, feature) for feature in training_data.F}
    info_gain = {feature: training_entropy - training_conditional_entropies[feature] for feature in training_data.F}

    # List the features in order of information gain
    sorted_info_gain = sorted(info_gain, key = info_gain.__getitem__, reverse = True)

    discrete_visualization(info_gain, sorted_info_gain)

def entropy(examples : list[Example]) -> float:
    '''
    Calculate the entropy of a dataset.
    examples: given dataset
    return: calculated entropy
    '''
    # Calculate the probability of each label
    total = 0.0
    label_probs : dict[int, float] = {}
    for example in examples:
        total += 1.0
        if (example.label in label_probs): label_probs[example.label] += 1.0
        else: label_probs[example.label] = 1.0
    for label in label_probs: label_probs[label] /= total

    # Calculate the number of bits needed for each label
    bits = {label: math.log2(label_probs[label]) for label in label_probs}

    # Calculate the entropy
    entropy = 0.0
    for label in label_probs: entropy += label_probs[label] * bits[label]
    return -entropy

def conditional_entropy(examples : list[Example], feature : str) -> float:
    '''
    Calculate the conditional entropy of a dataset for some feature.
    examples: given dataset
    feature: given feature
    return: calculated conditional entropy
    '''
    # Calculate the probability of each value
    total = 0.0
    value_probs : dict[str, float] = {}
    value_examples : dict[str, list[Example]] = {}
    for example in examples:
        total += 1.0
        if (example.features[feature] in value_probs):
            value_probs[example.features[feature]] += 1.0
            value_examples[example.features[feature]].append(example)
        else:
            value_probs[example.features[feature]] = 1.0
            value_examples[example.features[feature]] = [example]
    for value in value_probs: value_probs[value] /= total

    # Calculate the entropy of each value
    value_entropies = {value: entropy(value_examples[value]) for value in value_probs}

    # Calculate the conditional entropy
    conditional_entropy = 0.0
    for value in value_probs: conditional_entropy += value_probs[value] * value_entropies[value]
    return conditional_entropy

def discrete_visualization(info_gain : dict[str, float], sorted_features : list[str]) -> None:
    plt.title('Information Gain of Converted Features')
    plt.xlabel('Discrete Feature')
    plt.ylabel('Information Gain')

    feature_labeling = {'ph': ['ph', 'red'], 'Ha': ['Hardness', 'orange'], 'So': ['Solids', 'yellow'], 'Ch': ['Chloramines', 'green'], 'Su': ['Sulfate', 'blue'], 'Co': ['Conductivity', 'indigo'], 'Or': ['Organic Carbon', 'violet'], 'Tr': ['Trihalomethanes', 'magenta'], 'Tu': ['Turbidity', 'cyan']}

    x_data : list[str] = []
    y_data : list[float] = []
    bar_labels : list[str] = []
    bar_colors : list[str] = []
    for feature in sorted_features:
        x_data.append(feature)
        y_data.append(info_gain[feature])
        if (feature_labeling[feature[:2]][0]) in bar_labels: bar_labels.append(f'_{feature_labeling[feature[:2]][0]}')
        else: bar_labels.append(feature_labeling[feature[:2]][0])
        bar_colors.append(feature_labeling[feature[:2]][1])

    plt.bar(x_data, y_data, label=bar_labels, color=bar_colors)
    plt.xticks(rotation='vertical')
    plt.legend(title='Original Feature')
    plt.savefig('figures/discrete_features_info_gain.pdf', format='pdf')