"""
Contains functions used when creating and evaluating sklearn logistic
regression model, including confusion matrix and accuracy calculations.
Author : Natalie Queenan, Miles Fagan
Date : 12/15/26
"""

###############################################################################
# IMPORTS
###############################################################################

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shutil

from file_setup import Partition
from matplotlib.axes import Axes
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

###############################################################################
# LOGISTIC REGRESSION
###############################################################################

def run_lr_for_info_list(train_partition : Partition,
                         test_partition : Partition,
                         feature_list : list[str]) -> None:
    """
    Runs logistic_regression() on the test data, removing least important
    features one by one.
    train_partition : training data to fit model to
    test_partition : testing data to evaluate model on
    feature_list : list of features sorted from most to least information gain
    """
    # subplots for confusion heatmaps
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    # matrix indicies of features to remove
    feature_indices : list[int] = []
    for feature in feature_list:
        feature_indices.append(train_partition.feature_to_number[feature])

    # tuple of number of features and accuracy for plotting
    visualization_data : tuple[list[int], list[float]] = ([], [])

    for i in range(len(feature_indices)):
        # Run logistic_regression(), removing i least important features
        logistic_regression(train_partition, test_partition,
                            visualization_data,
                            feature_indices[len(feature_indices)-i:], axes[i])

    # confusion heatmap
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 1.0))

    cbar_ax = fig.add_axes((0.94, 0.15, 0.015, 0.7))
    fig.colorbar(axes[0].collections[0], cax=cbar_ax,
                 label="Number of Predictions") # one shared colorbar

    fig.savefig("figures/confusion_heatmaps.pdf", format="pdf")
    plt.close(fig)

    # plot accuracy visualization
    accuracy_visualization(visualization_data)

def logistic_regression(train_partition : Partition,
                        test_partition : Partition,
                        visualization_data : tuple[list[int], list[float]],
                        removed_indices : list[int] = [],
                        ax : Axes | None = None) -> None:
    """
    creates sklearn logistic regression model then prints the accuracy and
    confusion matrix of running the model on the test partition.
    uses print_confusion_matrix()
    train_partition : training data to fit model to
    test_partition : testing data to evaluate model on
    visualization_data : tuple of number of features and accuracy for plotting
        accuracy vs number of features
    removed_indices : list of feature indices to remove from model
    ax : matplotlib axis to plot confusion heatmap on
    """
    # training sklearn model
    X_train, y_train = get_X_and_y_from_partition(train_partition)
    X_train_removed = np.delete(X_train, removed_indices, axis=1)
    scaler = StandardScaler() # normalizing data
    X_train_scaled = scaler.fit_transform(X_train_removed)
    sklearn_model = LogisticRegression(max_iter=10000, class_weight="balanced")
    sklearn_model.fit(X_train_scaled, y_train)

    # confusion matrix and heatmap
    print_confusion_matrix(sklearn_model, test_partition, scaler,
                           visualization_data, removed_indices)
    print_confusion_heatmap(sklearn_model, test_partition, scaler, ax,
                            removed_indices=removed_indices)

###############################################################################
# CONFUSION MATRIX
###############################################################################

def print_confusion_matrix(sklearn_model : LogisticRegression,
                           partition : Partition, scaler : StandardScaler,
                           visualization_data : tuple[list[int], list[float]],
                           removed_indices : list[int] = []) -> None:
    """
    prints the confusion matrix and accuracy of the model
    used in logistic_regression()
    sklearn_model : trained sklearn logistic regression model used to classify
        the examples
    partition : dataset to evaluate
    scaler : StandardScaler used to normalize the data
    visualization_data : tuple of number of features and accuracy for plotting
        accuracy vs number of features
    removed_indices : list of feature indices to remove from model
    """
    # compute accuracy and confusion matrix
    num_correct, accuracy = compute_accuracy(sklearn_model, partition, scaler,
                                             visualization_data,
                                             removed_indices)
    confusion_matrix = compute_confusion_matrix(sklearn_model, partition,
                                                scaler, removed_indices)

    # print current features used
    curr_features : list[str] = []
    for feature, index in partition.feature_to_number.items():
        if index not in removed_indices: curr_features.append(feature)
    curr_string = "Confusion Matrix with " + str(9 - len(removed_indices)) + \
        " Most Informational Features: " + str(curr_features)
    print("\n")
    print("-" * shutil.get_terminal_size().columns)
    print("\n" + curr_string + "\n")

    # print accuracy
    print(f"Accuracy: {accuracy:.4f} ({num_correct} out of {partition.n} correct)\n")

    # print confusion matrix
    print("prediction".center(6 + 3 * 2))
    print("     ", end = "")
    for i in range(2): print(f"{int(i):3}", end = "")
    print()

    print("-" * (6 + 3 * 2))
    for i in range(2):
        print (i,"|  ", end = "")
        for value in confusion_matrix[i]: print(f"{int(value):3}", end = " ")
        print()

def print_confusion_heatmap(sklearn_model : LogisticRegression,
                            partition : Partition, scaler : StandardScaler,
                            ax : Axes | None,
                            removed_indices : list[int] = []) -> None:
    """
    creates confusion heatmap using seaborn and adds it to confusion_heatmaps pdf
    sklearn_model : trained sklearn logistic regression model used to classify
        the examples
    partition : dataset to evaluate
    scaler : StandardScaler used to normalize the data
    ax : matplotlib axis to plot confusion heatmap on
    removed_indices : list of feature indices to remove from model
    """
    confusion_matrix = compute_confusion_matrix(sklearn_model, partition,
                                                scaler, removed_indices)

    # seaborn heatmap
    df = pd.DataFrame(confusion_matrix, index = [0,1], columns = [0,1])
    sns.heatmap(df, vmin=75, vmax=140, cmap = "Blues", ax=ax, annot=True,
                fmt=".0f", cbar = False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix with " + str(9 - len(removed_indices)) + \
                 " Most Informational Features", fontsize=12)

def compute_confusion_matrix(sklearn_model : LogisticRegression,
                             partition : Partition, scaler : StandardScaler,
                             removed_indices : list[int] = []) -> np.ndarray:
    """
    computes the confusion matrix using classify() to give the predicted label
    sklearn_model : trained sklearn logistic regression model used to classify
        the examples
    partition : dataset to evaluate
    scaler : StandardScaler used to normalize the data
    removed_indices : list of feature indices to remove from model
    return : K * K confusion matrix where rows are the actual classes and
        columns are the predicted classes
    """
    matrix = np.zeros((2,2)) # 2 by 2 matrix

    X_orig, y = get_X_and_y_from_partition(partition)
    X_orig_removed = np.delete(X_orig, removed_indices, axis=1)
    X_orig_scaled = scaler.transform(X_orig_removed)

    y_pred = sklearn_model.predict(X_orig_scaled)

    for i in range(len(y_pred)):
        y_i = y[i]
        y_i = int(y_i)
        y_hat = int(y_pred[i])

        matrix[y_i][y_hat] += 1

    return matrix

def compute_accuracy(sklearn_model : LogisticRegression, partition : Partition,
                     scaler : StandardScaler,
                     visualization_data : tuple[list[int], list[float]],
                     removed_indices : list[int] = []) -> tuple[int, float]:
    """
    computes the accuracy of using logistic regression on a dataset partition
    to classify test partition examples
    sklearn_model : trained sklearn logistic regression model used to classify
        the examples
    partition : dataset to evaluate
    scaler : StandardScaler used to normalize the data
    visualization_data : tuple of number of features and accuracy for plotting
        accuracy vs number of features
    removed_indices : list of feature indices to remove from model
    return : num_correct -- number of examples classified correctly
            accuracy -- num_correct / total examples
    """
    num_correct = 0

    X_orig, y = get_X_and_y_from_partition(partition)
    X_orig_removed = np.delete(X_orig, removed_indices, axis=1)
    X_orig_scaled = scaler.transform(X_orig_removed)

    y_pred = sklearn_model.predict(X_orig_scaled)

    for i in range(len(y_pred)):
        y_i = y[i]
        y_i = int(y_i)
        y_hat = int(y_pred[i])

        if y_i == y_hat: num_correct += 1

    accuracy = num_correct/partition.n

    visualization_data[0].append(len(partition.F) - len(removed_indices))
    visualization_data[1].append(accuracy)

    return num_correct, accuracy

def accuracy_visualization(visualization_data : tuple[list[int], list[float]]) \
                                                                    -> None:
    """
    creates a scatter plot of accuracy vs number of features used in logistic
    regression.
    visualization_data : tuple of number of features and accuracy for plotting
        accuracy vs number of features
    """
    plt.figure()

    plt.title("Classification Accuracy per Number of Features")
    plt.xlabel("# of Most Informative Features")
    plt.ylabel("Accuracy of Logistic Regression")

    # degree 3 polynomial fit to data

    lbf_coefficients = np.polyfit(visualization_data[0], visualization_data[1],
                                  3)
    lbf_polynomial = np.poly1d(lbf_coefficients)

    lbf_x = np.linspace(visualization_data[0][0], visualization_data[0][-1],
                        1000)
    lbf_y = lbf_polynomial(lbf_x)

    # scatterplot
    plt.scatter(visualization_data[0], visualization_data[1], color="red",
                label="Actual Data")
    plt.plot(lbf_x, lbf_y, color="cyan", label="Line of Best Fit (Degree 3)")

    plt.legend()
    plt.savefig("figures/logistic_accuracy.pdf", format="pdf")
    plt.close()

###############################################################################
# HELPER TO SPLIT X AND Y
###############################################################################

def get_X_and_y_from_partition(partition : Partition) \
                                            -> tuple[np.ndarray, np.ndarray]:
    """
    gets feature matrix X and class labels y from partition
    used when fitting sklearn model
    partition : to get X and y from
    return : X -- feature matrix
    return : y -- vector of class labels
    """
    p = len(partition.F)
    n = partition.n

    X = np.zeros((n,p))
    y = np.zeros(n)

    for i in range(n):
        # get each example object
        example = partition.data[i]

        y[i] = example.label

        # fill in each feature value
        for feature_index, feature in enumerate(example.features):
            # convert feature values from string to float where 1 is true and 0
            # is false
            value = example.features[feature]
            if value == "True": value = 1
            elif value == "False": value = 0

            X[i][feature_index] = value

    return X , y