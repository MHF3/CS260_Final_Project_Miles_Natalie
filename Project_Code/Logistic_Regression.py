"""
Contains functions used when creating and evaluating sklearn
    logistic regression model
Author : Natalie Queenan
"""

import numpy as np

from file_setup import Partition
from sklearn.linear_model import LogisticRegression as LogisticRegression
from sklearn.preprocessing import StandardScaler

#########################################
# LOGISTIC REGRESSIONS
#########################################

def run_lr_for_info_list(train_partition : Partition, test_partition : Partition, feature_list : list[str]) -> None:

    # matrix indicies of features to remove
    feature_indices : list[int] = []
    for feature in feature_list :
        feature_indices.append(train_partition.feature_to_number[feature])

    for i in range(len(feature_indices)):
        # Remove the least important i features
        logistic_regression(train_partition, test_partition, feature_indices[len(feature_indices)-i:])


def logistic_regression(train_partition : Partition, test_partition : Partition, removed_indicies : list[int] = []) :
    """
    creates sklearn logistic regression model then prints the
        accuracy and confusion matrix of running the model on the
        test partition
    uses print_confusion_matrix()
    """

    X_train, y_train = get_X_and_y_from_partition(train_partition)
    X_train_removed = np.delete(X_train, removed_indicies, axis=1)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_removed)
    sklearn_model = LogisticRegression(max_iter=10000, class_weight='balanced')
    sklearn_model.fit(X_train_scaled, y_train)
    print_confusion_matrix(sklearn_model, test_partition, scaler, removed_indicies)


#########################################
# CONFUSION MATRIX METHODS
#########################################

def print_confusion_matrix(sklearn_model : LogisticRegression, partition : Partition, scaler : StandardScaler, removed_indicies : list[int] = []):
    """
    prints the confusion matrix and accuracy of the model
    used in logistic_regression()
    sklearn_model : trained sklearn logistic regression model used to classify the examples
    partition : dataset to evaluate
    """

    # FIXME temp step to labeling of what features are included per confusion matrix
    print(f'\n{removed_indicies}')

    num_correct, accuracy = compute_accuracy(sklearn_model, partition, scaler, removed_indicies)
    confusion_matrix = compute_confusion_matrix(sklearn_model, partition, scaler, removed_indicies)

    # print accuracy
    print(f"Accuracy: {accuracy} ({num_correct} out of {partition.n} correct)\n")

    # print confusion matrix
    print("prediction".center(6 + 3 * 2))
    print("     ", end = "")
    for i in range(2):
        print(f"{int(i):3}", end = "")
    print()

    print("-" * (6 + 3 * 2))
    for i in range(2) :
        print (i,"|  ", end = "")
        for value in confusion_matrix[i]:
            print(f"{int(value):3}", end = "")
        print()


def compute_confusion_matrix(sklearn_model : LogisticRegression, partition : Partition, scaler : StandardScaler, removed_indicies : list[int] = []):
    """
    computes the confusion matrix using classify() to give the predicted label
    sklearn_model : trained sklearn logistic regression model used to classify the examples
    partition : dataset to evaluate
    return : K * K confusion matrix where rows are the actual classes and columns
        are the predicted classes
    """

    matrix = np.zeros((2,2)) # 2 by 2 matrix

    X_orig, y = get_X_and_y_from_partition(partition)
    X_orig_removed = np.delete(X_orig, removed_indicies, axis=1)
    X_orig_scaled = scaler.transform(X_orig_removed)

    y_pred = sklearn_model.predict(X_orig_scaled)

    for i in range(len(y_pred)) :
        y_i = y[i]
        y_i = int(y_i)
        y_hat = int(y_pred[i])

        matrix[y_i][y_hat] += 1

    return matrix


def compute_accuracy(sklearn_model : LogisticRegression, partition : Partition, scaler : StandardScaler, removed_indicies : list[int] = []):
    """
    computes the accuracy of using logistic regression on a dataset partition
    to classify test partition examples
    sklearn_model : trained sklearn logistic regression model used to classify the examples
    partition : dataset to evaluate
    return : num_correct - number of examples classified correctly
            accuracy - num_correct / total examples
    """

    num_correct = 0

    X_orig, y = get_X_and_y_from_partition(partition)
    X_orig_removed = np.delete(X_orig, removed_indicies, axis=1)
    X_orig_scaled = scaler.transform(X_orig_removed)

    y_pred = sklearn_model.predict(X_orig_scaled)

    for i in range(len(y_pred)) :
        y_i = y[i]
        y_i = int(y_i)
        y_hat = int(y_pred[i])

        if y_i == y_hat :
            num_correct += 1

    accuracy = num_correct/partition.n

    return num_correct, accuracy


#########################################
# HELPER TO SPLIT X AND y
#########################################

def get_X_and_y_from_partition(partition : Partition) -> tuple[np.ndarray, np.ndarray] :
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

    for i in range(n) :
        # get each example object
        example = partition.data[i]

        y[i] = example.label

        # fill in each feature value
        for feature_index, feature in enumerate(example.features) :

            # convert feature values from string to float where 1 is true 0 is false
            value = example.features[feature]
            if value == "True" :
                value = 1
            elif value == "False" :
                value = 0

            X[i][feature_index] = value

    return X , y

'''
if __name__ == "__main__":
    main()
    '''