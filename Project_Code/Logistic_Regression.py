
import numpy as np
from sklearn.linear_model import LogisticRegression as LogisticRegression

def main() :
    #put these into main.py when done
    X_train, y_train = Logistic_Regression.get_X_and_y_from_partition(train_partition)
    sklearn_model = LogisticRegression(max_iter=1000)
    sklearn_model.fit(X_train, y_train)
    Logistic_Regression.print_confusion_matrix(sklearn_model, test_partition)
  pass
  
  
def get_X_and_y_from_partition(partition) :
    """
    gets feature matrix X and class labels y from partition
    used in SGD()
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


#########################################
# CONFUSION MATRIX METHODS
#########################################
    
def print_confusion_matrix(sklearn_model, partition):
    """
    prints the confusion matrix and accuracy of the model
    lr_model : trained logistic regression model used to classify the examples
    partition : dataset to evaluate
    sklearn_model : pass in the model created by sklearn if that is the confusion
        matrix we want to compute. This makes the function use the built-in
        predict method instead of my created classify() method
    """
    
    num_correct, accuracy = compute_accuracy(sklearn_model, partition)
    confusion_matrix = compute_confusion_matrix(sklearn_model, partition)
    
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
    
    
def compute_confusion_matrix(sklearn_model, partition):
    """
    computes the confusion matrix using classify() to give the predicted label
    lr_model : trained logistic regression model used to classify the examples
    partition : dataset to evaluate
    sklearn_model : pass in the model created by sklearn if that is the confusion
        matrix we want to compute. This makes the function use the built-in
        predict method instead of my created classify() method
    return : K * K confusion matrix where rows are the actual classes and columns
        are the predicted classes
    """
    
    matrix = np.zeros((2,2)) # 2 by 2 matrix
    
    X_orig, y = sklearn_model.get_X_and_y_from_partition(partition)
        
    y_pred = sklearn_model.predict(X_orig) 
    
    for i in range(len(y_pred)) :
        y_i = y[i] 
        y_i = int(y_i)
        y_hat = int(y_pred[i])
        
        matrix[y_i][y_hat] += 1
            
    return matrix

    
def compute_accuracy(sklearn_model, partition):
    """
    computes the accuracy of using logistic regression on a dataset partition
    to classify test partition examples
    lr_model : trained logistic regression model used to classify the examples
    partition : dataset to evaluate
    sklearn_model : pass in the model created by sklearn if that is the confusion
        matrix we want to compute. This makes the function use the built-in
        predict method instead of my created classify() method
    return : num_correct - number of examples classified correctly
            accuracy - num_correct / total examples
    """

    num_correct = 0
    
    X_orig, y = sklearn_model.get_X_and_y_from_partition(partition)
        
    y_pred = sklearn_model.predict(X_orig) 
    
    for i in range(len(y_pred)) :
        y_i = y[i] 
        y_i = int(y_i)
        y_hat = int(y_pred[i])
        
        if y_i == y_hat :
            num_correct += 1
    
    accuracy = num_correct/partition.n

    return num_correct, accuracy


if __name__ == "__main__":
    main()