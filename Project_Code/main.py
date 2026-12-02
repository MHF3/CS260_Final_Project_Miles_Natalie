import file_setup
import Information_Gain
import Logistic_Regression

from sklearn.linear_model import LogisticRegression as LogisticRegression

def main():
    file_setup.load_kaggle_data()

    train_partition, switch_points = file_setup.read_csv("data/water_potability_train.csv")
    test_partition, _ = file_setup.read_csv("data/water_potability_test.csv", switch_points) # ignoring switch points return

    Information_Gain.info_gain(train_partition)
    
    X_train, y_train = Logistic_Regression.get_X_and_y_from_partition(train_partition)
    sklearn_model = LogisticRegression(max_iter=10000)
    sklearn_model.fit(X_train, y_train)
    Logistic_Regression.print_confusion_matrix(sklearn_model, test_partition)

if __name__ == '__main__': main()