import file_setup
import Information_Gain
import Logistic_Regression

from sklearn.linear_model import LogisticRegression as LogisticRegression

def main():
    file_setup.load_kaggle_data()

    train_partition, switch_points = file_setup.read_csv("data/water_potability_train.csv")
    test_partition, _ = file_setup.read_csv("data/water_potability_test.csv", switch_points) # ignoring switch points return

    Information_Gain.info_gain(train_partition)
    

if __name__ == '__main__': main()