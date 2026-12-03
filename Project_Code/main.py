import file_setup
import Information_Gain
import Logistic_Regression



def main():
    file_setup.load_kaggle_data()

    train_partition, switch_points = file_setup.read_csv("data/water_potability_train.csv")
    test_partition, _ = file_setup.read_csv("data/water_potability_test.csv", switch_points) # ignoring switch points return

    features_sorted_max_info_gain, features_sorted_total_info_gain = Information_Gain.info_gain(train_partition)

    # logistic regression on full dataset
    Logistic_Regression.logistic_regression(train_partition, test_partition)

if __name__ == "__main__": main()