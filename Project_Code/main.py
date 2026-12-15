"""
Running all parts of the project: file loading/setup, information gain,
logistic regression/confusion matricies.
Authors : Miles Fagan, Natalie Queenan
Date : 12/15/26
"""

###############################################################################
# IMPORTS
###############################################################################

import file_setup
import Information_Gain
import Logistic_Regression
import shutil

###############################################################################
# MAIN
###############################################################################

def main():
    file_setup.load_kaggle_data()

    # train and test partitions for discrete data
    train_partition, switch_points = \
        file_setup.read_csv_to_discrete("data/water_potability_train.csv")
    test_partition, _ = \
        file_setup.read_csv_to_discrete("data/water_potability_test.csv",
                                        switch_points)

    # information gain - we decided that the total info gain would be a better
    # measure than the max, so although we tracked both to be thorough the
    # total info gain is what will be used
    features_sorted_max_info_gain, features_sorted_total_info_gain = \
        Information_Gain.info_gain(train_partition)

    for i, feature in enumerate(features_sorted_total_info_gain):
        if feature == "pH": features_sorted_total_info_gain[i] = "ph"
        if feature == "Organic Carbon":
            features_sorted_total_info_gain[i] = "Organic_carbon"

    # just used this so I wouldn't have to rerun the information gain
    # calculations when I was doing minor logistic regression/formatting fixes
    # temp_features = ["Sulfate", "ph", "Chloramines", "Hardness", "Turbidity",
    #                  "Solids", "Conductivity", "Organic_carbon",
    #                  "Trihalomethanes"]

    print("-" * shutil.get_terminal_size().columns)
    print("\nWATER FEATURES SORTED FROM MOST TO LEAST TOTAL INFORMATION GAIN:",
          features_sorted_total_info_gain)

    # train and test partitions for continuous data
    train_partition_cont = \
        file_setup.read_csv_to_continuous("data/water_potability_train.csv")
    test_partition_cont = \
        file_setup.read_csv_to_continuous("data/water_potability_test.csv")

    # logistic regression + confusion matricies
    Logistic_Regression.run_lr_for_info_list(train_partition_cont,
                                             test_partition_cont,
                                             features_sorted_total_info_gain)

if __name__ == "__main__": main()