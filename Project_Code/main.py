import file_setup
import Information_Gain
import Logistic_Regression



def main():
    file_setup.load_kaggle_data()

    train_partition, switch_points = file_setup.read_csv_to_discrete("data/water_potability_train.csv")
    test_partition, _ = file_setup.read_csv_to_discrete("data/water_potability_test.csv", switch_points) # ignoring switch points return

    
    features_sorted_max_info_gain, features_sorted_total_info_gain = Information_Gain.info_gain(train_partition)
    
    """
    for i, feature in enumerate(features_sorted_total_info_gain):
        if feature == "pH":
            features_sorted_total_info_gain[i] = "ph"
        if feature == "Organic Carbon" :
            features_sorted_total_info_gain[i] = "Organic_carbon"
    
    
    temp_features = ['Sulfate', 'ph', 'Chloramines', 'Hardness', 'Turbidity', 'Solids', 'Conductivity', 'Organic_carbon', 'Trihalomethanes']
            
    train_partition_cont = file_setup.read_csv_to_continuous("data/water_potability_train.csv")
    test_partition_cont = file_setup.read_csv_to_continuous("data/water_potability_test.csv")
    
    # logistic regression
    Logistic_Regression.run_lr_for_info_list(train_partition_cont, test_partition_cont, temp_features) """
    
    

if __name__ == "__main__": main()