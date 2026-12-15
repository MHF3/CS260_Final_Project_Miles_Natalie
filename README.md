# CS260_Final_Project_Miles_Natalie

## Lab Notebook

Natalie + Miles - 11/18 - 1 hr :
- read in dataset (kaggle)
- started converting features from continuous to discrete

Natalie - 11/19 - 1 hr :
- convert df to csv
- split into train and test partition
- finish functions that convert features from continuous to discrete
    (most of that code was taken from when I accidentally did it for lab 7 so it didn't take long to finalize)

Miles - 11/27 - 3 hr :
- formatting tweaks in file_setup
- Added info gain calculations (mostly same as lab 6)
- Created visualization of discrete features
* Visualization is too crammed, currently unsure how to fix

Natalie - 12/2 - 1 hr :
- created sklearn logistic regression on full train_partition and printed accuracy+confusion matrix

Miles - 12/2 - 1 hr :
- Working on adding secondary visualization of discrete features

Miles - 12/3 - 2 hr :
- Completed secondary visualization
- Improved original visualization
- Sorted original features via the information gain of the derived discrete features; currently considering both the original features with the greatest maximum of information gain and the greatest overall information gain

Natalie - 12/6 - 2 hr :
- Working on adjusting logistic regression to run with different numbers of features removed
- made a read_csv to create partitions with continuous features for sklearn logistic regression

Miles - 12/7 - 2 hr :
- Conducted basic research on the features of the dataset and how they might relate to potability

Miles - 12/8 - 1 hr :
- Minor improvement made to logistic regression

Natalie - 12/9 - 1 hr :
- Working on slideshow
- Heatmaps of logistic regression confusion matricies

Miles - 12/9 - 1 hr :
- Working on visualization of logistic regression accuracy

Natalie + Miles - 12/9 - 2 hr :
- Working on slideshow

Natalie - 12/11 - 1 hr :
- Fixed heatmap visual

Natalie - 12/13 - 2 hr :
- Fixed print formatting and heatmap titles
- Fixed comments on Logistic_Regression

Natalie - 12/14 - 1 hr :
- More formatting fixing, adding sources, etc

Miles - 12/15 - 2 hr :
- Moved lab notebook from text file to intended README
- Final tweaks to ensure formatting consistency and adherence to python style guidelines

## References

Bavaria, Devanshi, “Water Potability Dataset”, Kaggle, 23 Nov. 2023, www.kaggle.com/datasets/devanshibavaria/water-potability-dataset-with-10-parameteres?resource=download.

John Hunter, Darren Dale, Eric Firing, et al, "Annotated heatmap", *Matplotlib Examples*, (2012), https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html

Matplotlib Development Team, “Matplotlib.Pyplot.” *Matplotlib*, 11 Sept. 2026, https://matplotlib.org/stable/api/pyplot_summary.html.

Michael Waskom, "seaborn.heatmap", *Seaborn Documentation*, v0.13.2, (2024), https://seaborn.pydata.org/generated/seaborn.heatmap.html

Python Software Foundation, "shutil - High-level file operations", *Python Documentation*, (2026), https://docs.python.org/3.10/library/shutil.html

scikit-learn developers, "LogisticRegression", *Scikit Learn Documentation*, https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

## AI Reflection

Natalie reflection on use of AI tool:
I used ChatGPT for help with the formatting of the confusion heatmaps. I used the seaborn documentation to create each heatmap and the matplotlib documentation to put them into subplots, but I couldn't figure out how to only display one color bar for the entire plot, rather than each subplot having its own colorbar. ChatGPT gave me specific axis coordinates to get everything to fit in the right place so there was room for the colorbar, and it gave coordinates for that as well. This definitely sped up my process because I didn't have to go searching through documentation to find how to customize the axes, then play around with the sizing until it was correct. Its suggestion was helpful, surprisingly it was correct on the first try.