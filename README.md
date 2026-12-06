# Machine Learning I Final Project💤📱
## By: Jacob Ellis, Maddie Smith, Jack Brennan, Anna Phillips, and Hannah Dykens
### Is phone usage/doom scrolling a significant predictor in the hours of sleep or quality of sleep someone will get?
  While doom scrolling was only noticeably present in the hierarchical clustering model, bedtime screen time minutes is a key predictor/component in many of the below models. In all cases where bedtime screen time minutes appear, it is associated with a negative impact on sleep hours and sleep quality score.



### 📁[`01_Kaggle_Cleaning_EDA`](./01_Kaggle_Cleaning_EDA)
Expansive EDA on the Kaggle data titled ["Sleep & Doomscrolling Habits Dataset"](https://www.kaggle.com/datasets/harpartapsingh13/sleep-and-doomscrolling-habits-dataset/data). This is a fully synthetic dataset since health data is very protected.

### 📁[`02_Models_No_Regularization`](./02_Models_No_Regularization)
[`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) provides initial data cleaning and implementation of a linear regression using all variables that are not sleep descriptors as predictors for sleep hours per night. This selection of variables is reflected throughout all models in this repository in order to attribute effects to habits and demographics. Overall, the linear model predicted most sleep hours to be between 6.5 to 8 when actual sleep hours were mostly between 6 and 9.5. This is strange and indicates to us that binning the sleep hours/lasso regularization may be helpful. Bedtime screen time minutes was by far the highest magnitude coefficient in this model with a value of -0.28 whereas the next closest magnitude coefficient is -0.16. 

[`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) implements both one vs. rest and multinomial regression to predict sleep quality score. The issue here is that the data is heavily skewed towards higher sleep qualities. Thus, we bin the lower sleep quality scores together to get bins of: poor (2-3), good(4), and best(5). The final model selected was multinomial over one vs. rest due to a 0.0011 difference in validation log loss between these models. Both models perform better than the baseline of choosing everyone to have the most common sleep quality score of "Best" in terms of validation log loss and macro F1. Ultimately, the multinomial regression test macro F1 is 0.33 and the test log loss is 0.44. This means the model had a difficult time predicting the more rare sleep quality scores.

### 📁[`03_Lasso_Regularization`](./03_Lasso_Regularization)
[`Lasso_MVR_Binned_Sleep_Hours_v1.ipynb`](03_Lasso_Regularization/Lasso_MVR_Binned_Sleep_Hours_v1.ipynb) implements one vs. rest and multinomial regression with lasso regularization to predict binned sleep hours. This is motivated by the insights gained from the initial linear regression. The chosen model based on validation set performance is one vs. rest regression with lasso which uses a fitted C-value of 0.15 based on five-fold cross-validation. The baseline for this model is that observations have the most common sleep hour bin of (7.0, 7.5] hours. Both one vs. rest with lasso and multinomial regression with lasso perform better than the baseline in all validation set metrics of log loss, accuracy, and macro F1. The selected regression, one vs. rest regression with lasso, performs in the following ways on the test set: 0.28 accuracy, 0.17 macro F1, and 1.63 log loss. This model does not perform well on sleep bins higher than 7.5 hours. Of note, the bedtime screen time minutes variable is a predictor in 5 of the 6 sleep hour bins with a 0.68 log odds coefficient for the (0.0, 6.5] hours of sleep bin. While these metrics are interesting, we were not floored by the performance metrics on the test set and thus explored different models.

[`Lasso_Sleep_MNR_V2.ipynb`](03_Lasso_Regularization/Lasso_Sleep_MNR_V2.ipynb) builds on [`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) from folder two by performing lasso on the one vs. rest and multinomial models to predict binned sleep quality score. The best model is the multinomial regression with lasso using a C-value of 0.08. This model is chosen because the validation log loss is 0.0025 lower than the one vs. rest regression with lasso. This keeps seven predictors across the three sleep quality bins. Each bin has predictors specific to its sleep quality score. All predictors went to zero for the "poor" bin. The most influential predictor in the "best" bin is bedtime screen time minutes with a coefficient of -0.72 log odds. The selected regression, multinomial with lasso, performs in the following ways on the test set: 0.85 accuracy, 0.33 macro F1, 0.40 log loss. This model continues to incorrectly identify a large share of the more rare bins, "poor" and "good." We are thus motivated to fit a KNN model with the same outcome variable of binned sleep quality score.

[`Sleep_LR_V1_lasso.ipynb`](03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb) builds on [`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) from folder two by performing lasso on the linear regression to predict continuous sleep hours. The lasso is done with an alpha of 0.02 which is chosen using five-fold cross-validation. This causes the linear regression to go from having 41 predictors to 8. The test adjusted R-squared rises from 0.14 to 0.19 with lasso and the test RMSE drops by 0.06 with lasso. We are still not satisfied with this linear regression due to predictions continuing to fall between 6.5 and 8 hours of sleep. Bedtime screen time minutes is the most dominant predictor in the regularized linear regression with a coefficient of -0.29. The next most dominant predictor only has a coefficient of -0.07.

### 📁[`04_KNN_and_Hierarchical_Clustering`](./04_KNN_and_Hierarchical_Clustering)
[`hierarchical_clustering_no_sleep_vars.ipynb`](04_KNN_and_Hierarchical_Clustering/hierarchical_clustering_no_sleep_vars.ipynb) performs hierarchical clustering with all possible outcomes of interest dropped. The number of groups that the data is split into (K) is determined by the value of K with the highest average silhouette score. K = 2 is thus chosen with a silhouette score of 0.06. This split results in two distinct groups in terms of average bedtime screen time minutes and average doomscroller status. We found that the group with a higher average bedtime screen time and a higher average doomscroller status tends to sleep 11 minutes less on average and have a 0.15 lower sleep quality score on average.

[`knn_no_sleep_vars.ipynb`](04_KNN_and_Hierarchical_Clustering/knn_no_sleep_vars.ipynb) performs k-nearest neighbors to predict binned sleep quality score. The chosen value of nine neighbors is determined using five-fold cross-validation accuracy. There is only one instance where this model predicts a bin that is not "Best" and it does not predict the correct bin in this instance. The accuracy for this model is consistent with the baseline of always predicting the bin "Best" because that is essentially what this model did. Thus, we do not gain further insight from this model.


### 📁[`05_Deliverables_and_Rubric`](./05_Deliverables_and_Rubric)
[`DS_6021_Final_Project_Rubric.pdf`](05_Deliverables_and_Rubric/DS_6021_Final_Project_Rubric.pdf) contains the rubric for our final presentation and dashboard.

[`AI_use_statement.pdf`](05_Deliverables_and_Rubric/AI_use_statement.pdf) details our choices regarding how and when we used AI.

This folder will also contain the PowerPoint presentation.

### 📁[`Dashboard`](./Dashboard) 
This folder contains all the information pertinent to running the dashboard. The dashboard was created with Streamlit and is hosted on Streamlit Community Cloud, with a Github Pages version that embeds the HTML.

[`app.py`](Dashboard/app.py): This is the file that Streamlit runs. It builds the tabs, text, cards, charts, and tooltips. It also loads the data and the model results and turns them into visuals. It doesn't train any models itself; it gets the results from the other two files.

[`models.py`](Dashboard/models.py): This file contains the code for every model: linear regression, the two logistic regressions, KNN, and hierarchical clustering. Each one is a copy of a group member's notebook, with the same variables, settings, and random seeds. It does the math and hands back plain results (numbers and tables) for app.py to display. When a group member changes a notebook, this is the file has to be updated to match.

[`precompute.py`](Dashboard/precompute.py): This runs all the models in models.py once, which takes about 4 minutes, and saves the results to model_results.pkl. The live app loads that file instead of training the models itself, which keeps it fast and within Streamlit Cloud's memory limit. This must be rerun, and the app rebooted, if models.py changes.

The dashboard is also reachable this link: https://ae-phillips.github.io/6021-Final-Project/. This is the same link that is in the "About" section of this repository.

### 📁[`docs`](./docs)
This folder contains information that creates the github.io page for our dashboard. The way the dashboard is set up makes it so that this folder must live on its own.


### [`.gitignore`](.gitignore)
This is a standard .gitignore file that we edited to ensure that personal computer or forked repository files are not pushed to the shared repository.




