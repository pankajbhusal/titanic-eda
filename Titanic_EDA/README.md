TITANIC SURVIVAL ANALYSIS: EXPLORATORY DATA ANALYSIS (EDA)

An exploratory data analysis of the Titanic passenger dataset, built to find out which passengers were more likely to survive, and why.


PROJECT GOAL
Explore the data, clean it, create useful features, and find the patterns behind survival, ready for a future machine learning model.


DATASET
Source: Kaggle, "Titanic - Machine Learning from Disaster" (train.csv)
Size: 891 passengers, 12 columns
Target column: Survived (0 = died, 1 = survived)

Main columns:
- Pclass: ticket class (1st, 2nd, 3rd)
- Sex: male or female
- Age: age in years
- SibSp: number of siblings or spouses aboard
- Parch: number of parents or children aboard
- Fare: ticket price
- Embarked: port of boarding (S, C, Q)
- Cabin: cabin number (mostly missing)


APPROACH (8 EDA STEPS)
1. Understand the problem and the data
2. Import and inspect the data
3. Handle missing values
4. Explore data characteristics
5. Transform data and engineer features
6. Visualize relationships
7. Handle outliers
8. Communicate findings


DATA CLEANING
- Cabin: 687 values missing (about 77%). Dropped, because it was too empty to be reliable.
- Age: 177 values missing (about 20%). Filled with the median (28), because the median is not pulled by extreme ages.
- Embarked: 2 values missing. Filled with the most common port, because only 2 values were affected.
- Fare: heavily skewed. Applied a log transform to reduce the effect of very expensive tickets.
- Fare outliers: 116 rows. Kept them, because 104 are 1st-class passengers, so they are real values and not errors.


FEATURE ENGINEERING
- FamilySize = SibSp + Parch + 1
- IsAlone = 1 if the passenger travelled without family
- AgeGroup = Age grouped into Child, Teen, Young Adult, Adult, Senior
- Title = taken from the Name column (Mr, Mrs, Miss, Master, Rare)
- Fare_log = log transform of Fare


KEY FINDINGS
- Overall survival rate was about 38%.
- Women survived at about 74%, compared to about 19% for men.
- Survival dropped with ticket class: about 63% in 1st, 47% in 2nd, and 24% in 3rd.
- Children had a higher survival rate than other age groups.
- Sex and Pclass have the strongest relationship with survival.


LIMITATIONS
- About 20% of ages were estimated, which may hide real patterns.
- Correlation does not prove causation. Class and sex are linked to other factors.
- A few passengers have Fare = 0, which may be a data-quality issue.


NEXT STEPS
- Build classification models (logistic regression, random forest) to predict survival.
- Fill missing ages using the median for each Title instead of one overall median.
- Evaluate the models with cross-validation and compare them.


TOOLS USED
Python, pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook


HOW TO RUN
1. Download or clone the repository.
2. Install the requirements: pip install -r requirements.txt
3. Open the notebook: jupyter notebook titanic_eda.ipynb


PROJECT FILES
- README: this file
- requirements.txt: list of Python libraries
- titanic_eda.ipynb: the analysis notebook
- data/train.csv: the dataset



AUTHOR
Pankaj Bhusal
