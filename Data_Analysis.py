#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import math
from skopt import BayesSearchCV
from skopt.space import Real, Integer


# In[2]:


#Data Science Project part 1
df = pd.read_csv('insurance.csv')


print("First 5 rows:")
display(df.head())


print("Data Info:")
df.info()


print("\nStatistical Summary:")
display(df.describe())


missing_values = df.isnull().sum()
print("\nMissing values count per column:")
print(missing_values)

#remove missing values (this step isnt necicary as there isn't any missing values in the data )
df['bmi'].fillna(df['bmi'].mean(), inplace=True) 


def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower_bound) & (dataframe[column] <= upper_bound)]


plt.figure(figsize=(6,4))
sns.boxplot(x=df['charges'])
plt.title("Boxplot of charges before outlier removal")
plt.show()


df_cleaned = remove_outliers_iqr(df, 'charges').copy() 

plt.figure(figsize=(6,4))
sns.boxplot(x=df_cleaned['charges'])
plt.title("Boxplot of charges after outlier removal")
plt.show()


print("\nData types before conversion:")
print(df_cleaned.dtypes)


categorical_cols = ['sex', 'smoker', 'region']
for col in categorical_cols:
    df_cleaned.loc[:, col] = df_cleaned[col].astype('category')


print("\nData types after conversion:")
print(df_cleaned.dtypes)


df_cleaned.to_csv('insurance_cleaned.csv', index=False)
print("\nCleaned dataset created and saved as 'insurance_cleaned.csv'.")
print("Cleaning and preprocessing completed.")


age_counts = df_cleaned['age'].value_counts().sort_index()
print("\nAge distribution before adjustment:")
display(age_counts)


other_ages = age_counts.drop(labels=[18, 19], errors='ignore')  
if len(other_ages) > 0:
    target_frequency = int(round(other_ages.mean()))
    print(f"Target frequency for balancing ages based on average frequency of other ages: {target_frequency}")
else:
    target_frequency = None

if target_frequency is not None:
    for age_to_adjust in [18, 19]:
        if age_to_adjust in age_counts and age_counts[age_to_adjust] > target_frequency:
            excess_count = age_counts[age_to_adjust] - target_frequency
            
            indices_to_remove = df_cleaned[df_cleaned['age'] == age_to_adjust].sample(n=excess_count, random_state=42).index
            df_cleaned.drop(indices_to_remove, inplace=True)
            print(f"Removed {excess_count} rows to balance age {age_to_adjust} to approximately {target_frequency}.")

    
    new_age_counts = df_cleaned['age'].value_counts().sort_index()
    print("\nAge distribution after adjustment:")
    display(new_age_counts)

    
    df_cleaned.to_csv('insurance_cleaned_balanced.csv', index=False)
    print("\nBalanced dataset created and saved as 'insurance_cleaned_balanced.csv'.")
else:
    print("\nNo balancing performed lack of sufficient different ages.")


# In[3]:


#Data Science Project part 2

# Assuming df_cleaned is still loaded, if not un # the line below
# df_cleaned = pd.read_csv('insurance_cleaned.csv')


smoker_cost = df_cleaned.groupby('smoker')['charges'].mean().reset_index()
print("Average Charges by Smoking Status:")
display(smoker_cost)


avg_smoker = smoker_cost.loc[smoker_cost['smoker'] == 'yes', 'charges'].values[0]
avg_non_smoker = smoker_cost.loc[smoker_cost['smoker'] == 'no', 'charges'].values[0]


percentage_increase_smoker = ((avg_smoker - avg_non_smoker) / avg_non_smoker) * 100
print(f"Percentage increase in charges for smokers compared to non-smokers: {percentage_increase_smoker:.2f}%")


female_df = df_cleaned[df_cleaned['sex'] == 'female']
children_cost = female_df.groupby('children')['charges'].mean().reset_index()
print("\nAverage Charges by Number of Children (Females Only):")
display(children_cost)


corr_children_charges_female = female_df[['children', 'charges']].corr().iloc[0,1]
print(f"Correlation between number of children and charges (females only): {corr_children_charges_female:.4f}")


smoker_by_sex = df_cleaned.groupby('sex')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
print("\nPercentage of Smokers by Sex:")
display(smoker_by_sex)


male_smoker_pct = smoker_by_sex.loc[(smoker_by_sex['sex'] == 'male') & (smoker_by_sex['smoker'] == 'yes'), 'percentage'].values[0]
female_smoker_pct = smoker_by_sex.loc[(smoker_by_sex['sex'] == 'female') & (smoker_by_sex['smoker'] == 'yes'), 'percentage'].values[0]


male_over_female = ((male_smoker_pct - female_smoker_pct) / female_smoker_pct) * 100
print(f"Men are {male_over_female:.2f}% more likely to smoke than women.")


region_cost = df_cleaned.groupby('region')['charges'].agg(['mean', 'median', 'count']).reset_index()
print("\nCost Differences by Region:")
display(region_cost)


children_smoke = df_cleaned.groupby('children')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
print("\nPercentage of Smokers by Number of Children:")
display(children_smoke)


age_smoke = df_cleaned.groupby('age')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
age_smoke = age_smoke[age_smoke['smoker'] == 'yes']


print("\nPercentage of Smokers by Age (first 10 rows):")
display(age_smoke.head(10))


plt.figure(figsize=(10,5))
sns.lineplot(data=age_smoke, x='age', y='percentage', marker='o')
plt.title("Percentage of Smokers by Age")
plt.xlabel("Age")
plt.ylabel("Percentage of Smokers (%)")
plt.grid(True)
plt.show()


pivot_region_smoker = pd.pivot_table(df_cleaned, values='charges', index='region', columns='smoker', aggfunc='mean')
print("\nPivot Table of Average Charges by Region and Smoker Status:")
display(pivot_region_smoker)


pivot_region_smoker['Percentage Increase (Smoker vs Non-Smoker)'] = ((pivot_region_smoker['yes'] - pivot_region_smoker['no']) / pivot_region_smoker['no']) * 100

print("\nPivot Table with Percentage Increase of Smoker Charges Over Non-Smoker Charges by Region:")
display(pivot_region_smoker)


# In[4]:


#Data Science Project part 3

# Assuming df_cleaned is still available, if not un # the line below 
# df_cleaned = pd.read_csv('insurance_cleaned.csv')

sns.set_style("whitegrid")




smoker_cost = df_cleaned.groupby('smoker')['charges'].mean().reset_index()
avg_smoker = smoker_cost.loc[smoker_cost['smoker'] == 'yes', 'charges'].values[0]
avg_non_smoker = smoker_cost.loc[smoker_cost['smoker'] == 'no', 'charges'].values[0]
percentage_increase_smoker = ((avg_smoker - avg_non_smoker) / avg_non_smoker) * 100


female_df = df_cleaned[df_cleaned['sex'] == 'female']
children_cost = female_df.groupby('children')['charges'].mean().reset_index()
corr_children_charges_female = female_df[['children','charges']].corr().iloc[0,1]


smoker_by_sex = df_cleaned.groupby('sex')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
male_smoker_pct = smoker_by_sex.loc[(smoker_by_sex['sex'] == 'male') & (smoker_by_sex['smoker'] == 'yes'), 'percentage'].values[0]
female_smoker_pct = smoker_by_sex.loc[(smoker_by_sex['sex'] == 'female') & (smoker_by_sex['smoker'] == 'yes'), 'percentage'].values[0]
male_over_female = ((male_smoker_pct - female_smoker_pct) / female_smoker_pct) * 100


region_cost = df_cleaned.groupby('region')['charges'].agg(['mean', 'median', 'count']).reset_index()


children_smoke = df_cleaned.groupby('children')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
children_smoke_yes = children_smoke[children_smoke['smoker'] == 'yes']


age_smoke = df_cleaned.groupby('age')['smoker'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
age_smoke = age_smoke[age_smoke['smoker'] == 'yes']





age_counts = df_cleaned['age'].value_counts().sort_index()
plt.figure(figsize=(8,5))
sns.lineplot(x=age_counts.index, y=age_counts.values, marker='o', color='skyblue')
plt.title('Distribution of Age')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()


bmi_counts = df_cleaned['bmi'].value_counts().sort_index()
plt.figure(figsize=(8,5))
sns.lineplot(x=bmi_counts.index, y=bmi_counts.values, marker='o', color='salmon')
plt.title('Distribution of BMI')
plt.xlabel('BMI')
plt.ylabel('Count')
plt.show()


fig, axes = plt.subplots(1, 3, figsize=(18, 5))


sns.countplot(x='sex', data=df_cleaned, color=sns.color_palette('pastel')[0], ax=axes[0])
axes[0].set_title('Count of Sex')


sns.countplot(x='smoker', data=df_cleaned, color=sns.color_palette('pastel')[1], ax=axes[1])
axes[1].set_title('Count of Smokers')


sns.countplot(x='region', data=df_cleaned, color=sns.color_palette('pastel')[2], ax=axes[2])
axes[2].set_title('Count by Region')
axes[2].tick_params(axis='x', rotation=45)


plt.tight_layout()
plt.show()


plt.figure(figsize=(8,5))
sns.scatterplot(x='bmi', y='charges', data=df_cleaned, hue='smoker', palette='deep')
plt.title('BMI vs. Charges by Smoking Status')
plt.xlabel('BMI')
plt.ylabel('Charges')
plt.legend(title='Smoker')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x='age', y='charges', data=df_cleaned, hue='smoker', palette='coolwarm')
plt.title('Age vs. Charges by Smoking Status')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.show()


plt.figure(figsize=(6,5))
sns.boxplot(x='smoker', y='charges', data=df_cleaned, color=sns.color_palette('pastel')[0])
plt.title('Charges by Smoking Status')
plt.xlabel('Smoker')
plt.ylabel('Charges')
plt.show()

plt.figure(figsize=(6,5))
sns.boxplot(x='sex', y='charges', data=df_cleaned, color=sns.color_palette('pastel')[1])
plt.title('Charges by Sex')
plt.xlabel('Sex')
plt.ylabel('Charges')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='region', y='charges', data=df_cleaned, color=sns.color_palette('pastel')[2])
plt.title('Charges by Region')
plt.xlabel('Region')
plt.ylabel('Charges')
plt.xticks(rotation=45)
plt.show()


numeric_cols = ['age', 'bmi', 'children', 'charges']
corr_matrix = df_cleaned[numeric_cols].corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap='Blues', fmt='.2f', square=True)
plt.title('Correlation Heatmap of Numeric Features')
plt.show()





plt.figure(figsize=(6,5))
sns.barplot(x='smoker', y='charges', data=df_cleaned, errorbar=None, color=sns.color_palette('pastel')[0])
plt.title(f'Average Charges by Smoking Status (+{percentage_increase_smoker:.2f}% vs Non-Smoker)')
plt.xlabel('Smoker')
plt.ylabel('Average Charges')
plt.show()


plt.figure(figsize=(8,5))
sns.barplot(x='children', y='charges', data=children_cost, errorbar=None, color='purple')
plt.title(f'Average Charges by Number of Children (Females) (Corr={corr_children_charges_female:.2f})')
plt.xlabel('Number of Children')
plt.ylabel('Average Charges')
plt.show()


smoker_percentage_sex = smoker_by_sex[smoker_by_sex['smoker'] == 'yes']
plt.figure(figsize=(6,5))
sns.barplot(x='sex', y='percentage', data=smoker_percentage_sex, errorbar=None, color=sns.color_palette('pastel')[1])
plt.title(f'Percentage of Smokers by Sex (Men are {male_over_female:.2f}% more likely)')
plt.xlabel('Sex')
plt.ylabel('Percentage of Smokers (%)')
plt.show()


plt.figure(figsize=(8,5))
sns.barplot(x='region', y='mean', data=region_cost, errorbar=None, color=sns.color_palette('pastel')[2])
plt.title('Average Charges by Region')
plt.xlabel('Region')
plt.ylabel('Average Charges')
plt.xticks(rotation=45)
plt.show()


plt.figure(figsize=(8,5))
sns.barplot(x='children', y='percentage', data=children_smoke_yes, errorbar=None, color='green')
plt.title('Percentage of Smokers by Number of Children')
plt.xlabel('Number of Children')
plt.ylabel('Percentage of Smokers (%)')
plt.show()


plt.figure(figsize=(10,5))
sns.lineplot(x='age', y='percentage', data=age_smoke, marker='o', color='orange')
plt.title('Percentage of Smokers by Age')
plt.xlabel('Age')
plt.ylabel('Percentage of Smokers (%)')
plt.grid(True)
plt.show()


# In[4]:


#Machine Learning Project part 1


df_prepared = pd.read_csv('insurance_cleaned_balanced.csv')


target = 'charges'
features = df_prepared.columns.drop(target)

X = df_prepared[features].copy()
y = df_prepared[target].copy()


categorical_features = ['sex', 'smoker', 'region']
numeric_features = ['age', 'bmi', 'children']


numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))  
])


preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)


data_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor)
])


data_pipeline.fit(X_train, y_train)


X_train_transformed = data_pipeline.transform(X_train)
X_test_transformed = data_pipeline.transform(X_test)


print("Data Ingestion and Preparation completed successfully.")
print("Shapes of data: ")
print("X_train:", X_train_transformed.shape, "y_train:", y_train.shape)
print("X_test:", X_test_transformed.shape, "y_test:", y_test.shape)


# In[5]:


#Machine Learning Project part 2

models = {
    'LinearRegression': LinearRegression(),
    'RandomForest': RandomForestRegressor(random_state=42),
    'GradientBoosting': GradientBoostingRegressor(random_state=42)
}


model_scores = {}


for model_name, model in models.items():
    
    scores = cross_val_score(model, X_train_transformed, y_train, 
                             scoring='neg_mean_squared_error', cv=5)
    rmse_scores = np.sqrt(-scores)
    model_scores[model_name] = rmse_scores
    print(f"{model_name}:")
    print(f"RMSE scores: {rmse_scores}")
    print(f"Mean RMSE: {rmse_scores.mean():.4f}, Std: {rmse_scores.std():.4f}\n")


best_model_name = None
best_mean_score = float('inf')
for model_name, scores in model_scores.items():
    mean_score = scores.mean()
    if mean_score < best_mean_score:
        best_mean_score = mean_score
        best_model_name = model_name

print(f"Best model based on CV performance: {best_model_name} with Mean RMSE: {best_mean_score:.4f}")


best_model = models[best_model_name]
best_model.fit(X_train_transformed, y_train)


print("Model Training and Selection completed.")


# In[6]:


#Machine Learning Project part 3
y_pred = best_model.predict(X_test_transformed)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation on Test Set:")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")


baseline_prediction = np.mean(y_train)
baseline_mae = mean_absolute_error(y_test, [baseline_prediction]*len(y_test))
baseline_rmse = np.sqrt(mean_squared_error(y_test, [baseline_prediction]*len(y_test)))
print("\nBaseline Model (Mean Predictor) Comparison:")
print(f"Baseline MAE:  {baseline_mae:.4f}")
print(f"Baseline RMSE: {baseline_rmse:.4f}")


plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred, color='blue', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Predicted vs Actual Charges")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.grid(True)
plt.show()


residuals = y_test - y_pred
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_pred, y=residuals, color='green', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', lw=2)
plt.title("Residuals vs Predicted")
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid(True)
plt.show()

print("Model Evaluation and Performance completed.")


# In[8]:


#Machine Learning Project part 4

param_space = {
    'n_estimators': Integer(100, 1000),
    'max_depth': Integer(3, 10),
    'learning_rate': Real(0.01, 0.2, prior='log-uniform'),
    'subsample': Real(0.5, 1.0, prior='uniform')
}


model = GradientBoostingRegressor(random_state=42)


bayes_search = BayesSearchCV(
    estimator=model,
    search_spaces=param_space,
    scoring='neg_mean_squared_error',
    n_iter=20,        
    cv=5,             
    random_state=42,
    verbose=2,
    n_jobs=-1
)


bayes_search.fit(X_train_transformed, y_train)


print("Best hyperparameters found by Bayesian Optimization:")
print(bayes_search.best_params_)


best_tuned_model = bayes_search.best_estimator_


scores = bayes_search.cv_results_['mean_test_score']
print("\nCV results (negative MSE):", scores)


best_cv_neg_mse = bayes_search.best_score_
best_cv_rmse = np.sqrt(-best_cv_neg_mse)
print(f"Best CV RMSE after tuning: {best_cv_rmse:.4f}")

print("Hyperparameter Tuning and Optimization completed.")


# In[9]:


#Machine Learning Project part 5


y_pred_tuned = best_tuned_model.predict(X_test_transformed)


mae_tuned = mean_absolute_error(y_test, y_pred_tuned)
mse_tuned = mean_squared_error(y_test, y_pred_tuned)
rmse_tuned = np.sqrt(mse_tuned)
r2_tuned = r2_score(y_test, y_pred_tuned)

print("Tuned Model Evaluation on Test Set:")
print(f"MAE:  {mae_tuned:.4f}")
print(f"MSE:  {mse_tuned:.4f}")
print(f"RMSE: {rmse_tuned:.4f}")
print(f"R²:   {r2_tuned:.4f}")


y_pred_untuned = best_model.predict(X_test_transformed)
rmse_untuned = np.sqrt(mean_squared_error(y_test, y_pred_untuned))
print(f"Improvement in RMSE: {rmse_untuned - rmse_tuned:.4f}")


plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred_tuned, color='blue', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Tuned Model: Predicted vs Actual Charges")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.grid(True)
plt.show()


residuals_tuned = y_test - y_pred_tuned
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_pred_tuned, y=residuals_tuned, color='green', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', lw=2)
plt.title("Tuned Model: Residuals vs Predicted")
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid(True)
plt.show()

print("Prediction and evaluation with the tuned model completed.")


# In[10]:


#Machine Learning Project part 6

df_prepared = pd.read_csv('insurance_cleaned_balanced.csv')


target = 'charges'
features = df_prepared.columns.drop(target)


X = df_prepared[features].copy()
y = df_prepared[target].copy()


X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
    X, y, test_size=0.30, random_state=123  
)


X_test_new_transformed = data_pipeline.transform(X_test_new)


y_pred_new = best_tuned_model.predict(X_test_new_transformed)


test_results = X_test_new.copy()
test_results['actual'] = y_test_new.values
test_results['predicted'] = y_pred_new


grouped = test_results.groupby(['age', 'smoker']).agg(
    avg_actual=('actual', 'mean'),
    avg_predicted=('predicted', 'mean')
).reset_index()


smoker_data = grouped[grouped['smoker'] == 'yes']
non_smoker_data = grouped[grouped['smoker'] == 'no']

plt.figure(figsize=(10,6))


sns.lineplot(x='age', y='avg_actual', data=smoker_data, label='Smoker - Actual', color='red', linestyle='--')
sns.lineplot(x='age', y='avg_predicted', data=smoker_data, label='Smoker - Predicted', color='red')


sns.lineplot(x='age', y='avg_actual', data=non_smoker_data, label='Non-Smoker - Actual', color='blue', linestyle='--')
sns.lineplot(x='age', y='avg_predicted', data=non_smoker_data, label='Non-Smoker - Predicted', color='blue')

plt.title('Comparison of Actual vs Predicted Charges by Age and Smoking Status (Test Set)')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.grid(True)
plt.legend()
plt.show()


# In[5]:


#Machine Learning Project combined


df_prepared = pd.read_csv('insurance_cleaned_balanced.csv')
target = 'charges'
features = df_prepared.columns.drop(target)

X = df_prepared[features].copy()
y = df_prepared[target].copy()

categorical_features = ['sex', 'smoker', 'region']
numeric_features = ['age', 'bmi', 'children']

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

print("Data Ingestion and Preparation completed successfully.")


models = {
    'LinearRegression': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ]),
    'RandomForest': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ]),
    'GradientBoosting': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(random_state=42))
    ])
}

model_scores = {}
for model_name, pipeline_model in models.items():
    scores = cross_val_score(pipeline_model, X_train, y_train, 
                             scoring='neg_mean_squared_error', cv=5)
    rmse_scores = np.sqrt(-scores)
    model_scores[model_name] = rmse_scores.mean()
    print(f"{model_name} Mean RMSE: {rmse_scores.mean():.4f} (Std: {rmse_scores.std():.4f})")

best_model_name = min(model_scores, key=model_scores.get)
print(f"Best model based on CV performance: {best_model_name} with Mean RMSE: {model_scores[best_model_name]:.4f}")

pipeline = models['GradientBoosting']
pipeline.fit(X_train, y_train)

print("Initial Model Training and Selection completed.")


y_pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nInitial Model Evaluation on Test Set:")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")


baseline_prediction = np.mean(y_train)
baseline_mae = mean_absolute_error(y_test, [baseline_prediction]*len(y_test))
baseline_rmse = np.sqrt(mean_squared_error(y_test, [baseline_prediction]*len(y_test)))
print("\nBaseline Model Comparison:")
print(f"Baseline MAE: {baseline_mae:.4f}")
print(f"Baseline RMSE: {baseline_rmse:.4f}")


plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred, color='blue', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Initial Model: Predicted vs Actual Charges")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.grid(True)
plt.show()

residuals = y_test - y_pred
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_pred, y=residuals, color='green', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', lw=2)
plt.title("Initial Model: Residuals vs Predicted")
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid(True)
plt.show()


param_space = {
    'regressor__n_estimators': Integer(100, 1000),
    'regressor__max_depth': Integer(3, 10),
    'regressor__learning_rate': Real(0.01, 0.2, prior='log-uniform'),
    'regressor__subsample': Real(0.5, 1.0, prior='uniform')
}

bayes_search = BayesSearchCV(
    estimator=Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(random_state=42))
    ]),
    search_spaces=param_space,
    scoring='neg_mean_squared_error',
    n_iter=20,
    cv=5,
    random_state=42,
    verbose=2,
    n_jobs=-1
)

bayes_search.fit(X_train, y_train)

print("\nBest hyperparameters found by Bayesian Optimization:")
print(bayes_search.best_params_)

best_cv_neg_mse = bayes_search.best_score_
best_cv_rmse = np.sqrt(-best_cv_neg_mse)
print(f"Best CV RMSE after tuning: {best_cv_rmse:.4f}")

print("Hyperparameter Tuning and Optimization completed.")


best_tuned_model = bayes_search.best_estimator_

y_pred_tuned = best_tuned_model.predict(X_test)

mae_tuned = mean_absolute_error(y_test, y_pred_tuned)
mse_tuned = mean_squared_error(y_test, y_pred_tuned)
rmse_tuned = np.sqrt(mse_tuned)
r2_tuned = r2_score(y_test, y_pred_tuned)

print("\nTuned Model Evaluation on Test Set:")
print(f"MAE: {mae_tuned:.4f}")
print(f"MSE: {mse_tuned:.4f}")
print(f"RMSE: {rmse_tuned:.4f}")
print(f"R²: {r2_tuned:.4f}")


rmse_untuned = rmse
print(f"Improvement in RMSE: {rmse_untuned - rmse_tuned:.4f}")


plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred_tuned, color='blue', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Tuned Model: Predicted vs Actual Charges")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.grid(True)
plt.show()

residuals_tuned = y_test - y_pred_tuned
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_pred_tuned, y=residuals_tuned, color='green', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', lw=2)
plt.title("Tuned Model: Residuals vs Predicted")
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals")
plt.grid(True)
plt.show()




results_df = X_test.copy()
results_df['avg_actual'] = y_test
results_df['avg_predicted'] = y_pred_tuned


grouped = results_df.groupby(['age', 'smoker']).agg(avg_actual=('avg_actual', 'mean'),
                                                    avg_predicted=('avg_predicted', 'mean')).reset_index()


smoker_data = grouped[grouped['smoker'] == 'yes']
non_smoker_data = grouped[grouped['smoker'] == 'no']

plt.figure(figsize=(10,6))


sns.lineplot(x='age', y='avg_actual', data=smoker_data, label='Smoker - Actual', color='red', linestyle='--')
sns.lineplot(x='age', y='avg_predicted', data=smoker_data, label='Smoker - Predicted', color='red')


sns.lineplot(x='age', y='avg_actual', data=non_smoker_data, label='Non-Smoker - Actual', color='blue', linestyle='--')
sns.lineplot(x='age', y='avg_predicted', data=non_smoker_data, label='Non-Smoker - Predicted', color='blue')


avg_non_smoker_actual = non_smoker_data['avg_actual'].mean()
avg_smoker_actual = smoker_data['avg_actual'].mean()
avg_non_smoker_pred = non_smoker_data['avg_predicted'].mean()
avg_smoker_pred = smoker_data['avg_predicted'].mean()

avg_percent_increase_actual = ((avg_smoker_actual - avg_non_smoker_actual) / avg_non_smoker_actual) * 100
avg_percent_increase_pred = ((avg_smoker_pred - avg_non_smoker_pred) / avg_non_smoker_pred) * 100


plt.text(x=sorted(grouped['age'].unique())[-1]-5,
         y=max(smoker_data['avg_actual'].max(), smoker_data['avg_predicted'].max())*0.8,
         s=f"Avg % Increase (Actual): {avg_percent_increase_actual:.2f}%\nAvg % Increase (Predicted): {avg_percent_increase_pred:.2f}%",
         fontsize=12, 
         bbox=dict(facecolor='white', alpha=0.6, edgecolor='black'))

plt.title('Comparison of Actual vs Predicted Charges by Age and Smoking Status (Test Set)')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.grid(True)
plt.legend()
plt.show()

print("End-to-end Pipeline process completed.")


# In[ ]:




