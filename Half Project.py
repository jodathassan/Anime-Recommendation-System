# SYED JODAT HASSAN NAQVI (FA23-BSE-177)
# ANIME RECOMMENDATION SYSTEM

from scipy.stats import chi2_contingency
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncodera
from sklearn.decomposition import PCA

df = pd.read_csv("AnimeList.csv")

print("Preprocessing")

# ---------------------------------------------------------
# Scenario Heading No.: 1
# Scenario Description:
# To fill missing values with median in 'score' column
# Technique Name: Median
# Variable: score
# Logical Description:
# The 'score' column has numeric value. Median is used to fill the missing values because of outliers.
# ---------------------------------------------------------

print("----------------------------------")
print("Median")

print("Before Median")
print("Missing values:", df['score'].isnull().sum())

median_value = df['score'].median()
df['score'] = df['score'].fillna(median_value)

print("\nAfter Median")
print("Missing values:", df['score'].isnull().sum())
print("Median used for imputation:", median_value)

plt.boxplot(df['score'], vert=False)
plt.title('After Median Imputation (Score)')
plt.show()

# Reason: I used box plot as it is best for missing values

# ---------------------------------------------------------
# Scenario Heading No.: 2
# Scenario Description:
# It detects outlier and remove them
# Technique Name: Outlier Detection and Removal (IQR)
# Variable: score
# Logical Description:
# IQR gives us a range for outliers. If a number is not in it then it is an outlier, and we remove them
# ---------------------------------------------------------

print("----------------------------------")
print("Outlier Detection")

Q1 = df['score'].quantile(0.25)
Q3 = df['score'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df_clean = df[(df['score'] >= lower_limit) & (df['score'] <= upper_limit)]

print(f"Outliers removed!\nRows before: {len(df)}\nRows after: {len(df_clean)}\nOutliers found: {len(df) - len(df_clean)}")

plt.boxplot(df_clean['score'], vert=False)
plt.title('After Outlier Removal (Score)')
plt.show()

# Reason: I used box plot as it is best for spotting outliers

# ---------------------------------------------------------
# Scenario Heading No.: 3
# Scenario Description:
# It reduces the attributes
# Technique Name: Dimensionality Reduction (PCA)
# Variables: score, rank, popularity, members, favorites
# Logical Description:
# It looks for patterns and then combines them into 2 features
# ---------------------------------------------------------

print("----------------------------------")
print("Dimensionality Reduction")
cols = ['score','rank','popularity','members','favorites']
df[cols] = df[cols].fillna(df[cols].median())

x = StandardScaler().fit_transform(df[cols])

pca = PCA(2)
p = pca.fit_transform(x)

plt.scatter(p[:,0], p[:,1], color='teal')
plt.title('PCA - Dimensionality Reduction')
plt.show()

# Reason: I used scatter plot as it is best for 2D patterns

print("----------------------------------")
print("Exploratory Descriptive Analysis")

# ---------------------------------------------------------
# Scenario Heading No.: 4
# Scenario Description:
# It detects outlier and remove them
# Technique Name: Outlier Detection and Removal (IQR)
# Variable: members
# Logical Description:
# IQR gives us a range for outliers. If a number is not in it then it is an outlier and we remove it
# ---------------------------------------------------------

print("----------------------------------")
print("Outlier Detection")

Q1 = df['members'].quantile(0.25)
Q3 = df['members'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df_clean = df[(df['members'] >= lower_limit) & (df['members'] <= upper_limit)]

print(f"Outliers removed!\nRows before: {len(df)}\nRows after: {len(df_clean)}\nOutliers found: {len(df) - len(df_clean)}")

plt.boxplot(df_clean['members'], vert=False)
plt.title('After Outlier Removal (members)')
plt.show()

# Reason: I used box plot as it is best for spotting outliers

# ---------------------------------------------------------
# Scenario Heading No.: 5
# Scenario Description:
# It tells how favorites is divided in 4 parts
# Technique Name: Quartiles
# Variable: favorites
# Logical Description:
# It shows spread of values by dividing data into 4 equal parts
# ---------------------------------------------------------

print("----------------------------------")
print("Quartiles")

data = df_clean[['favorites']].dropna()

Q1 = data['favorites'].quantile(0.25)
Q2 = data['favorites'].quantile(0.50)
Q3 = data['favorites'].quantile(0.75)

print(f"Q1 (25%): {Q1}")
print(f"Q2 (Median/50%): {Q2}")
print(f"Q3 (75%): {Q3}")

plt.figure(figsize=(6,4))
plt.boxplot(data['favorites'], vert=False)
plt.title("Quartiles of Anime Favorites (Boxplot)")
plt.ylabel("Favorites")
plt.show()

# Reason: I used box plot as it is best for showing quartiles

# ---------------------------------------------------------
# Scenario Heading No.: 6
# Scenario Description:
# It tells which side the popularity is leaning
# Technique Name: Skewness
# Variable: popularity
# Logical Description:
# Skewness tells if popularity is symmetric or not
# ---------------------------------------------------------

print("----------------------------------")
print("Skewness")

skew_value = df_clean['popularity'].skew()
print(f"Skewness for 'popularity': {skew_value:.4f}")

plt.figure(figsize=(8,5))
plt.hist(df_clean['popularity'], bins=30, color='orange', edgecolor='black', alpha=0.7)
plt.axvline(df_clean['popularity'].median(), color='green', linestyle='--', linewidth=2, label='Median')
plt.title(f'Popularity Distribution (Skewness)')
plt.xlabel('Popularity')
plt.ylabel('Density')
plt.legend()
plt.show()

# Reason: I used histogram as it is best for showing direction of skew

# ---------------------------------------------------------
# Scenario Heading No.: 7
# Scenario Description:
# Tells the relation between 'members' and 'favorites'
# Technique Name: Correlation
# Variables: members, favorites
# Logical Description:
# Tells if more members of anime have more favorites or not
# ---------------------------------------------------------

print("----------------------------------")
print("Correlation")

data2 = df_clean[['members', 'favorites']].dropna()
corr_value = data2['members'].corr(data2['favorites'])
print(f"Correlation between 'members' and 'favorites': {corr_value:.4f}")

plt.scatter(data2['members'], data2['favorites'], color='teal', alpha=0.5)
plt.title(f'Correlation between Members and Favorites (r={corr_value:.3f})')
plt.xlabel('Members')
plt.ylabel('Favorites')
plt.grid(True, alpha=0.3)
plt.show()

# Reason: I used scatter plot as it is best for showing relations between 2 features

print("----------------------------------")
print("Statistical Inference")

# ---------------------------------------------------------
# Scenario Heading No.: 8
# Scenario Description:
# Takes sample from each genre and checks its popularity
# Technique Name: Stratified Sampling
# Variable: genre and popularity
# Logical Description:
# It makes sure each genre gets equal representation
# ---------------------------------------------------------

print("----------------------------------")
print("Stratified Sampling")

samples = []
for genre in df_clean['genre'].unique():
    group = df_clean[df_clean['genre'] == genre]
    samples.append(group.sample(min(len(group), 5), random_state=42))

strat_sample = pd.concat(samples)
print(f"Stratified sample size: {len(strat_sample)}")
print(strat_sample[['genre', 'popularity']].head(15))

strat_sample.groupby('genre')['popularity'].mean().head(10).plot(kind='bar',
                                                        color='lightgreen',
                                                        edgecolor='black',
                                                        figsize=(10,5))
plt.title("Average Popularity by Genre (Stratified Sample)")
plt.ylabel("Average Popularity")
plt.xlabel("Genre")
plt.show()

# Reason: I used bar chart as it i best for showing comparisons

# ---------------------------------------------------------
# Scenario Heading No.: 9
# Scenario Description:
# Checks if the episodes are spread evenly or not
# Technique Name: Normal Distribution
# Variable: episodes
# Logical Description:
# It shows if the episodes makes a bell shape of not
# ---------------------------------------------------------

print("----------------------------------")
print("Normal Distribution")

episodes_clean = df_clean['episodes'].dropna()
mean_ep = episodes_clean.mean()
std_ep = episodes_clean.std()

plt.hist(episodes_clean, bins=30, color='skyblue', edgecolor='black', alpha=0.7, label='Actual Data', density=True)

x = np.linspace(episodes_clean.min(), episodes_clean.max(), 100)
dist = stats.norm.pdf(x,mean_ep,std_ep)
plt.plot(x, dist, 'r-', linewidth=2, label='Normal Distribution Fit')

plt.title("Episodes Distribution vs Normal Distribution")
plt.xlabel("Episodes")
plt.ylabel("Density")
plt.legend()
plt.show()

# Reason: I used histogram because it is best for showing if the popularity is normal

# ---------------------------------------------------------
# Scenario Heading No.: 10
# Scenario Description:
# It gives a range where members values lie
# Technique Name: Interval Estimation
# Variable: members
# Logical Description:
# I used it to get a range where members is found
# ---------------------------------------------------------

print("----------------------------------")
print("Interval Estimation")

n = len(df['members'])
mean = df['members'].mean()
std = df['members'].std()
conf_interval = stats.t.interval(0.95, df=n-1, loc=mean, scale=std/np.sqrt(n))
print("95% Confidence Interval for Members Mean:", conf_interval)

plt.errorbar(x=['Members Mean'],
             y=[mean],
             yerr=[(conf_interval[1] - conf_interval[0]) / 2],
             fmt='o',
             capsize=8,
             color='teal')

plt.title("95% Confidence Interval for Members Mean")
plt.ylabel("Members")
plt.grid(True, alpha=0.5)
plt.show()

# Reason: I used error bar as it is best for showing range

# ---------------------------------------------------------
# Scenario Heading No.: 11
# Scenario Description:
# Checks relationship between genre and popularity
# Technique Name: Chi-Square Test
# Variables: genre, popularity
# Logical Description:
# I used it to see the connection between genre and popularity
# ---------------------------------------------------------

print("----------------------------------")
print("Chi-Square Test")

df['pop_group'] = np.where(df['popularity'] > df['popularity'].median(), 'High', 'Low')

df = df.dropna(subset=['genre', 'popularity'])
contingency = pd.crosstab(df['genre'], df['pop_group'])

chi2, p, dof, expected = chi2_contingency(contingency)

print(f"Chi2: {chi2:.2f}")
print(f"p-value: {p:.4f}")

contingency.head(10).plot(kind='bar', color=['skyblue', 'orange'], edgecolor='black')
plt.title("Genre vs Popularity Group (Chi-Square Test)")
plt.ylabel("Anime Count")
plt.xlabel("Genre")
plt.show()

# Reason: I used stacked bar chart as it is best for showing link

print("----------------------------------")
print("Feature Engineering")

# ---------------------------------------------------------
# Scenario Heading No.: 12
# Scenario Description:
# Brings score in 0 to 1 scale
# Technique Name: Min-Max Scaling
# Variables: score
# Logical Description:
# I used it to bring score between 0 and 1
# ---------------------------------------------------------

print("----------------------------------")
print("Min-Max Scaling")

scaler = MinMaxScaler()
df['score_scaled'] = scaler.fit_transform(df[['score']])

plt.hist(df['score'], bins=20, alpha=0.6, label='Before', color='orange')
plt.hist(df['score_scaled'], bins=20, alpha=0.6, label='After', color='teal')
plt.title("Before vs After Min-Max Normalization (Score)")
plt.xlabel("Score Value")
plt.ylabel("Frequency")
plt.legend()
plt.show()

# Reason: I used histogram because it is best for showing before and after

# ---------------------------------------------------------
# Scenario Heading No.: 13
# Scenario Description:
# Converts the text to numbers
# Technique Name: One-Hot Encoding
# Variables: genre
# Logical Description:
# I used it to turn genre names into 0 and 1
# ---------------------------------------------------------

print("----------------------------------")
print("One-Hot Encoding")

encoder = OneHotEncoder(sparse_output=False)
genre_encoded = encoder.fit_transform(df[['genre']])
genre_df = pd.DataFrame(genre_encoded, columns=encoder.get_feature_names_out(['genre']))
df = pd.concat([df, genre_df], axis=1)

df['genre'].value_counts().head(10).plot(kind='bar', color='skyblue')
plt.title("Genre Frequency (Before Encoding)")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.show()

# Reason: I used bar plot because it is best to show how many anime belong to each genre

# ---------------------------------------------------------
# Scenario Heading No.: 14
# Scenario Description:
# Makes rank numbers smaller so big ranks don't look that big
# Technique Name: Log Transform
# Variables: rank
# Logical Description:
# I used it to make rank smaller
# ---------------------------------------------------------

print("----------------------------------")
print("Log Transform")

df['rank_log'] = np.log1p(df['rank'])

fig, ax = plt.subplots(1, 2)

ax[0].hist(df['rank'], bins=20, color='orange')
ax[0].set_title("Before Log Transform")
ax[0].set_xlabel("Rank")
ax[0].set_ylabel("Frequency")

ax[1].hist(df['rank_log'], bins=20, color='teal')
ax[1].set_title("After Log Transform")
ax[1].set_xlabel("Rank (Log Scale)")
ax[1].set_ylabel("Frequency")

plt.show()

# Reason: I used histogram because it is best to see how rank reduce

# ---------------------------------------------------------
# Scenario Heading No.: 15
# Scenario Description:
# Reduces the attributes
# Technique Name: PCA
# Variables: episodes, rank, duration_num, scored_by
# Logical Description:
# I used it to reduce the number of attributes
# ---------------------------------------------------------

print("----------------------------------")
print("PCA")

df['duration_num'] = df['duration'].fillna('0').str.extract(r'(\d+)')[0].astype(float)

numeric_cols = ['episodes', 'rank', 'duration_num', 'scored_by']
df_numeric = df[numeric_cols].fillna(df[numeric_cols].median())

scaler = StandardScaler()
x = scaler.fit_transform(df_numeric)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(x)

df['pca_1'] = pca_result[:, 0]
df['pca_2'] = pca_result[:, 1]

plt.scatter(df['pca_1'], df['pca_2'], alpha=0.5)
plt.title("Anime PCA Projection (Numeric Features) - Scaled")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

# Reason: I used scatter plot as it is best for 2D patterns

# ---------------------------------------------------------
# Scenario Heading No.: 16
# Scenario Description:
# Checks how score, popularity and members are connected
# Technique Name: Filter Method (Correlation)
# Variables: score, popularity, members
# Logical Description:
# I used it to see which numeric features are related
# ---------------------------------------------------------

print("----------------------------------")
print("Filter Method")

corr = df[['score', 'popularity', 'members']].corr()
print(corr)

target = 'popularity'
selected_features = corr[target].drop(target)
selected_features = selected_features[abs(selected_features) > 0.5].index.tolist()

sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (Feature Selection)")
plt.show()

# Reason: I used heatmap because it is best to see how features are related