# Introduction and Problem Statement

Seismology is a fascinating scientific field that is quite worthy of study due to earthquakes' danger to society. If we can understand more about them, we can hopefully take measures to protect infrastructure and human lives from them. Our objective is to classify earthquake data into clusters and perform exploratory analysis on each cluster with the goal of finding certain characteristics that define each cluster.

There are two different factors that we will use to assess earthquake impact:

* **Depth:** shallower earthquakes tend to cause more damage than ones that occur further from the earth's surface, due to the fact that there is more energy loss when earthquakes have to travel further through the earth's crust.
* **Magnitude:** measured the Moment Magnitude Scale, this metric is formed by finding the distance by which a fault moved and the force required to move it. Higher measures of this denote more intense earthquakes.

# K-Means Clustering

K-Means is an unsupervised machine learning algorithm that seeks to classify unlabeled data based on shared characteristics. Once the user stipulates the number of desired clusters (k=2, 3, etc.) the model assigns data points to one of the K clusters depending on their distance from the center of the clusters. It starts by randomly assigning the clusters centroid in the space, then each data point assign to one of the cluster based on its distance from centroid of the cluster. After assigning each point to one of the cluster, new cluster centroids are assigned. This process runs iteratively until it finds good cluster.  

# Data Utilized

We are using a public dataset that logs the following characteristics for over 1,100 earthquakes from around the world:

* id: Unique identifier for each earthquake event.
* magnitude: The strength of the earthquake on the Richter scale.
* type: Type of seismic event (earthquake, explosion, etc.).
* title: Title of the earthquake event (place and magnitude).
* date: Date when the earthquake occurred.
* time: Time when the earthquake occurred.
* updated: Last updated timestamp for the event.
* url: Link to the earthquake event's details.
* detailUrl: Additional details URL.
* felt: Number of people who reported feeling the earthquake.
* cdi: Community Determined Intensity, how strongly the event was felt.
* mmi: Modified Mercalli Intensity, scale used to measure earthquake intensity.
* alert: Alert level (green, yellow, orange, red).
* status: Status of the event (reviewed, automatic).
* tsunami: Tsunami risk flag (0 = no risk, 1 = risk).
* sig: Significance of the earthquake, based on magnitude and impact.
* net: Network that detected the earthquake.
* code: Code assigned by the network.
* ids: IDs of other events related to the same earthquake.
* sources: Data sources for the event.
* types: Event types associated with the earthquake.
* nst: Number of seismic stations that recorded the event.
* dmin: Minimum distance to the earthquake event.
* rms: Root mean square of signal, used to measure earthquake intensity.
* gap: Data gap between stations detecting the earthquake.
* magType: Type of magnitude (e.g., mb, Ms).
* geometryType: Type of geometry for the location (usually "Point").
* depth: Depth of the earthquake in kilometers.
* latitude: Latitude of the earthquake's epicenter.
* longitude: Longitude of the earthquake's epicenter.
* place: General location description of the earthquake.
* distanceKM: Distance from the nearest populated place in kilometers.
* placeOnly: Flag indicating if only place information is available.
* location: Full address or description of the earthquake's location.
* continent: Continent where the earthquake occurred.
* country: Country where the earthquake occurred.
* subnational: Subnational region where the earthquake occurred.
* city: City closest to the earthquake.
* locality: Locality or neighborhood name.
* postcode: Postal code of the affected area.
* what3words: Unique 3-word code representing the location.
* timezone: Timezone of the earthquake.
* locationDetails: Additional details about the earthquake’s location

# Data Preparation

Before we begin modeling, we need to prepare our data. Here, we read in our dataset and clean up any null values in significant columns:

`df = pd.read_csv('../EarthquakeClassificationClustering/earthquakes.csv')`

`df.dropna(subset=['felt', 'cdi', 'mmi', 'sig', 'nst', 'dmin', 'depth', 'distanceKM', 'magnitude'], inplace=True)`

# Data Normalization

The second key step when peforming clustering is to normalize our data. Normalization is a very important part of using clustering algorithms because it ensures that all data is within a certain range and creates cleaner clusters to analyze from without ruining the integrity of feature relationships. There are a lot of different ways to normalize data, but we chose to use the MinMaxScaler to normalize for this project due to its simplicity. To normalize our numerical columns, we use the following code:

`scaler = MinMaxScaler()'
'df[columns] = scaler.fit_transform(df[columns])`

From here, we now have numerical features with bounded ranges and can run our model.

# Finding the Ideal K Value

Now that we have normalized data, we are almost ready to start modeling, but we need to assess how many clusters is most suitable for our features of depth and magnitude. We do this through the creation of a chart called the Elbow Method, which charts the marginal return on variation explanation one gets from separating data into more and more separate clusters. Such a series obviously has diminishing marginal returns, so the optimal value of K occurs when the marginal return of variance explanation flattens out, or the "elbow" of the chart. We create our elbow chart with the following code:

`inertias = []`

`for i in range(1,11):`
    `kmeans = KMeans(n_clusters=i)`
    `kmeans.fit(df[columns])`
    `inertias.append(kmeans.inertia_)`

`plt.plot(range(1,11), inertias, marker='o')`
`plt.title('Elbow method')`
`plt.xlabel('Number of clusters')`
`plt.ylabel('Inertia')`
`plt.show()`

Which gives us the following output:

<img width="468" alt="image" src="https://github.com/user-attachments/assets/67020784-a327-465e-967b-9d9af6d9194f">

Here we can see that the marginal return of variance explanation flattens out around K=3/K=4, so K=3 is our best bet for the optimal K value.

# Model Creation

Now that we know our K-value, we build our K-Means Clustering model to our features and build a plot to display them:

`fit1 = ['depth', 'magnitude']`
`kmeans = KMeans(n_clusters=3)`
`kmeans.fit(df[fit1])`

`plt.scatter(df['depth'], df['magnitude'], c=kmeans.labels_)`
`plt.show()`

Which gives us the following output:

<img width="428" alt="image" src="https://github.com/user-attachments/assets/cd88bd4b-fb74-4841-b8dc-49ba9f5a435a">

Here we see that there are 3 distinct clusters, so now it's time to separate our data based on how our model has clustered it to perform demographic analysis. We do this by partitioning our original data into 3 datasets based on what cluster it has been assigned to:

'cluster_centers = kmeans.cluster_centers_'
'print(cluster_centers)'

`df['cluster'] = kmeans.labels_`
`cluster_stats = df.groupby('cluster').describe()`
`print(cluster_stats)`

`clusters = df.groupby('cluster')`
`cluster1 = clusters.get_group(0)`
`cluster2 = clusters.get_group(1)`
`cluster3 = clusters.get_group(2)`

From this, we now have 3 groups:

1) Low-Depth, High-Magnitude Earthquakes: the most dangerous group due to shallow and strong earthquakes being more damaging
2) Low-Depth, Low-Magnitude Earthquakes: weaker events made a bit stronger by their proximity to the earth's crust
3) High-Depth, High -Magnitude Earthquakes: strong events that are not quite as dangerous due to their depth below the earth's crust

# Demographic Analysis

It's finally time to investigate how our clusters differ based on certain characteristics.

## Geographic Distributions

Examining what areas of the world each cluster of earthquakes occurred in can tell us a lot about the susceptibility of each area to disruption. The following code gives us our bar plots:

`continents1 = cluster1['continent'].value_counts()`
`continents1.plot(kind='bar')`
`plt.xlabel('Continent')`
`plt.ylabel('Frequency')`
`plt.title('First Cluster (Low Depth, High Magnitude) Continent Frequencies')`
`plt.show()`

`continents2 = cluster2['continent'].value_counts()`
`continents2.plot(kind='bar')`
`plt.xlabel('Continent')`
`plt.ylabel('Frequency')`
`plt.title('Second Cluster (Low Depth, Low Magnitude) Continent Frequencies')`
`plt.show()`

`continents3 = cluster3['continent'].value_counts()`
`continents3.plot(kind='bar')`
`plt.xlabel('Continent')`
`plt.ylabel('Frequency')`
`plt.title('First Cluster (High Depth, High Magnitude) Continent Frequencies')`
`plt.show()`

<img width="467" alt="image" src="https://github.com/user-attachments/assets/36d5054e-498c-48ac-a034-17d4d2661ac8">

Our first cluster of Earthquakes originate mostly from Asia, with some South and North America sprinkled in.

<img width="491" alt="image" src="https://github.com/user-attachments/assets/086ed3cd-bf01-4326-8200-0e2a2b9fd6b3">

Second cluster has only North American events.

<img width="487" alt="image" src="https://github.com/user-attachments/assets/862f2587-e5aa-4c6b-961d-3f9543417b17">

Third cluster as almost all South American events.



**Overall takeaways:** the majority of earthquakes in our most dangerous cluster come from Asia, which is consistent with conventional knowledge of Asian tectonics being complex when compared with the rest of the world. Generally, Asian events happen closer to the earth's surface and are stronger, making them dangerous to people and infrastructure alike. Additionally, North America is home to mostly low-magnitude events. This regional difference in earthquake severity could be explained by several factors, like urbanization or population density, but that could be explored in another study.

##













