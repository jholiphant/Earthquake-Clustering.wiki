# Introduction and Problem Statement

Seismology is a fascinating scientific field that is quite worthy of study due to earthquakes' danger to society. If we can understand more about them, we can hopefully take measures to protect infrastructure and human lives from them. Our objective is to classify earthquake data into clusters and perform exploratory analysis on each cluster with the goal of finding certain characteristics that define each cluster.

There are two different factors that we will use to assess earthquake impact:

* **Depth:** shallower earthquakes tend to cause more damage than ones that occur further from the earth's surface, due to the fact that there is more energy loss when earthquakes have to travel further through the earth's crust.
* **Magnitude:** measured the Moment Magnitude Scale, this metric is formed by finding the distance by which a fault moved and the force required to move it. Higher measures of this denote more intense earthquakes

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

The second key step when peforming clustering is to normalize our data.



