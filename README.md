**Note:** This ReadMe represents early results in an ongoing project. As the project continues, I will update both the ReadMe and associated code in this repository.

# AlphaEarth Embeddings

<img src="images/AlphaEarth_Embeddings_Demo.gif"></img>

**Figure 1: Conceptual visualization of AlphaEarth embeddings**

In July of 2025, Google introduced the AlphaEarth Foundations model, an AI model trained on satellite data to "summarize" earth information across multiple satellites and make it more amenable to computer processing and machine learning.  AlphaEarth Foundations can take any 10 x 10 meter plot of terrestrial land and produce a numerical representation, or "embedding", of that plot; these embeddings can then be fed into other machine learning algorithms to make predictions about deforestation, urban expansion, water resources, etc. You can read more about the AlphaEarth Foundations model on Google Deepmind's [blog](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/) [1](#references) or [preprint paper](https://arxiv.org/abs/2507.22291) [2](#references).

At the same time they introduced the AlphaEarth model, Google also released the [Satellite Embedding V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) dataset [3](#references), which consists of embeddings for *every* 10 x 10 meter plot of land or coastal water from the year 2017 to 2025, with one embedding per plot per year. These embeddings are vectors in 64 dimensions, normalized so that they have a vector length of 1. As such, they can be thought of as points on a 64-dimensional sphere. (More accurately, this would be a 63D sphere in 64D space; similarly, what we think of as a 3D sphere, i.e. the surface of a ball, is actually a 2D sphere in 3D space. For ease of communication, I will be referring to the 63D sphere in 64D space as a 64-dimensional sphere, and the 2D sphere in 3D space as a 3D sphere.)

An issue with the AlphaEarth embeddings is that, while they are intended to be more machine interpretable than raw satellite data [2](#references), they are not more human interpretable. The 64 numbers that make up an embedding don't represent individual measurements or properties, such as spectral bands or vegetation indices, but are "coordinates" in this 64-dimensional space that represent some combination of all the features the model has trained on, including spectral indices, thermal observations, precipitation levels, canopy heights, and even text descriptions. A good description of these embeddings can be found in this [Medium article](https://medium.com/google-earth/ai-powered-pixels-introducing-googles-satellite-embedding-dataset-31744c1f4650) [4](#references).

One avenue for getting a better understanding of what these embeddings "mean" and how they organize earth data is through geometry. As noted above, all of these embeddings sit on a 64-dimensional sphere. And while we can't directly visualize this high-dimensional shape, we can ask certain intuitive questions about it, such as: 

1) How are the embeddings distributed over this sphere? Are they spread out uniformly, or do they form some other type of structure, e.g. clusters, lower-dimensional manifolds, etc?

2) As you travel along the shortest path (the geodesic) between any two points on the sphere, do the embeddings between them represent a gradual transition from one landscape to the other? Are there other types of "paths" connecting certain embeddings?

3) Are there interpretable "directions" on the sphere, i.e. predictable changes as we move in one of the 63 available dimensions (63 rather than 64, since we cannot leap off the sphere's surface or tunnel through its core)?

These are the types of questions this project seeks to answer, with the goal of gaining more insight into these high-dimensional embeddings and how they represent earth data.

# Visual Intuition

![AlphaEarth Embeddings Demo](images/AlphaEarth_Embeddings_Demo.png)

**Figure 2: Conceptual visualization of AlphaEarth embeddings (Sahara Desert)**

Figure 1 at the top of this page (screenshot in Figure 2) provides a conceptual visualization of AlphaEarth embeddings in 3 dimensions. The left hand side shows an arrow moving over different "embeddings" on a 3D sphere, where each embedding is a point on the sphere's surface; the right hand side shows the locations of actual embeddings on the map, visible as small black dots, along with all locations that have *similar* embeddings brightly lit up. So, for example, when the arrow is pointing to the left (as in Figure 2), the selected embedding is of a 10 x 10 meter plot near the western coast of the Sahara desert. This embedding turns out to be similar to embeddings for plots throughout the Sahara desert as well as the Arabian peninsula (both brightly lit), and to a lesser degree plots in central and east Asia as well as the western coasts of north and south America. Similarly, the embedding when the arrow is to the right is in the Amazon rainforest, and similar embeddings are lit up in parts of central Africa and Oceania, mostly at a similar latitude. The embedding when the arrow is pointing straight up is in the Himalayas, and similar to other mountains and plateaus near that range as well as in Greenland and south America.

Of course, the real AlphaEarth embeddings sit on the surface of a 64-dimensional sphere, and spheres in 64 dimensions can behave very differently from our familiar 3-dimensional space. Still, the visual intuition of embeddings as points on a sphere (even in 3D) is useful, as it helps motivate many of our questions about these embeddings.

# 1. Distribution of Embeddings

How are embeddings distributed over the 64-dimensional sphere? Figure 3 shows three possible structures on a 3-dimensional sphere: 1) the embeddings are uniformly spread over the entire sphere; 2) the embeddings form clusters on the sphere; or 3) the embeddings are constrained to a lower-dimensional manifold, in this case a circle. 

![Embedding Structures](images/Embedding_Structures.png)

**Figure 3: Different embedding structures on a 3-dimensional sphere** [Click here for interactive figure](https://williamlockeiv.github.io/AlphaEarth-Embeddings/images/Embedding_Structures.html)

In fact, the maps in Figs 1 and 2 give our first piece of evidence that the AlphaEarth embeddings are not uniformly distributed. The fact that multiple plots light up as having similar embeddings to the selected plot means that those embeddings are all close to each other (we will expand on what makes embeddings "similar" or "close" below). This makes sense from an earth data perspective -- for embeddings to be useful, you would expect similar plots to have similar embeddings, and dissimilar plots to have dissimilar embeddings (e.g. embeddings in the Sahara desert are similar to embeddings in the Arabian desert, and both are different from embeddings in the Amazon rainforest). By contrast, if embeddings were spread uniformly over a 64-dimensional sphere, then each embedding would have very little similarity to most other embeddings, regardless of how similar or different their corresponding plots were.

## Cosine Similarity

To measure this, we can look at the cosine similarities between embeddings. Cosine similarity generalizes the concept of an angle, so that embeddings that point in the same direction (i.e. to the same location on the sphere) have a cosine similarity of 1, while embeddings that point in opposite directions have a cosine similarity of -1, and embeddings that are perpendicular to each other (at a 90° angle) have a cosine similarity of 0. To get information on the distribution of embeddings, we can look at the distribution of cosines between them. 

![Cosines AlphaEarth Embeddings](images/Cosines_AlphaEarth_Embeddings.jpg)

**Figure 4: Cosine similarities of AlphaEarth embeddings**

Figure 4 shows the distribution of cosine similarities between AlphaEarth embeddings, and what this distribution would look like if the embeddings were spread uniformly over the 64-dimensional sphere. In the uniform case, the cosine similarities approximate a Gaussian (shown in red), with a mean of 0 and variance of 1/64 (the number of dimensions). By contrast, the AlphaEarth embeddings are positively skewed and have higher kurtosis, with a sharper peak near zero and a fatter tail to the right. Two possible, complementary explanations for this are clustering and low-dimensional manifolds. With clustering, the long tail of positive cosine similarities would represent within-cluster embeddings, while the peak of near-zero cosines represents between-cluster embeddings. If the clusters each sit on their own lower-dimensional manifolds, it also allows clusters to be more orthogonal to each other, emphasizing the higher, sharper peak of near-zero cosines between clusters. We explore these possibilities and the evidence for them below.

## Clusters

To identify possible clusters of embeddings, I used a Mean Shift algorithm, which iteratively moves points towards the mean of their local neighborhoods. These points should converge on a set of high-density clusters separated by low-density gaps, i.e. regions of the sphere with high and low concentrations of embeddings respectively. Initially I tried finding clusters with Kmeans, but found the clusters identified by this algorithm changed with different random initializations. Using Mean Shift, a stable set of six clusters can be found, shown in Figures 5 and 6 below. Different parameters for the Mean Shift algorithm will also find different numbers of clusters, however the six identified here are consistent across different random initializations and represent the smallest set of such stable clusters. See the [Mean Shift](notebooks/Mean_Shift.ipynb) notebook for additional parameter settings and clusters.

![All Mean Shift Clusters](images/MeanShift_AllClusters.png)

**Figure 5: Clusters identified by Mean Shift** [Click here for interactive figure](https://williamlockeiv.github.io/AlphaEarth-Embeddings/images/MeanShift_AllClusters.html)

Looking at Figure 5, we can immediately see a strong geographical clustering of embeddings; five of the six clusters roughly correlate to lines of latitude across the globe. The sixth cluster mostly identifies coastlines and other bodies of water. Figure 6 gives a more detailed look at individual clusters, including the cosine similarity between a cluster centroid and all other embeddings on the map. From this we can see that each cluster has a region of highest activation, which then tapers off as it goes into more dissimilar parts of the globe. We can also see that the regions of highest activation are mostly distinct, while there may be some overlap between lower-activated regions of each cluster. We'll consider these core and crossover regions further below.

![Individual Mean Shift Clusters](images/MeanShift_IndividualClusters.png)

**Figure 6: Individual Clusters with cosine similarity** [Click here for interactive figure](https://williamlockeiv.github.io/AlphaEarth-Embeddings/images/MeanShift_IndividualClusters.html)

## Low-Dimensional Manifolds

In addition to clustering, it's also possible that embeddings sit on a lower-dimensional manifold or manifolds, not utilizing the full 64-dimensional space. We already know the data sits on one manifold, i.e. a 63-dimensional sphere in 64D space, but it's also possible that some or all embeddings sit on lower-dimensional manifolds on this 63-dimensional sphere, like the 2D circle sitting on the 3D sphere in Figure 3 (technically a 1D sphere sitting on a 2D sphere).

To explore this, I used two intrinsic dimension estimators, Local PCA [5](#references) and Two Nearest Neighbors (Two-NN) [6](#references). Both algorithms estimate how many dimensions data actually occupies in higher-dimensional space. Local PCA does this by taking small neighborhoods of data and carrying out Principal Component Analysis; the idea is that, within a small enough neighborhood, the data is nearly linear (even if the larger manifold curves), and so PCA can give you the number of dimensions along which the data varies within that neighborhood. Two-NN takes the small neighborhood principle to its limit, looking at only the two nearest neighbors of a given data point and measuring the distances to each. The ratio of these distances varies as a function of the data's dimensionality, so by plotting them across multiple data points you can recover the likely dimension of the data.

Applying these techniques to the six clusters identified in the previous section, we get the following intrinsic dimension estimates:

| Cluster | PCA | Two-NN |
|    --   | --  |   --   |
|    0    | 14  |   11   |
|    1    | 20  |   12   |
|    2    | 12  |    7   |
|    3    | 13  |   10   |
|    4    | 21  |   13   |
|    5    | 15  |   12   |

**Table 1: Cluster intrinsic dimension**

You'll notice that PCA consistently predicts more dimensions than Two-NN. A recent survey [7](#references) identified that Two-NN tends to underestimate when the intrinsic dimension is high, while PCA may overestimate when the ambient dimension (the dimension of the surrounding space) is high and the manifold is nonlinear. Part of the reason I chose these two algorithms is that, while both are considered good estimators by themselves, the biases they each exhibit could give us feasible lower and upper bounds on the actual number of dimensions in our data. 

Notably, even the upper bounds provided by Local PCA are significantly smaller than the ambient dimension of 64, suggesting that these clusters do in fact sit on lower-dimensional manifolds. More surprisingly, when we apply PCA to the entire AlphaEarth dataset, not just those six clusters, we only get an estimate of 34 dimensions, suggesting the entire dataset uses just a little over half of its available dimensions! We discuss some possible reasons to be skeptical of these dimension estimates in the "Limitations" section below, but also their feasibility and implications in [Interpretability](#interpretability). 

## Limitations of this analysis
 

# Interpolation between Embeddings

# Interpretability

# References

[1] The AlphaEarth Foundations Team. AlphaEarth Foundations helps map our planet in unprecedented detail. Google Deepmind Blog, 2025. [Link](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)

[2] Brown, C.F., Kazmierski, M.R., Pasquarella, V.J., Rucklidge, W.J., Samsikova, M. Zhang, C., Shelhamer, E., Lahera, E., Wiles, O., Ilyushchenko, S., Gorelick, N., Zhang, L.L., Alj, S., Schechter, E., Askay, S., Guinan, O., Moore, R., Boukouvalas, A., and Kohli, P. AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data. arXiv preprint, arXiv:2507.22291v2, 2025. [Link](https://doi.org/10.48550/arXiv.2507.22291)

[3] Google Earth Engine and Google Deepmind. Satellite Embedding V1. Earth Engine Data Catalog, 2025. [Link](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.

[4] Pasquarella, V. and Schechter, E. AI-powered pixels: Introducing Google’s Satellite Embedding dataset. Medium, 2025. [Link](https://medium.com/google-earth/ai-powered-pixels-introducing-googles-satellite-embedding-dataset-31744c1f4650)

[5] Fukunaga, K. and Olsen, D.R. An Algorithm for Finding Intrinsic Dimensionality of Data. IEEE Transactions on Computers, 1971. [Link](https://ieeexplore.ieee.org/document/1671801)

[6] Facco, E., d'Errico, M., Rodriguez, A., and Laio, A. Estimating the intrinsic dimension of datasets by a minimal neighborhood information. Scientific Reports, 2017. [Link](https://www.nature.com/articles/s41598-017-11873-y)

[7] Bi, Z. and Lafaye de Micheaux, P. A Survey and Comparative Evaluation of Intrinsic Dimension Estimators under the Manifold Hypothesis. arXiv preprint, arXiv:2509.15517v2, 2026. [Link](https://arxiv.org/abs/2509.15517v2)