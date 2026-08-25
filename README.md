# AlphaEarth Embeddings

<video src="https://github.com/user-attachments/assets/4f0bec41-e3db-4023-8c59-23b746002eb6" autoplay loop muted width="75%" controls></video>

**Figure 1: Conceptual visualization of embeddings and earth data**

In July of 2025, Google introduced the AlphaEarth Foundations model, an AI model trained on satellite data to "summarize" earth information across multiple satellites and make it more amenable to computer processing and machine learning, useful for tasks such as monitoring "food security, deforestation, urban expansion, and water resources" [[1]](#references).  AlphaEarth Foundations takes any 10 x 10 meter plot of terrestrial land or coastal waters and produces a numerical representation, or "embedding", of that area. It also incorporates a time component, tailoring that representation to a specific year, season, month... down to the millisecond [[2]](#references). You can read more about the AlphaEarth Foundations model on Google Deepmind's [blog](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/) [[1]](#references) or [preprint paper](https://arxiv.org/abs/2507.22291) [[2]](#references).

At the same time, Google released the [Satellite Embedding V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) dataset [[3]](#references), which consists of embeddings for *every* 10 x 10 meter plot of land or coastal water from the year 2017 to 2025, with one embedding per plot per year. These embeddings are vectors in 64 dimensions, normalized so that they have a vector length of 1. As such, they can be thought of as points on a 64-dimensional sphere. (More accurately, this would be a 63D sphere in 64D space; similarly, what we think of as a 3D sphere, i.e. the surface of a ball, is actually a 2D sphere in 3D space. For ease of communication, I will be referring to the 63D sphere in 64D space as a 64-dimensional sphere, and the 2D sphere in 3D space as a 3D sphere.)

An issue with the AlphaEarth embeddings is that, while they are proven to be more machine interpretable than raw satellite data [[2]](#references), they are not more human interpretable. The 64 numbers that make up an embedding don't represent individual measurements or properties, such as spectral bands or vegetation indices, but are "coordinates" in this 64-dimensional space that represent some combination of all the features the model has trained on, including spectral indices, thermal observations, precipitation levels, canopy heights, and even text descriptions. A good description of these embeddings can be found in this [Medium article](https://medium.com/google-earth/ai-powered-pixels-introducing-googles-satellite-embedding-dataset-31744c1f4650) [[4]](#references).

One avenue for getting a better understanding of what these embeddings "mean" and how they organize earth data is through geometry. As noted above, all of these embeddings sit on a 64-dimensional sphere. And while we can't directly visualize this high-dimensional shape, we can ask (and answer) certain intuitive questions about it: 

1) How are the embeddings distributed over this sphere? Are they spread out uniformly, or do they form clusters of similar and different embeddings? 

2) How much of the sphere do they cover? For every point on the sphere is there a corresponding embedding (or at least one nearby), or are there "blank spots" where a point on the sphere doesn't resemble any embedding on Earth? 

3) If you travel in a "straight line" on the sphere (a geodesic) between any two points, do the embeddings between them represent a gradual transition from one landscape to another? Are there other types of "paths" connecting certain embeddings?

4) Are there interpretable "directions" on the sphere?

5) Do all embedding necessarily make use of all 64 dimensions, or do some sit in lower-dimensional subspaces of the sphere?

These are the types of questions this project seeks to answer, with the goal of gaining more insight into these high-dimensional embeddings and how they represent earth data.

# Visual Intuitions

Though we can't visualize the 64-dimensional space in which the AlphaEarth embeddings lie, we can use 3-dimensional visualizations to get *some* intuitions (though, as we will find, some of these intuitions will be false). For example, the left hand side of Figure 1 shows an arrow moving over different "embeddings" on a 3-dimensional sphere, where each embedding is just a point on the sphere's surface. The right hand side shows the concept of embedding similarity -- for each image, we've selected an *actual* embedding from the AlphaEarth dataset, and the areas of the map that are lit up have the same or similar embeddings to the selected one. So when the arrow is pointing to the left, the selected embedding is of a 10 x 10 meter plot near the western coast of the Sahara desert (visible as a small black dot on the map). The embedding there turns out to be similar to embeddings for plots throughout the Sahara desert as well as the Arabian peninsula (also brightly lit on the map), and to a lesser degree plots in central and east Asia as well as the western coasts of north and south America. Similarly, the embedding when the arrow is to the right is in the Amazon rainforest, and similar embeddings are lit up in parts of central Africa and Oceania (mostly at a similar latitude); the embedding when the arrow is pointing straight up is in the Himalayas, and similar to other mountains and plateaus near that range as well as in Greenland and south America. (The direction of the arrow in the left of the figure is entirely arbitrary and has nothing to do with the actual embeddings represented on the map.)

The lighting up of different areas on the map actually answers part of our first question, whether embeddings are spread out uniformly across the sphere or form clusters. The fact that multiple regions light up as having similar embeddings to our selected one necessarily means that these embeddings are clustered closely together (we will expand on what makes embeddings "similar" or "close" below). If embeddings were spread uniformly over a 64-dimensional sphere, then any single embedding would have very little similarity to the vast majority of other embeddings, certainly not enough to light up a whole region. From an earth data perspective this also makes sense -- for embeddings to be useful, you would expect similar landscapes to have similar embeddings, which necessitates some embeddings being closer to each other than others. Still, the characterization of these clusters is challenging.

Jumping to the last question above, whether all embeddings (or clusters of embeddings) make use of all 64 dimensions or possibly sit in lower-dimensional subspaces, we can also visualize this in 3 (and 2) dimensions. Figure 2 shows three clusters of embeddings on a 3-dimensional sphere. However, on the left the clusters make use of all 3 dimensions, while on the right they sit on 2-dimensional subspaces of the sphere. Both sets of clusters still sit on the same 3D sphere, but the 2-dimensional clusters are further constrained to their own 2D spheres, i.e. circles. If you look carefully, you can see that each cluster sits on the edge of a 2D circle, and these circles have the same radius and origin as the 3D sphere, hence the embeddings sit on the surface of both. This affects the similarities between embeddings both within a cluster and between clusters, as we will explore below.

![3D vs 2D Clusters](images/3D_vs_2D_Clusters.png)

**Figure 2: 3D vs 2D clusters on a 3-dimensional sphere** [Click here for interactive figure](https://williamlockeiv.github.io/Machine-Learning-Vegetation-Indices/Images/Temp/3D_vs_2D_Clusters.html)

Similarly, what if the AlphaEarth embeddings sit on lower-dimensional spheres within 64-dimensional space? We can actually visualize this as well! Let's assume the AlphaEarth embeddings sit in 3-dimensional subspaces on the 64-dimensional sphere. The embeddings within each 3-dimensional subspace *will also sit on a 3-dimensional sphere*, similar to how the 2D clusters above sit on both the 3D sphere and their own 2D circles. Let's assume further that the embeddings are uniformly distributed over their 3-dimensional spheres, and the spheres / subspaces partially intersect (again, we'll go over what this means in more detail below). What might this look like?

It depends entirely on the perspective you take. Since we can only see 3 dimensions at a time, we have to choose *which* 3 dimensions of the 64-dimensional space to look at. If we choose the 3 dimensions in which a specific cluster sits, we will see something like Figure 3.

![3D Clusters in 64D Space by Cluster](images/3D_Clusters_in_64D_Space_by_Cluster.png)

**Figure 3: 3D clusters in 64D space by cluster** [Click here for interactive figure](https://williamlockeiv.github.io/Machine-Learning-Vegetation-Indices/Images/Temp/3D_Clusters_in_64D_Space_by_Cluster.html)

Here, the three clusters (blue, red, green) are each pictured in their own 3-dimensional subspaces, where they each sit on their own 3-dimensional spheres. However, "within" each sphere you can also see (part of) the other two clusters, either as 2D ellipses or 3D ellipsoids. These are the intersections between subspaces, and the reason the other clusters appear so much smaller is that we're only seeing a small piece of their embeddings^; the majority of their embedding length (which again is uniformly 1) sits in other dimensions, as is visible when we switch perspective to look at their own 3-dimensional subspaces. 

^I want to clarify here that when I say we only see "a small piece of their embeddings," I don't mean we see some but not all of the embeddings in the other clusters. We can in fact see *all* of the embeddings of *all* the clusters in each image, but for the embeddings that are not part of the "main cluster" our perspective is based on, a majority of their length goes off in other directions that we can't see while looking at the 3 dimensions of the main cluster. Hence the magnitude of those vectors (in these 3 dimensions) appears smaller.

We can take another perspective that looks at all three clusters simultaneously and equally by applying Singular Value Decomposition (SVD) to the embeddings and then orienting our view along the singular vectors (we use SVD instead of PCA because PCA re-centers its data, whereas we want to keep the embeddings centered at the origin). We can do this for dimensions 1-3, 4-6, and 7-9 to capture the entire dataset, as shown in Figure 4.

![3D Clusters in 64D Space PCA](images/3D_Clusters_in_64D_Space_SVD.png)

**Figure 4: 3D clusters in 64D space arranged by PCA** [Click here for interactive figure](https://williamlockeiv.github.io/Machine-Learning-Vegetation-Indices/Images/Temp/3D_Clusters_in_64D_Space_SVD.html)

In this view, we see all three clusters as ellipses or ellipsoids within each set of 3 dimensions (this is clearest in dimensions 4-6, but if you rotate the other dimensions in the [interactive figure](https://williamlockeiv.github.io/Machine-Learning-Vegetation-Indices/Images/Temp/3D_Clusters_in_64D_Space_SVD.html) you can see similar structures). This is because none of the clusters are in their "native" subspace, where they sit fully on the unit sphere, but each intersects with at least some of these 9 dimensions. Note also that, although we're using SVD, this is not dimensionality reduction -- because we have three clusters each sitting in 3 dimensions, the 9 dimensions chosen here capture *all* of the data variance; none of these embeddings intersect with the remaining 54 dimensions, and so sit at the origin (**0**) in those dimensions.

Though this is a toy example, where we already know the placement and dimensionality of each cluster, it's helpful to gain some insight into how high-dimensional embeddings can cluster in lower-dimensional subspaces, because, based on analysis of the actual AlphaEarth embeddings, this is a very plausible structure they might take.

# Cosine Similarities




# References

[1] The AlphaEarth Foundations Team. AlphaEarth Foundations helps map our planet in unprecedented detail. Google Deepmind Blog, 2025. [Link](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)

[2] Brown, C.F., Kazmierski, M.R., Pasquarella, V.J., Rucklidge, W.J., Samsikova, M. Zhang, C., Shelhamer, E., Lahera, E., Wiles, O., Ilyushchenko, S., Gorelick, N., Zhang, L.L., Alj, S., Schechter, E., Askay, S., Guinan, O., Moore, R., Boukouvalas, A., Kohli, P. AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data. arXiv preprint, arXiv:2507.22291v2, 2025. [Link](https://doi.org/10.48550/arXiv.2507.22291)

[3] Google Earth Engine and Google Deepmind. Satellite Embedding V1. Earth Engine Data Catalog, 2025. [Link](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.

[4] Pasquarella, V. and Schechter, E. AI-powered pixels: Introducing Google’s Satellite Embedding dataset. Medium, 2025. [Link](https://medium.com/google-earth/ai-powered-pixels-introducing-googles-satellite-embedding-dataset-31744c1f4650)