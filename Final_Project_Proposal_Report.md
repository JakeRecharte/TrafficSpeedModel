# CS549-09-Fall2026 Final Project Proposal Report

> Converted from `Final Project Proposal Report.pdf` (7 pages). Pages 1–3 are the assignment
> template with section owners; pages 4–6 are the submitted proposal; page 7 is an earlier
> draft of the work-distribution list. Text is kept as written in the PDF.

**Group:** Paul Cao, Ajay Rao, Ariana Beloiu, Jake Recharte

---

## Part A — Assignment Template and Section Owners (PDF pages 1–3)

### 1. Understanding of the Task and Motivation — 2 points (Ariana Beloiu)

Briefly explain:

- What the assigned traffic forecasting task requires the model to predict
- Why traffic forecasting is practically important
- What specific aspect of the task your group plans to emphasize, such as short- versus long-term forecasting, spatial relationships among sensors, temporal patterns, or model efficiency

You do not need to redesign the problem. The goal is to demonstrate that your group understands the assigned task and its practical context.

### 2. Dataset Understanding and Preparation Plan — 2 points (Ajay)

Describe the dataset provided for the project, including:

- The data source and the variables relevant to forecasting
- The sensors, locations, or time series represented in the data
- The temporal resolution and forecasting horizons
- The target variable
- Planned data cleaning, normalization, feature engineering, and data splitting procedures

If your group plans to use additional data or an alternative dataset, explain the reason and how it will be incorporated into the project.

### 3. Planned Methodology — 2 points (Jake Recharte)

Describe the models and techniques your group plans to implement. Your plan should include:

- At least two baseline models
- At least one deep learning model
- The proposed final model or improvement
- The motivation for selecting each model
- Any planned improvements, such as feature engineering, architectural changes, model ensembles, transfer learning, or improved training strategies

The methodology should be sufficiently detailed to demonstrate that the proposed project is feasible.

### 4. Experimental Analysis Plan and Expected Outcomes — 2 points (Paul Cao)

In this section, explain how your group plans to analyze the results, including:

- How the proposed models will be compared with the baselines
- How performance may change from the 5-minute prediction horizon to the 60-minute horizon
- Any planned error analysis across sensors, times of day, traffic conditions, or other relevant factors
- Which model your group expects to perform best and why
- What limitations or challenges you anticipate

You do not need to report experimental results in the proposal.

### 5. Work Distribution — 2 points

Describe how the work will be divided among group members. Clearly identify each member's responsibilities, such as:

- Data preparation and exploratory analysis: Ariana Beloiu
- Baseline implementation: Ajay, Jake Recharte
- Deep learning model development: Paul Cao
- Proposed model improvement: Jake Recharte
- Experimental analysis and visualization: Ariana Beloiu, Jake Recharte
- Report writing and presentation preparation: Paul, Ariana Beloiu, Ajay, Jake

Individual notes:

- **Jake Recharte:** Proposed model improvement, Baseline implementation of random Forest Regression on data set, Assisting with Report Writing
- **Paul Cao:** Convolutional Neural Networks
- **Ajay Rao:** Baseline implementation, Baseline implementation of linear regression on the dataset, Assisting with Report Writing
- **Ariana Beloiu:** *(blank)*

---

## Part B — Project Proposal (PDF pages 4–6)

**Project Proposal**
Ariana Beloiu, Paul Cao, Jake Recharte, Ajay Rao

### Background

Our goal is to investigate traffic speed forecasting, specifically looking at 60 minutes of speed observations compiled from METR-LA dataset, containing readings from 207 highway sensors that sample traffic speeds every 5 minutes. Given the previous 60 minutes of speed observations (12 time steps), our model must predict the next 60 minutes (12 time steps), with performance measured by Mean Absolute Error (MAE). Accurate traffic forecasting is important because it helps support route planning, navigation, as well as helps to improve decisions about selection and the design of transportation projects (Hoque et al. 2022). More accurate forecasting can not only have a significant impact on traffic throughout the city, but it can also benefit citizens by greatly improving the allocation of resources and thus instill greater confidence in traffic times, as well as can aid in mitigating and preventing congestion from occurring (Hoque et al. 2022). Traffic forecasting presents some interesting problems because traffic speeds depend on both spatial dependencies, such as the changes in the topological structure of the roads causing distribution drift which can destabilize the model, and multi-scale temporal patterns, such as connectivity between sensors and the potential for missing readings (Liu et al. 2026). Our group will focus on temporal patterns within the 60-minute input window, such as short-term trends and recurring congestion cycles, to better improve accuracy in the context of long-term forecasting while still maintaining model efficiency. This is important because it will allow the model to produce more accurate and nuanced traffic predictions (Remmouche et al., 2025).

### Preparation of Data

- **Variables and Sources** — METR-LA — calculates average speed in vehicles in miles per hour from Caltrans PeMS loop detectors. Speed is the only input variable. Sensor latitude and longitude are provided.
- **Coverage and sensors** — There were 207 loop detectors from March 1 to June 22, 2012, on the Los Angeles County highway network, and the network was divided into 20,548 training samples, 428 validation samples and 713 test samples.
- **Resolution and Horizons** — 5 min Sampling. Each sample gives horizons from h-1 through h12 — 5 to 60 minutes ahead — by matching 12 input timesteps (60 minutes of history) with 12 output timesteps.
- **The variable of interest** — Mean Absolute Error is used to rate the traffic speed in miles per hour at each sensor and horizon.
- **Preparation plan** — Model inputs are implemented using per-sensor training averages, and all losses and metrics will be masked using `valid_mask` because missed readings are NaN (6.8% of training, 11% of test). Predictions will be inverse-transformed and clipped to the observed [0, 70] mph range after Z score normalization on training statistics alone.

### Methodology

Set up will be composed as follows, the models will take an input of 12 speed readings per sensor then predict the next 12 outputs. These inputs will be Z score normalized and only take data from our provided training set, excluding readings flagged as invalid from the mask provided. Models will be trained on the training split, tuned on the validation split, and finally compared using MAE at 5, 15, 30, and 60 minute horizons. RMSE and MAPE will be included as well as secondary predictions. Time features will be added to the model based on the timestamped data.

Two baseline models will be used for initial validation and testing, first a linear regression model and secondly a random forest regression model. For Linear regression it will serve as the floor performance model and help determine how much of the problem is a continuation of linear scaling. For random forest regression it will feature the past 12 speeds, differences between consecutive readings, a period's rolling mean, time features, sensors historical speed averages, and the latest speeds of nearby sensors. The goal with random forest is to catch less predictable behavior, such as a drop in speed during a rush that linear regression cannot. For the deep learning model a GRU decoder-encoder will be used, with shared weight across all of its sensors. The model will read the past 12 steps, including time and speed, then output an expected future 12 step prediction.

For the proposed model a Graph Wavenet with Ensemble specifically to target longer horizons where congestion at one sensor could reach its neighbor minutes later. Models that ignore space are expected to struggle by the team and they believe that a spatial model is necessary for accurate prediction. The graph convolutions will handle space, and be built in two ways. Firstly a distance based graph from provided coordinates using a Gaussian kernel on the distance between each sensor. Secondly an adaptive adjacent matrix the model that updates during training allowing to find non straight line connections between sensors. As for the feasibility of this it will be run on Jake Recharte's computer using a RTX 5060 Ti and 32 gigabytes of RAM, which should be sufficient for a data set of 207 sensors with a few hours of training.

### Experimental Analysis and Expected Outcomes

We will compare the baseline models against the historical average and the example linear regression model using their mean square error (MSE), utilizing a development set of data and reserving a test set for comparison between models, being sure to mitigate overfitting through careful parameter selection in dataset preparation, early stopping, and regularization.

From the 5-minute to the 60-minute prediction horizons, we expect the baseline models to perform worse as the time increases as errors accumulate, but the deep learning and improved models should perform better, as they should be able to capture long-term trends and spatial propagation.

It will be important to see how the models perform at rush hours (morning and evening), off hours, and transitions between. We will also see how the models perform in high speed areas (freeways), low speed areas (school zones and residential areas), as well as transitional areas between them (on-ramps).

We anticipate that the Graph Wavenet with Ensemble model will perform the best out of all the models, as it can potentially account for the spatial and temporal dependency in the data, and be well suited to the multivariable real world traffic sensor data of METR-LA. It will also be the most difficult model to develop, compared to the relatively simple baseline models, but with an early start and we may be able to account for additional issues that arise with early detection.

### Work Distribution

**Ariana** will be responsible for data preparation and exploratory analysis. This will include inspecting the METR-LA train, validation, and test files, handling missing readings using the provided valid mask, as well as choosing an appropriate normalization approach that can be applied across all splits, so that the models are compared fairly. Exploratory analysis will involve exploration of temporal patterns, such as speed changes within the 60-minute window, and looking at missing-value distribution across sensors, to which she will then aim to produce a report that looks at the visualizations and share a cleaned pipeline to guide feature choices and the design of our temporal models.

**Jake Recharte** will be responsible for half of the baseline implementation, specifically the random forest regression model. Including but not limited to training, testing, and verification, as well as whether or not to continue using the model or pivot. He will also be responsible for improving the proposed baseline model as it will be trained on his computer. Furthermore preparation for the documentation and presentation will fall partly upon him.

**Paul** will be responsible for the implementation of the GRU decoder-encoder deep learning model, pivoting to another model if necessary. He will also communicate performance of the model and relay information in order to determine if a pivot is desired. This is alongside partial responsibility for creating documentation and presentation materials for the project.

**Ajay** will be in charge of the other half of the baseline implementation, the linear regression model. He will be modifying and executing the historical average and linear regression scripts that are supplied, and using the shared evaluation function to confirm their validation MAE. He will also help with report writing and presentation preparation with the rest of the team.

### Bibliography

- Hoque, J. M., Erhardt, G. D., Schmitt, D., Chen, M., Chaudhary, A., Wachs, M., & Souleyrette, R. R. (2022). The changing accuracy of traffic forecasts. *Transportation, 49*(2), 445–466. PubMed Central. https://doi.org/10.1007/s11116-021-10182-8
- Jagadish, H. V., Gehrke, J., Labrinidis, A., Papakonstantinou, Y., Patel, J. M., Ramakrishnan, R., & Shahabi, C. (2014). Big data and its technical challenges. *Communications of the ACM, 57*(7), 86–94. https://doi.org/10.1145/2611567
- Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2017). *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting* (1707.01926v3). arXiv. https://arxiv.org/abs/1707.01926v3
- Liu, X., Qin, L., Xu, M., Zhou, Y., Wang, B., Yu, W., & Xiong, W. (2026). A comprehensive review of traffic flow forecasting based on deep learning. *Neurocomputing, 668*, 132269. https://doi.org/10.1016/j.neucom.2025.132269
- Remmouche, B., Boukraa, D., Zakharova, A., Bouwmans, T., & Taffar, M. (2025). Long-term spatio-temporal graph attention network for traffic forecasting. *Expert Systems with Applications, 288*, 128244. https://doi.org/10.1016/j.eswa.2025.128244
- STAI-SDSU. (2026). *CS549 Fall 2026 final project: METR-LA traffic forecasting challenge* [Source code]. GitHub. https://github.com/STAI-SDSU/cs549-traffic-forecasting

---

## Part C — Draft Work Distribution (PDF page 7)

Describe how the work will be divided among group members. Clearly identify each member's responsibilities, such as:

- Data preparation and exploratory analysis
  - Ariana Beloiu
- Baseline implementation
  - Ajay
- Deep learning model development
  - Paul Cao
- Proposed model improvement
  - Jake Recharte
- Experimental analysis and visualization
  - *(blank)*
- Report writing and presentation preparation
  - *(blank)*
