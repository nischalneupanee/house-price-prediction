# Dataset Information — California Housing

This project uses the **California Housing dataset** provided by `scikit-learn` via `sklearn.datasets.fetch_california_housing(as_frame=True)`.

## Source

- **Original Source:** Pace, R. Kelley and Ronald Barry, *"Sparse Spatial Autoregressions"*, Statistics and Probability Letters, 33 (1997) 291–297.
- **Data Basis:** 1990 California census (each row represents a census block group).
- **Scikit-learn Documentation:** `sklearn.datasets.fetch_california_housing`

## Features & Target

| Column | Description | Unit |
|---|---|---|
| `MedInc` | Median income in block group | Tens of thousands of USD (\$10,000s) |
| `HouseAge` | Median house age in block group | Years |
| `AveRooms` | Average number of rooms per household | Rooms |
| `AveBedrms` | Average number of bedrooms per household | Bedrooms |
| `Population` | Block group population | People |
| `AveOccup` | Average number of household members | People per household |
| `Latitude` | Block group latitude | Degrees |
| `Longitude` | Block group longitude | Degrees |
| `MedHouseVal` *(Target)* | Median house value for California districts | Hundreds of thousands of USD (\$100,000s) |

## Loading & Caching

`src/data_loader.py` automatically downloads and caches the dataset using `scikit-learn`'s built-in caching mechanism (`~/scikit_learn_data` by default, or a custom `data_home` if specified). Large dataset files are **not** committed to Git.
