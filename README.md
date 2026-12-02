<!-- GITGAZER:START -->
## Overview
TerraRotate is a climate-adaptive crop rotation advisor built for the NASA Space Apps Challenge. It fuses NASA POWER agroclimatology data, ISRIC SoilGrids REST APIs, and FastAI deep tabular neural networks to help agricultural planners optimize crop rotation strategies based on real environmental conditions. 

The application is designed for agronomists, farmers, and researchers who need localized, data-driven insights into soil properties and climate trends. By automating data ingestion from multiple scientific endpoints, TerraRotate removes the complexity of cross-referencing global physical datasets and delivers actionable crop recommendations through an interactive Streamlit interface.

## What It Does
1. The user inputs a farm location or region name via the Streamlit interface in `app.py`.
2. `app.py` queries the OpenStreetMap Nominatim API via `geocode_location()` to resolve the location name into geographic latitude and longitude coordinates.
3. Using the resolved coordinates, `app.py` calls `fetch_live_nasa_climate()` and `fetch_live_soilgrids()` in `data_services.py` to retrieve 25-year agroclimatology records and soil physics parameters.
4. `nasa_service.py` fetches specialized 25-year climatology indicators via `get_nasa_agro_data()` to evaluate seasonal frost risk and water deficits.
5. The `decision_engine.py` module loads the deep tabular neural network model (`crop_classifier.pkl`) or trains a local fallback model to rank suitable crops.
6. `decision_engine.py` executes `build_three_rotations()` to generate multi-year adaptive crop rotation sequences based on the ingested climate and soil conditions.
7. `app.py` renders interactive dashboards and visualizations using Plotly and Streamlit for the user.

## System Architecture
```mermaid
flowchart LR
    subgraph ENTRY["Entry/UI Layer"]
        A["app.py<br/>• geocode_location<br/>• get_cached_env_data"]
        B["nasa_service.py<br/>• get_nasa_agro_data"]
        C["data_services.py<br/>• _clean_nasa_val<br/>• fetch_live_nasa_climate<br/>• fetch_live_soilgrids"]
        D["decision_engine.py<br/>• _train_local_model<br/>• get_learner<br/>• run_fastai_crop_ranking<br/>• build_three_rotations"]
    end

    subgraph AI["AI/LLM Layer"]
        E["train_fastai.py<br/>• tabular_learner<br/>• TabularDataLoaders"]
    end

    subgraph DATA["Data/Storage Layer"]
        F["crop_classifier.pkl<br/>• Pretrained Model"]
        G["crops.csv<br/>• Dataset"]
    end

    A --> |calls| C
    A --> |calls| D
    C --> |reads| G
    D --> |loads| F
    E --> |trains| F

    classDef entryLayer fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef aiLayer fill:#f3e5f5,stroke:#4a148c,stroke-width:2px;
    classDef dataLayer fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;

    class A,B,C,D entryLayer;
    class E aiLayer;
    class F,G dataLayer;
```

## Project Structure
```text
.
├── app.py                 # Streamlit UI entry point and caching controller
├── data_services.py       # Ingests live NASA POWER climate and ISRIC SoilGrids data
├── decision_engine.py     # FastAI inference wrapper and crop rotation logic
├── nasa_service.py        # Dedicated 25-year NASA climatology and risk analysis
├── train_fastai.py        # Trains and exports the FastAI tabular neural network
├── crop_classifier.pkl    # Serialized FastAI deep tabular neural network model
├── crops.csv              # Empirical agricultural trial dataset
└── requirements.txt       # Python package dependency manifest
```


## Quickstart
```bash
pip install -r requirements.txt
streamlit run app.py
```

<!-- GITGAZER:END -->
