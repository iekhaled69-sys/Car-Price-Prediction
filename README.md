# Car Price Prediction

Predicts the price of a used car from its brand, model, year, km driven, fuel type, transmission, owner and seller type. Built as a regression project with a Streamlit app on top.

## Dataset

[Vehicle dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) (Kaggle, Nehal Birla). I used `CAR DETAILS FROM CAR DEKHO.csv`, 4340 used cars from India (3577 after removing duplicates). Prices are in INR.

## What I did

- EDA on prices, categories, year and km
- Feature engineering: car age (2020 - year), brand and car model from the name, log of km
- Trained on log(price) and compared Linear Regression, Random Forest and Gradient Boosting with 5-fold CV (the last two tuned)
- Linear Regression came out best: **R² = 0.885** on the test set (log price), median error around 15%

## Project structure

```
├── app.py                          # streamlit app
├── model/
│   ├── preprocess.py               # feature engineering + preprocessing
│   ├── predict.py                  # loads the model, inference()
│   └── car_price_model.pkl         # exported pipeline
├── Car_Price_Prediction.ipynb      # experiments
├── CAR DETAILS FROM CAR DEKHO.csv
└── requirements.txt
```

## Run locally

```
git clone https://github.com/iekhaled69-sys/Car-Price-Prediction.git
cd Car-Price-Prediction
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501

## Demo link:


[https://drive.google.com/file/d/1XdzN53CI8eQHf4CaQvYClBu9rs-dZTnH/view?usp=drive_link](https://drive.google.com/file/d/1XdzN53CI8eQHf4CaQvYClBu9rs-dZTnH/view?usp=drive_link)

## Streamlit cloud link:

[https://car-price-prediction-islam-khaled.streamlit.app/](https://car-price-prediction-islam-khaled.streamlit.app/)