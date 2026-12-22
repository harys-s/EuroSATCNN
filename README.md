# EuroSAT Satellite Image Classification

This project uses a Convolutional Neural Network (CNN) to classify 64×64 RGB satellite images into 10 land-cover categories.

## Dataset can be found at: https://zenodo.org/records/7711810

## The 10 categories are:

AnnualCrop

Forest

HerbaceousVegetation

Highway

Industrial

Pasture

PermanentCrop

Residential

River

SeaLake

## Model

The CNN is built using PyTorch and trained on the EuroSAT RGB dataset.

## The project includes:

Data preparation and preprocessing

Model training and validation

Test-set evaluation

Saved trained model and preprocessing assets

## Web Application

The project also includes a Streamlit application that allows users to upload satellite images and receive:

Predicted land-cover category

Prediction confidence

Class probabilities

Basic image information

## Run the Web Application

Clone the repository.

Install the required dependencies:

```  pip install -r requirements.txt ```

Start the application:

```  streamlit run app.py ```

The application will open in your browser.
