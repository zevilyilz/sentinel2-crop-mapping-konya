# Sentinel-2 Crop Mapping over Konya, Türkiye

This project focuses on crop mapping using Sentinel-2 satellite imagery over an agricultural area in Konya, Türkiye.

The main goal of this project is to build a simple remote sensing pipeline for detecting crop areas. The project uses multi-band Sentinel-2 data, spectral indices, rule-based classification, SLIC superpixel segmentation, and a deep learning-based segmentation model.

## Project Overview

In this project, we use Sentinel-2 images from two different dates: April and July. These dates help us compare the agricultural area during different parts of the growing season.

The project uses the following Sentinel-2 bands:

- Blue
- Green
- Red
- NIR
- SWIR

Using these bands, we calculate vegetation and moisture-related indices such as NDVI and NDMI.

## Methods

The workflow includes several steps:

1. Download Sentinel-2 multi-band satellite images
2. Preprocess and normalize the satellite images
3. Visualize April and July RGB images
4. Calculate NDVI and NDMI
5. Create rule-based pseudo-labels for crop and non-crop areas
6. Apply SLIC superpixel segmentation
7. Extract region-level features from SLIC segments
8. Train a simplified encoder-decoder segmentation model
9. Test the model on an unseen part of the image
10. Visualize the results on an interactive Folium map

## Deep Learning Model

A simplified encoder-decoder model is used for pixel-level crop segmentation.

The model input has 4 channels:

- Red
- Green
- Blue
- NDVI

The model predicts one output mask:

- 1 = crop
- 0 = non-crop

The image is split spatially. The left half is used for training and validation. The right half is kept unseen for final testing.

## Important Note

The labels used in this project are rule-based pseudo-labels. They are created using spectral index thresholds, not manually labeled ground truth data.

Because of this, the results should be understood as an experimental crop mapping workflow, not as a fully validated agricultural classification product.

## Technologies Used

- Python
- NumPy
- Rasterio
- Matplotlib
- Scikit-image
- GeoPandas
- PyTorch
- Folium
- Sentinel-2 satellite imagery

## Outputs

This project produces:

- Multi-band Sentinel-2 GeoTIFF files
- NDVI and NDMI visualizations
- Rule-based crop classification map
- SLIC superpixel segmentation map
- Deep learning crop prediction mask
- Interactive Folium map with multiple crop mapping layers

## Project Goal

This project was created to practice remote sensing, satellite image processing, and deep learning-based semantic segmentation.

It can be improved in the future by using real ground truth crop labels, testing more dates, and comparing different segmentation models.

