
This project focuses on crop mapping using Sentinel-2 satellite imagery over an agricultural area in Konya, Türkiye.

The main goal of this project is to build a simple remote sensing pipeline for detecting crop areas. The project includes satellite image search, study area selection, RGB band download, preprocessing, rule-based crop classification, visualization, and preparation for segmentation-based analysis.

---

## 1. Study Area Selection

First, I selected an agricultural study area in Konya, Türkiye. I used a bounding box to define the region of interest.


bbox = [32.65, 37.45, 33.35, 37.95]

<img width="629" height="457" alt="image" src="https://github.com/user-attachments/assets/f4355031-545e-48a6-99d1-8c23050de9cd" />


## 2. Sentinel-2 Data Collection

After selecting the Konya study area, I chose two periods: April 2025 for the early growing season and July 2025 for the mid growing season.

```python
date1_start = "2025-04-01"
date1_end = "2025-04-30"
date2_start = "2025-07-01"
date2_end = "2025-07-31"
```
Sentinel-2 Level-2A images were searched using the AWS Earth Search STAC API with a cloud cover filter below 1%.

The search returned 3 scenes for April and 13 scenes for July. After that, the required Sentinel-2 bands were downloaded, clipped to the selected bounding box, normalized, and saved as processed GeoTIFF files.

<img width="762" height="396" alt="image" src="https://github.com/user-attachments/assets/ec2ef173-b398-461a-bd1b-ef649270cc40" />

## 3. Spectral Index Calculation

After preparing the Sentinel-2 images, I used the July image for spectral index calculation because vegetation is more visible during the mid growing season.

The image includes five bands: Blue, Green, Red, NIR, and SWIR16. Using these bands, I calculated NDVI to detect vegetation strength and NDMI to analyze moisture-related information.

```text
NDVI = (NIR - Red) / (NIR + Red)
NDMI = (NIR - SWIR) / (NIR + SWIR)
```
I also calculated brightness from the RGB bands to help separate crop areas from bare soil and other land cover types.
The calculated index maps were used as input features for the rule-based crop classification step.

<img width="1231" height="394" alt="image" src="https://github.com/user-attachments/assets/077db0f1-7eb5-4996-84d0-389595224833" />

## 4. SLIC Superpixel Segmentation

In this step, I applied SLIC superpixel segmentation to the July Sentinel-2 RGB image.

SLIC groups nearby pixels with similar color values into small connected regions called superpixels. This helps observe field-like regions and agricultural parcel boundaries more clearly.

The algorithm detected 281 superpixels in the selected study area. The average parcel size was about 897 pixels, and the median parcel size was 811 pixels.

<img width="1068" height="526" alt="image" src="https://github.com/user-attachments/assets/1e27bf09-0cf7-475f-85da-b34a505895d1" />

The result shows that SLIC can divide the satellite image into meaningful regions that roughly follow agricultural field patterns. This output can be useful for region-level feature extraction or as a preparation step before deep learning-based segmentation.

## 5. SLIC-Based Crop Region Analysis

After creating SLIC superpixels, I converted each superpixel region into polygon geometry and saved the result as a GeoJSON file.

The SLIC output contained 281 regions, with a total approximate area of 250 hectares.

Then, I calculated region-level features for each SLIC segment, including mean RGB values, mean NIR, mean SWIR, mean NDVI, mean NDMI, brightness, and region size.

Using these features, I classified each SLIC region as crop or non-crop. Regions with higher mean NDVI and enough pixel area were classified as crop regions.

The SLIC-based classification result was:

- Total SLIC regions: 281
- Crop regions: 159
- Non-crop regions: 122
- Crop regions ratio: 56.6%
- Estimated crop area: 145.4 hectares

<img width="1221" height="390" alt="image" src="https://github.com/user-attachments/assets/20151a07-bc7e-4c2f-ba24-a9451a4a08d3" />

This step shows how pixel-level information can be summarized into region-level crop analysis. However, these regions are SLIC superpixels, not official agricultural parcel boundaries.

## 6. U-Net Deep Learning Model

In this step, I prepared the input data for a U-Net model to perform pixel-level crop segmentation.

U-Net was selected because crop mapping needs a prediction for each pixel, not one label for the whole image. Its encoder-decoder structure is useful for segmentation tasks because it can learn both spatial patterns and detailed boundaries in satellite images.

The model input was prepared with 4 channels:

- Red
- Green
- Blue
- NDVI

NDVI was added because it gives vegetation-related information, while RGB bands provide visual color and texture information.

The final input shape was:

```text
4 × 502 × 502
```
<img width="1015" height="256" alt="image" src="https://github.com/user-attachments/assets/1b3bd71f-9ce2-4721-a739-046b0e76e106" />

This step converts the Sentinel-2 image into a suitable format for deep learning-based crop segmentation.

## 7. Training Data Preparation

The 3-class land cover labels were converted into a binary crop mask:

```text
1 = crop
0 = non-crop
```
To test generalization, I used a spatial split. The left half of the image was used for training, while the right half was kept unseen for testing.

The split produced:

Training area: left half
Test area: right half
Training crop pixels: 56,973
Test crop pixels: 74,325
<img width="728" height="334" alt="image" src="https://github.com/user-attachments/assets/4299649c-706d-414d-a9b1-a703587d9bd1" />

Then, I created random 128×128 training patches from the left half of the image. Each patch contains 4 input channels: Red, Green, Blue, and NDVI.

The dataset contained 150 patches. These were split into:

120 training patches
30 validation patches
Batch size: 8 

<img width="761" height="383" alt="image" src="https://github.com/user-attachments/assets/70135830-5b4c-46fa-9d23-b27a5b5c0c50" />

This step prepared the data for training the U-Net model while keeping the right half of the image fully unseen for final testing.

## 8. Model Training

After preparing the training patches, I created a simplified U-Net-like encoder-decoder segmentation model.

The model takes 4 input channels:

- Red
- Green
- Blue
- NDVI

The output is a binary crop mask:

```text
1 = crop
0 = non-crop
``` 
The model was trained using Binary Cross-Entropy loss and the Adam optimizer. IoU was used to monitor segmentation performance.

The training setup was:

Training patches: 120
Validation patches: 30
Batch size: 8
Epochs: 15
Device: CPU

<img width="925" height="265" alt="image" src="https://github.com/user-attachments/assets/10e591b6-ad3a-444a-96e9-c089e7ceaa9d" />

The training loss decreased over time, and the IoU score increased. The final validation IoU reached approximately 0.946, which shows that the model learned the crop/non-crop patterns from the training patches.

Important note: this result is based on validation patches from the left half of the image. The real test is applying the trained model to the unseen right half.

## 9. Interactive Crop Mapping with Folium

In the final step, I created an interactive Folium map for the Konya study area.

The July Sentinel-2 RGB image was added as the base layer. Then, three crop mapping outputs were added as separate map layers:

- Rule-based pseudo-labels
- SLIC-based crop regions
- Deep learning prediction

This allows different crop detection methods to be compared in the same geographic area.

<img width="768" height="457" alt="image" src="https://github.com/user-attachments/assets/1217a41a-9c78-4a85-97fc-585da9d8e511" />

The map makes the results easier to inspect visually and shows how the rule-based, SLIC-based, and deep learning outputs differ spatially.





