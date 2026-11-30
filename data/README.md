# Dataset

We are using the UCI Human Activity Recognition dataset.

Dataset link:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The dataset contains 10,299 samples from 30 participants. Each sample has 561 features and belongs to one of six activity classes.

## Downloading the dataset

Run these commands from the main project folder.

```bash
mkdir -p data/raw

curl -fL --retry 3 \
"https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" \
-o data/raw/har_dataset.zip

unzip -o data/raw/har_dataset.zip -d data/raw

unzip -o "data/raw/UCI HAR Dataset.zip" -d data/raw
```

The extracted dataset should be located in:

data/raw/UCI HAR Dataset/

## Verify the dataset

```bash
python -m src.data_loader
```

The original dataset contains 7,352 training samples and 2,947 testing samples.

The raw dataset files are not stored in GitHub. Each team member needs to download the dataset before running the project.
