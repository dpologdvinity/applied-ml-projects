# Data

The notebook reads `application_train.csv` (or `application_train.csv.zip`) from this folder.
The file is Kaggle competition data and is not redistributed here.

1. Accept the rules at <https://www.kaggle.com/competitions/home-credit-default-risk/rules>.
2. Download it with the Kaggle CLI (`pip install kaggle`, with your API token in `~/.kaggle/`):

   ```bash
   kaggle competitions download -c home-credit-default-risk -f application_train.csv -p credit-default/data
   ```

   or download `application_train.csv` from the competition's Data tab and place it here.

The notebook's first code cell runs that download automatically when the file is missing. On
Kaggle the competition data is mounted at `/kaggle/input/home-credit-default-risk/`.
